// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"
#include "spine_kernel_artifacts.h"

#include <array>
#include <cmath>
#include <cstring>

namespace spacemit::operator_impl {
namespace {

namespace ext                 = mlir::speir::spekernel_ext;
namespace sk                  = mlir::speir::spekernel;
namespace artifacts           = cinn::backends;
namespace dtype               = core::dtype;
constexpr int64_t kFloatBytes = sizeof(float);
using Mv                      = decltype(&ext::scalar::spe_mv<float, 1, 1, EPILOGUE_TYPE_NONE, false>);

// Operand slots of pd_op.lstm_recurrence.
enum Slot : size_t { kXw = 0, kR = 1, kBias = 2, kInitialH = 3, kInitialC = 4, kInputSlots = 5 };

Mv SelectMv(uint64_t arch) {
    const auto selected = artifacts::SelectSpeMvNs(arch, static_cast<int>(artifacts::SpeKernelDType::kFloat32),
                                                   EPILOGUE_TYPE_NONE, 1, 1, false)
                              .arch;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (selected == artifacts::SpeKernelArch::kRvv) {
        return ext::rvv::spe_mv<float, 1, 1, EPILOGUE_TYPE_NONE, false>;
    }
#endif
    SPINE_EXPECT(selected == artifacts::SpeKernelArch::kScalar, "Default LSTM recurrence row-major MV unavailable");
    return ext::scalar::spe_mv<float, 1, 1, EPILOGUE_TYPE_NONE, false>;
}

int64_t Reserve(int64_t & bytes, int64_t count, int64_t width = kFloatBytes) {
    const auto offset = bytes;
    bytes             = detail::Add(bytes, detail::Align(detail::Multiply(count, width)));
    return offset;
}

void Sync(int64_t workers, spert::Context * context) {
    if (workers > 1) {
        SPINE_EXPECT(context && context->sync() == spert::Status::Ok,
                     "Default LSTM recurrence worker synchronization failed");
    }
}

// Computes only the recurrence of an LSTM. The input projection X*W is a separate
// matmul that already produced `xw`, so this dispatch reads no X and no W and
// prepares no data. Each step adds R*h to the matching xw row, applies both bias
// halves as part of the gate epilogue, and updates the cell and hidden state.
class SpineLstmRecurrenceDispatch final : public ComputeDispatch {
  public:
    SpineLstmRecurrenceDispatch(const OperatorItem &                 item,
                                const std::vector<SpineTensorInfo> & inputs,
                                const std::vector<SpineTensorInfo> & outputs,
                                const NativeKernelOptions &          options) :
        arch_(options.arch),
        io_dtype_(inputs.at(kXw).dtype),
        precision_(item.GetStringAttribute("precision", "float")),
        dynamic_(precision_ == "dynamic_uint8"),
        mv_(SelectMv(arch_)),
        sigmoid_(detail::SelectUnary2D(arch_, dtype::kFloat32, sk::spe_unary_op::Sigmoid)),
        tanh_(detail::SelectUnary2D(arch_, dtype::kFloat32, sk::spe_unary_op::Tanh)),
        add_(detail::SelectBinary2D(arch_, dtype::kFloat32, sk::spe_binary_op::ADD)),
        multiply_(detail::SelectBinary2D(arch_, dtype::kFloat32, sk::spe_binary_op::MUL)) {
        SPINE_EXPECT((precision_ == "float" || dynamic_) &&
                         (io_dtype_ == dtype::kFloat32 || (!dynamic_ && io_dtype_ == dtype::kFloat16)),
                     "Default LSTM recurrence precision or I/O dtype is unsupported");
        SPINE_EXPECT(sigmoid_ && tanh_ && add_ && multiply_, "Default LSTM recurrence pointwise kernel unavailable");
        if (io_dtype_ == dtype::kFloat16) {
            read_cast_  = detail::SelectCast2D(arch_, dtype::kFloat16, dtype::kFloat32);
            write_cast_ = detail::SelectCast2D(arch_, dtype::kFloat32, dtype::kFloat16);
            SPINE_EXPECT(read_cast_ && write_cast_, "Default LSTM recurrence FP16 cast kernel unavailable");
        }
        if (dynamic_) {
            quantize_   = detail::SelectQuantize2D(arch_, dtype::kFloat32, dtype::kUInt8, dtype::kFloat32);
            dequantize_ = detail::SelectDequantize2D(arch_, dtype::kUInt8, dtype::kFloat32);
            SPINE_EXPECT(quantize_ && dequantize_, "Default LSTM recurrence dynamic UINT8 kernels unavailable");
        }
        ReDispatch(item, inputs, outputs, options);
    }

    std::string_view Name() const override { return "lstm_recurrence"; }

    size_t WorkspaceBytes() const override { return workspace_bytes_; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(options.arch == arch_ && item.GetStringAttribute("precision", "float") == precision_,
                     "Default LSTM recurrence dispatch identity changed");
        SPINE_EXPECT(inputs.size() >= 2 && inputs.size() <= kInputSlots && outputs.size() == 3 && item.HasInput(kXw) &&
                         item.HasInput(kR) && inputs[kXw].shape.size() == 3 && inputs[kR].shape.size() == 2,
                     "Default LSTM recurrence requires rank-3 xw, rank-2 r and three output slots");
        SPINE_EXPECT(inputs[kXw].dtype == io_dtype_ && inputs[kR].dtype == dtype::kFloat32,
                     "Default LSTM recurrence xw/r dtype mismatch");
        sequences_    = inputs[kXw].shape[0];
        batch_        = inputs[kXw].shape[1];
        hidden_width_ = inputs[kR].shape[1];
        gate_width_   = detail::Multiply(hidden_width_, 4);
        SPINE_EXPECT(sequences_ >= 0 && batch_ >= 0 && hidden_width_ > 0 && inputs[kXw].shape[2] == gate_width_ &&
                         inputs[kR].shape == (core::SpineDims{ gate_width_, hidden_width_ }),
                     "Default LSTM recurrence xw/r shape mismatch");
        workers_       = options.workers;
        input_layouts_ = {};
        for (size_t slot = 0; slot < inputs.size(); ++slot) {
            if (item.HasInput(slot)) {
                input_layouts_[slot] = detail::Layout(inputs[slot]);
            }
        }
        SPINE_EXPECT(input_layouts_[kR].Compact(), "Default LSTM recurrence requires a compact canonical R matrix");

        has_bias_ = inputs.size() > kBias && item.HasInput(kBias);
        SPINE_EXPECT(!has_bias_ || (inputs[kBias].dtype == dtype::kFloat32 &&
                                    inputs[kBias].shape == (core::SpineDims{ 1, detail::Multiply(gate_width_, 2) }) &&
                                    input_layouts_[kBias].Compact()),
                     "Default LSTM recurrence bias must be compact FP32 [1,8H]");
        const core::SpineDims state_shape{ 1, batch_, hidden_width_ };
        for (size_t slot : { kInitialH, kInitialC }) {
            SPINE_EXPECT(slot >= inputs.size() || !item.HasInput(slot) ||
                             (inputs[slot].dtype == io_dtype_ && inputs[slot].shape == state_shape),
                         "Default LSTM recurrence initial state shape or dtype mismatch");
        }
        for (size_t slot = 0; slot < outputs.size(); ++slot) {
            const auto shape = slot == 0 ? core::SpineDims{ sequences_, 1, batch_, hidden_width_ } : state_shape;
            SPINE_EXPECT(outputs[slot].dtype == io_dtype_ && outputs[slot].shape == shape,
                         "Default LSTM recurrence output shape or dtype mismatch");
            output_layouts_[slot] = detail::Layout(outputs[slot]);
        }

        const auto state_count = detail::Multiply(batch_, hidden_width_);
        int64_t    bytes       = 0;
        hidden_offset_         = Reserve(bytes, state_count);
        cell_offset_           = Reserve(bytes, state_count);
        if (dynamic_) {
            recoded_hidden_offset_ = Reserve(bytes, state_count);
            encoded_offset_        = Reserve(bytes, state_count, sizeof(uint8_t));
            summary_offset_        = Reserve(bytes, workers_, sizeof(QuantSummary));
        }
        // One xw row (gate pre-activations) and the R*h result per worker.
        worker_bytes_       = detail::Align(detail::Multiply(detail::Multiply(gate_width_, 2), kFloatBytes));
        worker_offset_      = Reserve(bytes, workers_, worker_bytes_);
        tcm_budget_         = options.shared_mem_bytes;
        // Splitting hidden columns across workers needs a second hidden buffer: step
        // t reads one and writes the other, so no worker overwrites a value another
        // worker still reads in that step. Batch-row splits update in place.
        hidden_next_offset_ = Reserve(bytes, batch_ < workers_ ? state_count : 0);
        workspace_bytes_    = static_cast<size_t>(bytes);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker, worker_num, workers_);
        if (batch_ == 0) {
            return;
        }
        SPINE_EXPECT(workspace, "Default LSTM recurrence requires external workspace");
        // Each worker owns a rectangle of batch rows x hidden columns. Whole batch
        // rows need no cross-worker traffic; when there are fewer rows than workers
        // the hidden columns (and with them the matching R rows) are split instead,
        // at the price of one barrier per step to publish the new hidden state.
        const bool gate_split = batch_ < worker_num;
        const auto b0         = gate_split ? 0 : detail::PartitionStart(batch_, worker, worker_num);
        const auto b1         = gate_split ? batch_ : detail::PartitionStart(batch_, worker + 1, worker_num);
        const auto j0         = gate_split ? detail::PartitionStart(hidden_width_, worker, worker_num) : 0;
        const auto j1   = gate_split ? detail::PartitionStart(hidden_width_, worker + 1, worker_num) : hidden_width_;
        const bool owns = b0 < b1 && j0 < j1;
        auto *     base = static_cast<uint8_t *>(workspace);
        const auto at   = [&](int64_t offset) {
            return reinterpret_cast<float *>(base + offset);
        };
        const auto state_count = batch_ * hidden_width_;
        // Row splits update hidden in place (hidden[1] aliases hidden[0]); column
        // splits alternate between two buffers.
        float *    hidden[2]   = { at(hidden_offset_), gate_split ? at(hidden_next_offset_) : at(hidden_offset_) };
        auto *     cell        = at(cell_offset_);
        const auto each_row    = [&](auto && fn) {
            for (int64_t batch = b0; batch < b1; ++batch) {
                fn(batch * hidden_width_ + j0, batch * hidden_width_ + j1);
            }
        };
        const auto init_state = [&](size_t slot, float * state) {
            auto * bound = slot < inputs.size() ? detail::BufferData(inputs[slot]) : nullptr;
            each_row([&](int64_t begin, int64_t end) {
                if (bound && sequences_) {
                    ReadRange(bound, input_layouts_[slot], state, begin, end);
                } else {
                    std::fill(state + begin, state + end, 0.0f);
                }
            });
        };
        init_state(kInitialH, hidden[0]);
        init_state(kInitialC, cell);

        if (sequences_ != 0) {
            auto *     xw              = detail::BufferData(inputs[kXw]);
            auto *     r               = static_cast<float *>(detail::BufferData(inputs[kR]));
            auto *     scratch         = at(worker_offset_ + worker * worker_bytes_);
            // A barrier may resume this tile on another physical worker. Borrow
            // TCM only for an uninterrupted slice, and keep shared state in DDR.
            const bool synchronizes    = worker_num > 1 && (dynamic_ || gate_split);
            float *    cached_r        = nullptr;
            const auto prepare_scratch = [&] {
                scratch  = at(worker_offset_ + worker * worker_bytes_);
                cached_r = nullptr;
                if (!owns || !context || tcm_budget_ < static_cast<size_t>(worker_bytes_)) {
                    return;
                }
                const auto shared   = context->shared_buffer();
                const auto capacity = std::min(tcm_budget_, shared.size);
                if (!shared.data || reinterpret_cast<uintptr_t>(shared.data) % core::kSpineMemoryAlignment != 0 ||
                    capacity < static_cast<size_t>(worker_bytes_)) {
                    return;
                }
                scratch               = static_cast<float *>(shared.data);
                const auto owned_rows = 4 * (j1 - j0);
                const auto row_bytes  = static_cast<size_t>(hidden_width_) * sizeof(float);
                // Reuse R across batch rows, or across time only without barriers.
                if ((b1 - b0 > 1 || (!synchronizes && sequences_ > 1)) &&
                    static_cast<size_t>(owned_rows) <= (capacity - worker_bytes_) / row_bytes) {
                    cached_r   = scratch + worker_bytes_ / kFloatBytes;
                    auto * dst = cached_r;
                    ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
                        std::memcpy(dst, r + begin * hidden_width_, count * row_bytes);
                        dst += count * hidden_width_;
                    });
                }
            };
            if (!synchronizes) {
                prepare_scratch();
            }
            const auto * bias = has_bias_ ? static_cast<const float *>(detail::BufferData(inputs[kBias])) : nullptr;
            auto *       dynamic_hidden = dynamic_ ? at(recoded_hidden_offset_) : nullptr;

            for (int64_t time = 0; time < sequences_; ++time) {
                auto * previous = hidden[time & 1];
                auto * next     = hidden[(time + 1) & 1];
                // Publishes the state written by the previous step (or the initial
                // state) before any worker reads all of it.
                if (dynamic_ || gate_split) {
                    Sync(worker_num, context);
                }
                if (dynamic_) {
                    // Every recurrent projection uses the same encoding for the entire previous batch.
                    Recode(previous, dynamic_hidden, state_count, base + encoded_offset_,
                           reinterpret_cast<QuantSummary *>(base + summary_offset_), worker, worker_num, context);
                }
                if (!owns) {
                    continue;
                }
                // Reacquire after every barrier, including the three in Recode.
                if (synchronizes) {
                    prepare_scratch();
                }
                auto * gates           = scratch;
                auto * recurrent_gates = gates + gate_width_;
                for (int64_t batch = b0; batch < b1; ++batch) {
                    const auto row    = time * batch_ + batch;
                    const auto offset = batch * hidden_width_;
                    ReadGates(xw, row, j0, j1, gates);
                    auto * input  = (dynamic_ ? dynamic_hidden : previous) + offset;
                    auto * next_r = cached_r;
                    ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
                        mv_(input, next_r ? next_r : r + begin * hidden_width_, nullptr, recurrent_gates + begin,
                            hidden_width_, count, nullptr);
                        if (next_r) {
                            next_r += count * hidden_width_;
                        }
                    });
                    UpdateGates(gates, recurrent_gates, bias, next + offset, cell + offset, j0, j1);
                    StoreRow(next + offset + j0, detail::BufferData(outputs[0]), output_layouts_[0],
                             row * hidden_width_ + j0, j1 - j0);
                }
            }
        }

        auto * final_hidden = hidden[sequences_ & 1];
        each_row([&](int64_t begin, int64_t end) {
            StoreRow(final_hidden + begin, detail::BufferData(outputs[1]), output_layouts_[1], begin, end - begin);
            StoreRow(cell + begin, detail::BufferData(outputs[2]), output_layouts_[2], begin, end - begin);
        });
    }

  private:
    struct QuantSummary {
        float low{ 0.0f }, high{ 0.0f }, scale{ 1.0f };
        bool  finite{ true };
    };

    // Per-tensor UINT8 quantize then dequantize of `source` into `target`. All
    // workers cooperate so the encoding does not depend on the worker count.
    void Recode(float *          source,
                float *          target,
                int64_t          count,
                uint8_t *        encoded,
                QuantSummary *   summaries,
                int64_t          worker,
                int64_t          workers,
                spert::Context * context) const {
        const auto   start = detail::PartitionStart(count, worker, workers);
        const auto   end   = detail::PartitionStart(count, worker + 1, workers);
        QuantSummary local;
        for (auto pos = start; pos < end; ++pos) {
            local.finite &= std::isfinite(source[pos]);
            local.low  = std::min(local.low, source[pos]);
            local.high = std::max(local.high, source[pos]);
        }
        summaries[worker] = local;
        Sync(workers, context);
        if (worker == 0) {
            for (int64_t i = 1; i < workers; ++i) {
                local.low  = std::min(local.low, summaries[i].low);
                local.high = std::max(local.high, summaries[i].high);
                local.finite &= summaries[i].finite;
            }
            if (local.low != local.high) {
                const auto range = local.high - local.low;
                local.scale      = std::isfinite(range) ?
                                       range / 255.0f :
                                       static_cast<float>((static_cast<double>(local.high) - local.low) / 255.0);
            }
            local.finite &= local.scale > 0.0f && std::isfinite(1.0f / local.scale);
            summaries[0] = local;
        }
        Sync(workers, context);
        const auto encoding = summaries[0];
        const auto length   = end - start;
        if (length != 0) {
            if (encoding.finite) {
                const auto zero = int32_t(std::nearbyintf(std::clamp(-encoding.low / encoding.scale, 0.0f, 255.0f)));
                quantize_(source + start, 0, length * kFloatBytes, encoded + start, 0, length, 1, length,
                          encoding.scale, zero);
                dequantize_(encoded + start, 0, length, target + start, 0, length * kFloatBytes, 1, length,
                            encoding.scale, zero);
            } else if (source != target) {
                // Keep floating propagation when the tensor has no representable UINT8 encoding.
                std::copy(source + start, source + end, target + start);
            }
        }
        Sync(workers, context);
    }

    // Calls fn(begin, count) for the gate-row ranges owned by hidden columns
    // [j0, j1): one range over all 4H gate rows when the columns are the full
    // width, otherwise one range per gate. `begin` indexes gate rows and so
    // doubles as the row index into the row-major [4H, H] recurrent matrix.
    template <typename Fn> void ForEachGateSpan(int64_t j0, int64_t j1, Fn && fn) const {
        if (j1 - j0 == hidden_width_) {
            fn(int64_t(0), gate_width_);
            return;
        }
        for (int64_t gate = 0; gate < 4; ++gate) {
            fn(gate * hidden_width_ + j0, j1 - j0);
        }
    }

    // Copies the owned part of one xw row into FP32 scratch. xw is an input and
    // must stay unchanged.
    void ReadGates(void * xw, int64_t row, int64_t j0, int64_t j1, float * gates) const {
        ForEachGateSpan(j0, j1, [&](int64_t begin, int64_t count) {
            const auto   offset = input_layouts_[kXw].Offset(row * gate_width_ + begin);
            const auto * source = static_cast<const uint8_t *>(xw) + offset;
            if (read_cast_) {
                read_cast_(const_cast<uint8_t *>(source), 0, count * input_layouts_[kXw].element_bytes, gates + begin,
                           0, count * kFloatBytes, 1, count);
            } else {
                std::memcpy(gates + begin, source, count * kFloatBytes);
            }
        });
    }

    void ReadRange(void * source, const TensorLayout & layout, float * target, int64_t begin, int64_t end) const {
        for (auto pos = begin; pos < end;) {
            const auto length = layout.Run(pos, end);
            const auto offset = layout.Offset(pos);
            if (read_cast_) {
                read_cast_(source, offset, length * layout.element_bytes, target + pos, 0, length * kFloatBytes, 1,
                           length);
            } else {
                const auto * data = static_cast<const uint8_t *>(source) + offset;
                std::memcpy(target + pos, data, length * kFloatBytes);
            }
            pos += length;
        }
    }

    // Stores `count` FP32 values starting at flat element `index` of the output.
    void StoreRow(float * source, void * target, const TensorLayout & layout, int64_t index, int64_t count) const {
        if (!target) {
            return;
        }
        const auto offset = layout.Offset(index);
        if (write_cast_) {
            write_cast_(source, 0, count * kFloatBytes, target, offset, count * layout.element_bytes, 1, count);
        } else {
            std::memcpy(static_cast<uint8_t *>(target) + offset, source, count * kFloatBytes);
        }
    }

    // Updates hidden columns [j0, j1) of one batch row. `gates` holds the xw row
    // and receives the activated gates; `h` and `c` point at the row. The ONNX
    // bias is [Wb | Rb]; both halves belong to the same gate pre-activation.
    void UpdateGates(float *       gates,
                     float *       projection,
                     const float * bias,
                     float *       h,
                     float *       c,
                     int64_t       j0,
                     int64_t       j1) const {
        const auto count     = j1 - j0;
        // Use the same four gate rectangles as MV, preserving the original
        // addition order. Projection scratch is dead after the first addition
        // and can hold Wb + Rb without another allocation.
        const auto rows      = count == hidden_width_ ? 1 : 4;
        const auto cols      = count == hidden_width_ ? gate_width_ : count;
        const auto stride    = (rows == 1 ? gate_width_ : hidden_width_) * kFloatBytes;
        const auto add_gates = [&](const float * lhs, const float * rhs, float * out) {
            add_(const_cast<float *>(lhs) + j0, 0, stride, const_cast<float *>(rhs) + j0, 0, stride, out + j0, 0,
                 stride, rows, cols, rows, cols);
        };
        add_gates(gates, projection, gates);
        if (bias) {
            add_gates(bias, bias + gate_width_, projection);
            add_gates(gates, projection, gates);
        }
        // Gates i, o and f are consecutive rows of width H; each row's owned
        // columns are the same [j0, j1).
        const auto activate = [](detail::Unary2DFunction kernel, sk::spe_unary_op op, float * input, float * output,
                                 int64_t rows, int64_t cols, int64_t stride) {
            sk::spe_unary_config config{};
            config.op = op;
            kernel(input, 0, stride, output, 0, stride, rows, cols, &config);
        };
        const auto row_stride = hidden_width_ * kFloatBytes;
        auto *     candidate  = gates + 3 * hidden_width_;
        if (count == hidden_width_) {
            // Full width: the three sigmoid gates are one contiguous run.
            activate(sigmoid_, sk::spe_unary_op::Sigmoid, gates, gates, 1, 3 * count, 3 * count * kFloatBytes);
        } else {
            activate(sigmoid_, sk::spe_unary_op::Sigmoid, gates + j0, gates + j0, 3, count, row_stride);
        }
        activate(tanh_, sk::spe_unary_op::Tanh, candidate + j0, candidate + j0, 1, count, count * kFloatBytes);
        for (int64_t j = j0; j < j1; ++j) {
            // ONNX orders the gates as input, output, forget, and cell.
            c[j] = gates[2 * hidden_width_ + j] * c[j] + gates[j] * candidate[j];
        }
        activate(tanh_, sk::spe_unary_op::Tanh, c + j0, h + j0, 1, count, count * kFloatBytes);
        const auto pitch = count * kFloatBytes;
        multiply_(h + j0, 0, pitch, gates + hidden_width_ + j0, 0, pitch, h + j0, 0, pitch, 1, count, 1, count);
    }

    const uint64_t                        arch_;
    const DLDataType                      io_dtype_;
    const std::string                     precision_;
    const bool                            dynamic_;
    const Mv                              mv_;
    const detail::Unary2DFunction         sigmoid_, tanh_;
    const detail::Binary2DFunction        add_, multiply_;
    detail::Cast2DFunction                read_cast_{ nullptr }, write_cast_{ nullptr };
    detail::Quantize2DFunction            quantize_{ nullptr };
    detail::Dequantize2DFunction          dequantize_{ nullptr };
    std::array<TensorLayout, kInputSlots> input_layouts_;
    std::array<TensorLayout, 3>           output_layouts_;
    int64_t sequences_{ 0 }, batch_{ 0 }, hidden_width_{ 0 }, gate_width_{ 0 }, workers_{ 0 };
    int64_t hidden_offset_{ 0 }, hidden_next_offset_{ 0 }, cell_offset_{ 0 }, worker_offset_{ 0 }, worker_bytes_{ 0 };
    int64_t recoded_hidden_offset_{ 0 }, encoded_offset_{ 0 }, summary_offset_{ 0 };
    bool    has_bias_{ false };
    size_t  tcm_budget_{ 0 };
    size_t  workspace_bytes_{ 0 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateLstmRecurrenceDispatch(const OperatorItem &                 item,
                                                              const std::vector<SpineTensorInfo> & inputs,
                                                              const std::vector<SpineTensorInfo> & outputs,
                                                              const NativeKernelOptions &          options) {
    return std::make_unique<SpineLstmRecurrenceDispatch>(item, inputs, outputs, options);
}
}  // namespace spacemit::operator_impl
