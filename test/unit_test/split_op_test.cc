// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineSplitOpTester : public SpineOptester {
  public:
    SpineSplitOpTester(const std::vector<ActType> &              input,
                       const SpineDims &                         input_shape,
                       const std::vector<std::vector<ActType>> & output_refs,
                       const std::vector<std::vector<int64_t>> & output_ref_shapes,
                       int                                       axis,
                       const std::vector<int64_t> &              split   = {},
                       int64_t                                   threads = 1) :
        SpineOptester(threads) {
        ConstructInput(input, input_shape, split);
        ConstructOutputRef(output_refs, output_ref_shapes);
        axis_ = axis;
    }

    SpineSplitOpTester(const std::vector<ActType> &              input,
                       const SpineDims &                         input_shape,
                       float                                     input_scale,
                       ActType                                   input_zero_point,
                       const std::vector<std::vector<ActType>> & output_refs,
                       const std::vector<std::vector<int64_t>> & output_ref_shapes,
                       const std::vector<float> &                output_scales,
                       const std::vector<ActType> &              output_zero_points,
                       int                                       axis,
                       const std::vector<int64_t> &              split   = {},
                       int64_t                                   threads = 1) :
        SpineOptester(threads) {
        ConstructQuantizedInput(input, input_shape, input_scale, input_zero_point, split);
        ConstructOutputRef(output_refs, output_ref_shapes);
        axis_                   = axis;
        output_ref_scales_      = output_scales;
        output_ref_zero_points_ = output_zero_points;
        is_quantized_           = true;
    }

    // 构造输入tensor
    void ConstructInput(const std::vector<ActType> & input,
                        const SpineDims &            input_shape,
                        const std::vector<int64_t> & split = {}) {
        int64_t shape_size = ShapeSize(input_shape);
        if (Input_.data_ == nullptr) {
            Input_.data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
        }
        Input_.shape_ = input_shape;

        auto * tensor_data = Input_.data_.get();
        for (size_t n = 0; n < shape_size; n++) {
            tensor_data[n] = static_cast<ActType>(input[n]);
        }

        // 自定义拆分模式，用tensor传入
        if (!split.empty()) {
            Split_.shape_      = { split.size() };
            int64_t split_size = split.size();
            if (Split_.data_ == nullptr) {
                Split_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, split_size));
            }

            auto * tensor_data = Split_.data_.get();
            for (size_t n = 0; n < split_size; n++) {
                tensor_data[n] = static_cast<int64_t>(split[n]);
            }
        }
    }

    // 构造量化输入tensor
    void ConstructQuantizedInput(const std::vector<ActType> & input,
                                 const SpineDims &            input_shape,
                                 float                        input_scale,
                                 ActType                      input_zero_point,
                                 const std::vector<int64_t> & split = {}) {
        int64_t shape_size = ShapeSize(input_shape);
        if (QuantizedInput_.data_ == nullptr) {
            QuantizedInput_.data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
        }
        QuantizedInput_.shape_                    = input_shape;
        QuantizedInput_.quantize_parameter_shape_ = { 1 };

        if (QuantizedInput_.scale_ == nullptr) {
            QuantizedInput_.scale_ = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, 1));
        }
        if (QuantizedInput_.zero_point_ == nullptr) {
            QuantizedInput_.zero_point_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, 1));
        }

        auto * tensor_data     = QuantizedInput_.data_.get();
        auto * scale_data      = QuantizedInput_.scale_.get();
        auto * zero_point_data = QuantizedInput_.zero_point_.get();

        for (size_t n = 0; n < shape_size; n++) {
            tensor_data[n] = static_cast<ActType>(input[n]);
        }
        scale_data[0]      = input_scale;
        zero_point_data[0] = input_zero_point;

        // 自定义拆分模式，用tensor传入
        if (!split.empty()) {
            Split_.shape_      = { split.size() };
            int64_t split_size = split.size();
            if (Split_.data_ == nullptr) {
                Split_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, split_size));
            }

            auto * tensor_data = Split_.data_.get();
            for (size_t n = 0; n < split_size; n++) {
                tensor_data[n] = static_cast<int64_t>(split[n]);
            }
        }
    }

    // 构造输出tensor理论值
    void ConstructOutputRef(const std::vector<std::vector<ActType>> & output_refs,
                            const std::vector<std::vector<int64_t>> & output_ref_shapes) {
        auto output_size = output_refs.size();
        Output_Refs_.resize(output_size);

        for (size_t i = 0; i < output_size; i++) {
            auto output       = output_refs[i];
            auto output_shape = output_ref_shapes[i];
            auto shape_size   = ShapeSize(output_shape);
            if (Output_Refs_[i].data_ == nullptr) {
                Output_Refs_[i].data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
            }
            Output_Refs_[i].shape_ = output_shape;

            auto * tensor_data = Output_Refs_[i].data_.get();
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<ActType>(output[n]);
            }
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            if (is_quantized_) {
                // 量化计算图
                auto * QuantizeInput_      = MakeTensor("x", true, false);
                auto * QuantizeInputScale_ = MakeTensor("x_scale", true, false);
                AddlInitializers(QuantizeInputScale_);
                auto * QuantizeInputZeroPoint_ = MakeTensor("x_zero_point", true, false);
                AddlInitializers(QuantizeInputZeroPoint_);

                quantize_input_tensors.emplace_back(QuantizeInput_);
                quantize_input_tensors.emplace_back(QuantizeInputScale_);
                quantize_input_tensors.emplace_back(QuantizeInputZeroPoint_);

                // 可选的split参数
                if (Split_.data_ != nullptr) {
                    auto split_in_tensor = MakeTensor("split", true, false);
                    input_tensors.emplace_back(split_in_tensor);
                }

                // 创建DequantizeLinear节点
                auto * dequantize_node = MakeNode("DequantizeLinear", "dequantize_x",
                                                  { QuantizeInput_, QuantizeInputScale_, QuantizeInputZeroPoint_ }, 1);

                // 创建Split节点
                std::vector<::spacemit::framework::SpineTensor *> split_inputs;
                split_inputs.push_back(&dequantize_node->Output(0));
                if (Split_.data_ != nullptr) {
                    split_inputs.push_back(input_tensors[0]);
                }

                int    output_count = Output_Refs_.size();
                auto * split_node   = MakeNode("Split", "split_node", split_inputs, output_count);

                // 设置axis和num_outputs到节点
                split_node->AddAttribute("axis", axis_);
                split_node->AddAttribute("num_outputs", output_count);

                // 对每个输出进行量化
                for (int i = 0; i < output_count; i++) {
                    auto & split_output = split_node->Output(i);

                    auto * QuantizeOutputScale_ = MakeTensor("y_" + std::to_string(i) + "_scale", true, false);
                    AddlInitializers(QuantizeOutputScale_);
                    auto * QuantizeOutputZeroPoint_ = MakeTensor("y_" + std::to_string(i) + "_zero_point", true, false);
                    AddlInitializers(QuantizeOutputZeroPoint_);

                    auto * quantize_node =
                        MakeNode("QuantizeLinear", "quantize_y_" + std::to_string(i),
                                 { &split_output, QuantizeOutputScale_, QuantizeOutputZeroPoint_ }, 1);

                    auto & output_tensor = quantize_node->Output(0);
                    output_tensors.push_back(&output_tensor);
                    AddOutputs(&output_tensor);

                    quantize_output_tensors.emplace_back(QuantizeOutputScale_);
                    quantize_output_tensors.emplace_back(QuantizeOutputZeroPoint_);
                }
            }
            // 非量化计算图
            else {
                // 准备输入tensor
                auto * x_in_tensor = MakeTensor("x", true, false);
                input_tensors.emplace_back(x_in_tensor);
                if (Split_.data_ != nullptr) {
                    auto split_in_tensor = MakeTensor("split", true, false);
                    input_tensors.emplace_back(split_in_tensor);
                }

                // 创建计算节点
                int    output_count = Output_Refs_.size();
                auto * split_node   = MakeNode("Split", "split_node", input_tensors, output_count);

                // 设置axis和num_outputs到节点
                split_node->AddAttribute("axis", axis_);
                split_node->AddAttribute("num_outputs", output_count);

                // 拿到输出tensor
                for (size_t i = 0; i < output_count; i++) {
                    auto & output_tensor = split_node->Output(i);
                    output_tensors.push_back(&output_tensor);
                    AddOutputs(&output_tensor);
                }
            }
            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        if (is_quantized_) {
            // 量化输入
            if constexpr (std::is_same_v<ActType, float>) {
                input_data.emplace(quantize_input_tensors[0]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             QuantizedInput_.shape_),
                                       QuantizedInput_.data_.get()));
                input_data.emplace(quantize_input_tensors[1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             QuantizedInput_.quantize_parameter_shape_),
                                       QuantizedInput_.scale_.get()));
                input_data.emplace(quantize_input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             QuantizedInput_.quantize_parameter_shape_),
                                       QuantizedInput_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(
                    quantize_input_tensors[0]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, QuantizedInput_.shape_),
                        QuantizedInput_.data_.get()));
                input_data.emplace(quantize_input_tensors[1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             QuantizedInput_.quantize_parameter_shape_),
                                       QuantizedInput_.scale_.get()));
                input_data.emplace(quantize_input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                             QuantizedInput_.quantize_parameter_shape_),
                                       QuantizedInput_.zero_point_.get()));
            }

            // 自定义拆分列表
            if (Split_.data_ != nullptr) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kInt64, Split_.shape_),
                                                                 Split_.data_.get()));
            }

            // 输出量化参数
            auto output_count = Output_Refs_.size();
            for (size_t i = 0; i < output_count; i++) {
                input_data.emplace(quantize_output_tensors[i * 2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_ref_scales_[i]));

                if constexpr (std::is_same_v<ActType, float>) {
                    input_data.emplace(
                        quantize_output_tensors[i * 2 + 1]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                            &output_ref_zero_points_[i]));
                } else if constexpr (std::is_same_v<ActType, int8_t>) {
                    input_data.emplace(quantize_output_tensors[i * 2 + 1]->Name(),
                                       ::spacemit::framework::OnnxTensorData(
                                           ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                           &output_ref_zero_points_[i]));
                }
            }
        } else {
            // 把tensor数据放入map中
            input_data.emplace(
                input_tensors[0]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(GetDataType(), Input_.shape_), Input_.data_.get()));
            // 自定义拆分存放
            if (Split_.data_ != nullptr) {
                input_data.emplace(input_tensors[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kInt64, Split_.shape_),
                                                                 Split_.data_.get()));
            }
        }

        // 推理
        Execute(input_data, output_data);

        // 取出计算结果
        auto output_count = Output_Refs_.size();
        for (size_t i = 0; i < output_count; i++) {
            auto   output_ref_shape = Output_Refs_[i].shape_;
            auto & output_name      = output_tensors[i]->Name();
            ASSERT_TRUE(output_data.find(output_name) != output_data.end())
                << "output name " << output_name << " not found";
            auto & output_tensor = output_data.find(output_name)->second;

            // 进行比较
            auto   output_numel      = ShapeSize(output_ref_shape);
            auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
            auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
            auto * output_ref        = reinterpret_cast<ActType *>(Output_Refs_[i].data_.get());

            if (is_quantized_) {
                CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 0.0f, 0.0f);
            } else {
                CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
            }
        }
    }

  private:
    DLDataType GetDataType() const {
        if constexpr (std::is_same_v<ActType, float>) {
            return ::spacemit::core::dtype::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return ::spacemit::core::dtype::kFloat16;
        } else if constexpr (std::is_same_v<ActType, int32_t>) {
            return ::spacemit::core::dtype::kInt32;
        } else if constexpr (std::is_same_v<ActType, uint32_t>) {
            // Use signed storage of the same width for the raw u32 payload.
            // Keep uint32_t coverage limited to Split byte-copy tests; downstream
            // signedness-sensitive ops need a real u32 type before accepting uint32_t.
            return ::spacemit::core::dtype::kInt32;
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            return ::spacemit::core::dtype::kInt8;
        } else if constexpr (std::is_same_v<ActType, uint8_t>) {
            return ::spacemit::core::dtype::kUInt8;
        } else if constexpr (std::is_same_v<ActType, bool>) {
            // Bool tensors are stored as 0/1 bytes in the u8 backing type.
            return ::spacemit::core::dtype::kUInt8;
        } else {
            static_assert(sizeof(ActType) == 0, "Unsupported ActType in Split GetDataType()");
            return ::spacemit::core::dtype::kUndefined;
        }
    }

    // 输入tensor
    FloatTensor<ActType>              Input_;
    // 自定义拆分列表
    FloatTensor<int64_t>              Split_;
    // 输出tensor列表
    std::vector<FloatTensor<ActType>> Output_Refs_;
    int                               axis_{ -1 };

    // 量化变量
    bool                     is_quantized_{ false };
    QuantizedTensor<ActType> QuantizedInput_;
    std::vector<float>       output_ref_scales_;
    std::vector<ActType>     output_ref_zero_points_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
    std::vector<::spacemit::framework::SpineTensor *> quantize_input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> quantize_output_tensors;
};
enum class SplitShapeKind {
    ThreeD_Axis0,
    ThreeD_Axis1,
    ThreeD_Axis2,
    TwoD_Axis0_Split24,
    TwoD_Axis1_Split24,
};

struct SplitCase {
    std::string    name;
    SplitShapeKind shape_kind;
    int64_t        threads;
};

static void PrintTo(const SplitCase & split_case, std::ostream * os) {
    *os << "SplitCase{";
    *os << "name=" << split_case.name;
    *os << ", threads=" << split_case.threads;
    *os << "}";
}

static std::vector<SplitCase> GetSplitCases() {
    // Include multi-thread cases to expose k1/k3 qemu TCM setup gaps.
    return {
        { "ThreeD_Axis0_T1",       SplitShapeKind::ThreeD_Axis0,       1 },
        { "ThreeD_Axis1_T1",       SplitShapeKind::ThreeD_Axis1,       1 },
        { "ThreeD_Axis2_T1",       SplitShapeKind::ThreeD_Axis2,       1 },
        { "TwoD_Axis0_Split24_T1", SplitShapeKind::TwoD_Axis0_Split24, 1 },
        { "TwoD_Axis1_Split24_T1", SplitShapeKind::TwoD_Axis1_Split24, 1 },
        { "ThreeD_Axis0_T2",       SplitShapeKind::ThreeD_Axis0,       2 },
        { "ThreeD_Axis1_T4",       SplitShapeKind::ThreeD_Axis1,       4 },
        { "TwoD_Axis1_Split24_T2", SplitShapeKind::TwoD_Axis1_Split24, 2 },
    };
}

static std::string SplitCaseName(const ::testing::TestParamInfo<SplitCase> & info) {
    return info.param.name;
}

template <typename T> static std::vector<T> MakeSeq(int start, int end_inclusive) {
    std::vector<T> v;
    v.reserve(static_cast<size_t>(end_inclusive - start + 1));
    for (int i = start; i <= end_inclusive; ++i) {
        if constexpr (std::is_same_v<T, bool>) {
            // Preserve an index-derived non-uniform pattern for bool split boundary checks.
            v.push_back((i % 2) == 0);
        } else {
            v.push_back(static_cast<T>(i));
        }
    }
    return v;
}

// y0: 1..27, y1: 28..54, y2: 55..81（3x3x3）
template <typename T> static void Make3DOutputs(std::vector<T> & y0, std::vector<T> & y1, std::vector<T> & y2) {
    y0 = MakeSeq<T>(1, 27);
    y1 = MakeSeq<T>(28, 54);
    y2 = MakeSeq<T>(55, 81);
}

template <typename T> static std::vector<T> Make3DX_Axis0() {
    // shape {9,3,3}, axis=0 split 成 3 个 {3,3,3}，x 就是 1..81 顺序
    return MakeSeq<T>(1, 81);
}

template <typename T>
static std::vector<T> Make3DX_Axis1(const std::vector<T> & y0, const std::vector<T> & y1, const std::vector<T> & y2) {
    // x_shape {3,9,3}, axis=1, 把 y0/y1/y2 沿 axis1 拼起来
    std::vector<T> x(81);

    auto y_at = [&](const std::vector<T> & y, int i0, int i1, int i2) -> T {
        // y shape {3,3,3}, row-major: ((i0*3 + i1)*3 + i2)
        return y[(i0 * 3 + i1) * 3 + i2];
    };

    for (int i0 = 0; i0 < 3; ++i0) {
        for (int i1 = 0; i1 < 9; ++i1) {
            const int block = i1 / 3;  // 0=y0,1=y1,2=y2
            const int inner = i1 % 3;
            for (int i2 = 0; i2 < 3; ++i2) {
                const int idx = (i0 * 9 + i1) * 3 + i2;
                if (block == 0) {
                    x[idx] = y_at(y0, i0, inner, i2);
                } else if (block == 1) {
                    x[idx] = y_at(y1, i0, inner, i2);
                } else {
                    x[idx] = y_at(y2, i0, inner, i2);
                }
            }
        }
    }

    return x;
}

template <typename T>
static std::vector<T> Make3DX_Axis2(const std::vector<T> & y0, const std::vector<T> & y1, const std::vector<T> & y2) {
    // x_shape {3,3,9}, axis=2, 把 y0/y1/y2 沿 axis2 拼起来
    std::vector<T> x(81);

    auto y_at = [&](const std::vector<T> & y, int i0, int i1, int i2) -> T {
        return y[(i0 * 3 + i1) * 3 + i2];
    };

    for (int i0 = 0; i0 < 3; ++i0) {
        for (int i1 = 0; i1 < 3; ++i1) {
            for (int i2 = 0; i2 < 9; ++i2) {
                const int block = i2 / 3;  // 0=y0,1=y1,2=y2
                const int inner = i2 % 3;
                const int idx   = (i0 * 3 + i1) * 9 + i2;
                if (block == 0) {
                    x[idx] = y_at(y0, i0, i1, inner);
                } else if (block == 1) {
                    x[idx] = y_at(y1, i0, i1, inner);
                } else {
                    x[idx] = y_at(y2, i0, i1, inner);
                }
            }
        }
    }

    return x;
}

template <typename T> static void Make2D_Axis0_Split24(std::vector<T> & x, std::vector<T> & y0, std::vector<T> & y1) {
    // x_shape {6,3}, split {2,4} along axis0
    x  = MakeSeq<T>(1, 18);
    y0 = MakeSeq<T>(1, 6);   // first 2*3
    y1 = MakeSeq<T>(7, 18);  // remaining 4*3
}

template <typename T> static void Make2D_Axis1_Split24(std::vector<T> & x, std::vector<T> & y0, std::vector<T> & y1) {
    // x_shape {3,6}, split {2,4} along axis1
    // x is 1..18 row-major 3x6
    x = MakeSeq<T>(1, 18);

    y0.clear();
    y1.clear();
    y0.reserve(3 * 2);
    y1.reserve(3 * 4);

    // Row-major: row r, col c => idx r*6+c
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 6; ++c) {
            const T v = x[r * 6 + c];
            if (c < 2) {
                y0.push_back(v);
            } else {
                y1.push_back(v);
            }
        }
    }
}

static inline int8_t ClampInt8(int32_t q) {
    if (q > 127) {
        q = 127;
    }
    if (q < -128) {
        q = -128;
    }
    return static_cast<int8_t>(q);
}

static std::vector<int8_t> QuantizeVecToS8(const std::vector<float> & src, float scale, int8_t zp) {
    std::vector<int8_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const int32_t q = static_cast<int32_t>(std::round(static_cast<double>(src[i]) / scale) + zp);
        out[i]          = ClampInt8(q);
    }
    return out;
}

template <typename ActType> static void RunSplitCase(const SplitCase & c) {
    switch (c.shape_kind) {
        case SplitShapeKind::ThreeD_Axis0:
            {
                std::vector<ActType> y0, y1, y2;
                Make3DOutputs(y0, y1, y2);

                const std::vector<ActType> x = Make3DX_Axis0<ActType>();

                SpineDims x_shape{ 9, 3, 3 };
                SpineDims y_shape{ 3, 3, 3 };

                SpineSplitOpTester<ActType> test(x, x_shape, { y0, y1, y2 }, { y_shape, y_shape, y_shape },
                                                 /*axis=*/0, {}, c.threads);
                test.Run();
                break;
            }
        case SplitShapeKind::ThreeD_Axis1:
            {
                std::vector<ActType> y0, y1, y2;
                Make3DOutputs(y0, y1, y2);

                const std::vector<ActType> x = Make3DX_Axis1<ActType>(y0, y1, y2);

                SpineDims x_shape{ 3, 9, 3 };
                SpineDims y_shape{ 3, 3, 3 };

                SpineSplitOpTester<ActType> test(x, x_shape, { y0, y1, y2 }, { y_shape, y_shape, y_shape },
                                                 /*axis=*/1, {}, c.threads);
                test.Run();
                break;
            }
        case SplitShapeKind::ThreeD_Axis2:
            {
                std::vector<ActType> y0, y1, y2;
                Make3DOutputs(y0, y1, y2);

                const std::vector<ActType> x = Make3DX_Axis2<ActType>(y0, y1, y2);

                SpineDims x_shape{ 3, 3, 9 };
                SpineDims y_shape{ 3, 3, 3 };

                SpineSplitOpTester<ActType> test(x, x_shape, { y0, y1, y2 }, { y_shape, y_shape, y_shape },
                                                 /*axis=*/2, {}, c.threads);
                test.Run();
                break;
            }
        case SplitShapeKind::TwoD_Axis0_Split24:
            {
                std::vector<ActType> x, y0, y1;
                Make2D_Axis0_Split24(x, y0, y1);

                SpineDims            x_shape{ 6, 3 };
                SpineDims            y0_shape{ 2, 3 };
                SpineDims            y1_shape{ 4, 3 };
                std::vector<int64_t> split{ 2, 4 };

                SpineSplitOpTester<ActType> test(x, x_shape, { y0, y1 }, { y0_shape, y1_shape }, /*axis=*/0, split,
                                                 c.threads);
                test.Run();
                break;
            }
        case SplitShapeKind::TwoD_Axis1_Split24:
            {
                std::vector<ActType> x, y0, y1;
                Make2D_Axis1_Split24(x, y0, y1);

                SpineDims            x_shape{ 3, 6 };
                SpineDims            y0_shape{ 3, 2 };
                SpineDims            y1_shape{ 3, 4 };
                std::vector<int64_t> split{ 2, 4 };

                SpineSplitOpTester<ActType> test(x, x_shape, { y0, y1 }, { y0_shape, y1_shape }, /*axis=*/1, split,
                                                 c.threads);
                test.Run();
                break;
            }
    }
}

template <typename ActType> class SplitTestSuite : public ::testing::TestWithParam<SplitCase> {};

using SplitF32Test  = SplitTestSuite<float>;
using SplitF16Test  = SplitTestSuite<_spe_fp16_>;
using SplitS32Test  = SplitTestSuite<int32_t>;
using SplitU32Test  = SplitTestSuite<uint32_t>;
using SplitS8Test   = SplitTestSuite<int8_t>;
using SplitU8Test   = SplitTestSuite<uint8_t>;
using SplitBoolTest = SplitTestSuite<bool>;

TEST_P(SplitF32Test, Run) {
    RunSplitCase<float>(GetParam());
}

TEST_P(SplitF16Test, Run) {
    RunSplitCase<_spe_fp16_>(GetParam());
}

TEST_P(SplitS32Test, Run) {
    RunSplitCase<int32_t>(GetParam());
}

TEST_P(SplitU32Test, Run) {
    RunSplitCase<uint32_t>(GetParam());
}

TEST_P(SplitS8Test, Run) {
    RunSplitCase<int8_t>(GetParam());
}

TEST_P(SplitU8Test, Run) {
    RunSplitCase<uint8_t>(GetParam());
}

TEST_P(SplitBoolTest, Run) {
    RunSplitCase<bool>(GetParam());
}

TEST(SplitQuantizedTest, S8_ThreeD_Axis0) {
    // 与原用例一致：x/y 都是 1..81 的切片，输入/输出 scale/zp 相同
    std::vector<int8_t> y0, y1, y2;
    Make3DOutputs(y0, y1, y2);

    const std::vector<int8_t> x = Make3DX_Axis0<int8_t>();

    SpineDims x_shape{ 9, 3, 3 };
    SpineDims y_shape{ 3, 3, 3 };

    const float  input_scale = 0.125f;
    const int8_t input_zp    = -20;

    std::vector<float>  out_scales = { 0.125f, 0.125f, 0.125f };
    std::vector<int8_t> out_zps    = { -20, -20, -20 };

    SpineSplitOpTester<int8_t> test(x, x_shape, input_scale, input_zp, { y0, y1, y2 }, { y_shape, y_shape, y_shape },
                                    out_scales, out_zps, /*axis=*/0);
    test.Run();
}

TEST(SplitF32RegressionTest, LegacyUnevenSplitFeedsReshape) {
    // Split-11 stores unequal output sizes in an attribute. Ignoring it changes
    // the value branch's element count and breaks the following attention reshape.
    SpineOptester test;
    auto *        input = test.MakeTensor("x", true, false);
    auto *        split = test.MakeNode("Split", "legacy_split", { input }, 3);
    split->SetSinceVersion(11);
    split->AddAttribute("axis", 1);
    split->AddAttribute("split", SpineDims{ 1, 1, 2 });

    auto * shape = test.MakeTensor("shape", true, false);
    test.AddlInitializers(shape);
    auto * reshape = test.MakeNode("Reshape", "reshape_value_branch", { &split->Output(2), shape }, 1);
    test.AddOutputs(&reshape->Output(0));
    test.CreateExecutor();

    std::vector<float> values{ 0, 1, 2, 3, 4, 5, 6, 7 };
    SpineDims          output_shape{ 4 };
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;
    inputs.emplace(
        "x", ::spacemit::framework::OnnxTensorData(
                 ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 2, 4 }), values.data()));
    inputs.emplace("shape", ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, { 1 }),
                                output_shape.data()));
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> outputs;
    ASSERT_NO_THROW(test.Execute(inputs, outputs));

    auto & output = outputs.at(reshape->Output(0).Name());
    ASSERT_EQ(output.tensor_info.shape, output_shape);
    const auto *             actual = static_cast<const float *>(output.GetBufferRaw());
    const std::vector<float> expected{ 2, 3, 6, 7 };
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]);
    }
}

INSTANTIATE_TEST_SUITE_P(Split, SplitF32Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitF16Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitS32Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitU32Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitS8Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitU8Test, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);
INSTANTIATE_TEST_SUITE_P(Split, SplitBoolTest, ::testing::ValuesIn(GetSplitCases()), SplitCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
