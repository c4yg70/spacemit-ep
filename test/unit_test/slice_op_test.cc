// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_slice.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

static int64_t NumelI64(const SpineDims & shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
}

static std::vector<int64_t> TailStridesI64(const SpineDims & shape) {
    std::vector<int64_t> s(shape.size(), 1);
    if (shape.empty()) {
        return s;
    }
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        s[static_cast<size_t>(i)] = s[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return s;
}

static inline int64_t CeilDivPos(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

static inline int64_t SliceLen(int64_t start, int64_t end, int64_t step) {
    if (step > 0) {
        if (end <= start) {
            return 0;
        }
        return CeilDivPos(end - start, step);
    } else {
        if (end >= start) {
            return 0;
        }
        return CeilDivPos(start - end, -step);
    }
}

static inline void NormalizeAxisParams(int64_t dim, int64_t & start, int64_t & end, int64_t step) {
    if (step > 0) {
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }
        if (start < 0) {
            start = 0;
        }
        if (start > dim) {
            start = dim;
        }
        if (end < 0) {
            end = 0;
        }
        if (end > dim) {
            end = dim;
        }
    } else {
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }
        if (start >= dim) {
            start = dim - 1;
        }
        if (start < -1) {
            start = -1;
        }
        if (end >= dim) {
            end = dim - 1;
        }
        if (end < -1) {
            end = -1;
        }
    }
}

template <typename T>
static void ComputeSliceRef(const std::vector<T> &       data,
                            const SpineDims &            data_shape,
                            const std::vector<int64_t> & starts,
                            const std::vector<int64_t> & ends,
                            const std::vector<int64_t> & axes,
                            const std::vector<int64_t> & steps,
                            std::vector<uint8_t> &       out_u8,
                            SpineDims &                  out_shape) {
    const int64_t rank = static_cast<int64_t>(data_shape.size());
    const size_t  k    = starts.size();

    std::vector<int64_t> axes_v = axes;
    if (axes_v.empty()) {
        axes_v.resize(k);
        for (size_t i = 0; i < k; ++i) {
            axes_v[i] = static_cast<int64_t>(i);
        }
    }

    std::vector<int64_t> steps_v = steps;
    if (steps_v.empty()) {
        steps_v.assign(k, 1);
    }

    std::vector<int64_t> starts_full(static_cast<size_t>(rank), 0);
    std::vector<int64_t> steps_full(static_cast<size_t>(rank), 1);
    out_shape = data_shape;

    for (size_t i = 0; i < k; ++i) {
        int64_t axis = axes_v[i];
        if (axis < 0) {
            axis += rank;
        }
        const int64_t dim = data_shape[static_cast<size_t>(axis)];

        int64_t step  = steps_v[i];
        int64_t start = starts[i];
        int64_t end   = ends[i];

        NormalizeAxisParams(dim, start, end, step);

        starts_full[static_cast<size_t>(axis)] = start;
        steps_full[static_cast<size_t>(axis)]  = step;
        out_shape[static_cast<size_t>(axis)]   = SliceLen(start, end, step);
    }

    const auto out_strides = TailStridesI64(out_shape);
    const auto in_strides  = TailStridesI64(data_shape);

    const int64_t out_numel = NumelI64(out_shape);
    out_u8.resize(static_cast<size_t>(out_numel));

    for (int64_t l = 0; l < out_numel; ++l) {
        int64_t in_off = 0;
        for (size_t d = 0; d < out_shape.size(); ++d) {
            const int64_t idx    = (out_shape.empty()) ? 0 : (l / out_strides[d]) % out_shape[d];
            const int64_t in_idx = starts_full[d] + idx * steps_full[d];
            in_off += in_idx * in_strides[d];
        }
        out_u8[static_cast<size_t>(l)] = static_cast<uint8_t>(data[static_cast<size_t>(in_off)]);
    }
}

template <typename InType> class SpineSliceOpTester : public SpineOptester {
  public:
    SpineSliceOpTester(const std::vector<InType> &  data,
                       const SpineDims &            data_shape,
                       const std::vector<int64_t> & starts,
                       const std::vector<int64_t> & ends,
                       const std::vector<int64_t> & axes,
                       const std::vector<int64_t> & steps,
                       const std::vector<InType> &  output_ref,
                       const SpineDims &            output_ref_shape,
                       int64_t                      threads = 1) :
        SpineOptester(threads),
        starts_(starts),
        ends_(ends),
        axes_(axes),
        steps_(steps) {
        ConstructInput(data, data_shape, starts, ends, axes, steps);
        ConstructOutputRef(output_ref, output_ref_shape);
    }

    void ConstructInput(const std::vector<InType> &  data,
                        const SpineDims &            data_shape,
                        const std::vector<int64_t> & starts,
                        const std::vector<int64_t> & ends,
                        const std::vector<int64_t> & axes,
                        const std::vector<int64_t> & steps) {
        const int64_t data_numel = ShapeSize(data_shape);
        const int64_t k          = static_cast<int64_t>(starts.size());

        if (Data_.data_ == nullptr) {
            Data_.data_ = std::move(TestAllocator::MakeUniquePtr<InType>(allocator_, data_numel));
        }
        if (Starts_.data_ == nullptr) {
            Starts_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, k));
        }
        if (Ends_.data_ == nullptr) {
            Ends_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, k));
        }
        if (!axes.empty() && Axes_.data_ == nullptr) {
            Axes_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, k));
        }
        if (!steps.empty() && Steps_.data_ == nullptr) {
            Steps_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, k));
        }

        Data_.shape_   = data_shape;
        Starts_.shape_ = { k };
        Ends_.shape_   = { k };
        if (!axes.empty()) {
            Axes_.shape_ = { k };
        }
        if (!steps.empty()) {
            Steps_.shape_ = { k };
        }

        auto * dptr = Data_.data_.get();
        for (int64_t i = 0; i < data_numel; ++i) {
            dptr[i] = data[static_cast<size_t>(i)];
        }

        auto * sptr = Starts_.data_.get();
        auto * eptr = Ends_.data_.get();
        for (int64_t i = 0; i < k; ++i) {
            sptr[i] = starts[static_cast<size_t>(i)];
            eptr[i] = ends[static_cast<size_t>(i)];
        }

        if (!axes.empty()) {
            auto * aptr = Axes_.data_.get();
            for (int64_t i = 0; i < k; ++i) {
                aptr[i] = axes[static_cast<size_t>(i)];
            }
        }
        if (!steps.empty()) {
            auto * stptr = Steps_.data_.get();
            for (int64_t i = 0; i < k; ++i) {
                stptr[i] = steps[static_cast<size_t>(i)];
            }
        }
    }

    void ConstructOutputRef(const std::vector<InType> & output_ref, const SpineDims & output_ref_shape) {
        const int64_t out_numel = ShapeSize(output_ref_shape);
        if (Output_Ref_.data_ == nullptr) {
            Output_Ref_.data_ = std::move(TestAllocator::MakeUniquePtr<InType>(allocator_, out_numel));
        }
        Output_Ref_.shape_ = output_ref_shape;
        auto * optr        = Output_Ref_.data_.get();
        for (int64_t i = 0; i < out_numel; ++i) {
            optr[i] = output_ref[static_cast<size_t>(i)];
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * data_t   = MakeTensor("data", true, false);
            auto * starts_t = MakeTensor("starts", true, false);
            auto * ends_t   = MakeTensor("ends", true, false);

            input_tensors.push_back(data_t);
            input_tensors.push_back(starts_t);
            input_tensors.push_back(ends_t);

            std::vector<::spacemit::framework::SpineTensor *> inputs = { data_t, starts_t, ends_t };

            if (!axes_.empty()) {
                auto * axes_t = MakeTensor("axes", true, false);
                input_tensors.push_back(axes_t);
                inputs.push_back(axes_t);
            }
            if (!steps_.empty()) {
                auto * steps_t = MakeTensor("steps", true, false);
                input_tensors.push_back(steps_t);
                inputs.push_back(steps_t);
            }

            auto * slice_node = MakeNode("Slice", "slice_node", inputs, 1);

            auto & output_tensor = slice_node->Output(0);
            output_tensors.push_back(&output_tensor);
            AddOutputs(&output_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        if constexpr (std::is_same_v<InType, float>) {
            input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, Data_.shape_),
                                                             Data_.data_.get()));
        } else if constexpr (std::is_same_v<InType, int8_t>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, Data_.shape_),
                                   Data_.data_.get()));
        } else if constexpr (std::is_same_v<InType, uint8_t>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, Data_.shape_),
                                   Data_.data_.get()));
        } else {
            static_assert(!sizeof(InType), "SpineSliceOpTester: unsupported InType");
        }

        input_data.emplace(input_tensors[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Starts_.shape_),
                               Starts_.data_.get()));
        input_data.emplace(input_tensors[2]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Ends_.shape_),
                               Ends_.data_.get()));

        if (!axes_.empty()) {
            input_data.emplace("axes",
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Axes_.shape_),
                                   Axes_.data_.get()));
        }
        if (!steps_.empty()) {
            input_data.emplace(
                "steps", ::spacemit::framework::OnnxTensorData(
                             ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Steps_.shape_),
                             Steps_.data_.get()));
        }

        Execute(input_data, output_data);

        auto & out_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(out_name) != output_data.end()) << "output name " << out_name << " not found";
        auto & out_tensor = output_data.find(out_name)->second;

        const int64_t ref_numel  = ShapeSize(Output_Ref_.shape_);
        const int64_t pred_numel = ShapeSize(out_tensor.tensor_info.shape);

        auto * pred = reinterpret_cast<InType *>(out_tensor.GetBufferRaw());
        auto * ref  = reinterpret_cast<InType *>(Output_Ref_.data_.get());

        CheckOutput<InType>(pred, ref, pred_numel, ref_numel, 0, 0);
    }

  private:
    std::vector<int64_t> starts_;
    std::vector<int64_t> ends_;
    std::vector<int64_t> axes_;
    std::vector<int64_t> steps_;

    FloatTensor<InType>  Data_;
    FloatTensor<int64_t> Starts_;
    FloatTensor<int64_t> Ends_;
    FloatTensor<int64_t> Axes_;
    FloatTensor<int64_t> Steps_;
    FloatTensor<InType>  Output_Ref_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

template <typename T> struct SliceCase {
    std::string          name;
    int64_t              threads;
    std::vector<T>       data;
    SpineDims            data_shape;
    std::vector<int64_t> starts;
    std::vector<int64_t> ends;
    std::vector<int64_t> axes;
    std::vector<int64_t> steps;
};

using SliceCaseF32 = SliceCase<float>;
using SliceCaseS8  = SliceCase<int8_t>;
using SliceCaseU8  = SliceCase<uint8_t>;

static std::string GenerateSliceCaseNameF32(const ::testing::TestParamInfo<SliceCaseF32> & info) {
    return info.param.name;
}

static std::string GenerateSliceCaseNameS8(const ::testing::TestParamInfo<SliceCaseS8> & info) {
    return info.param.name;
}

static std::string GenerateSliceCaseNameU8(const ::testing::TestParamInfo<SliceCaseU8> & info) {
    return info.param.name;
}

static std::vector<SliceCaseF32> GenerateSliceF32Cases() {
    std::vector<SliceCaseF32> cases;
    auto add = [&](std::string name, std::vector<float> data, SpineDims shape, std::vector<int64_t> starts,
                   std::vector<int64_t> ends, std::vector<int64_t> axes = {}, std::vector<int64_t> steps = {},
                   int64_t threads = 1) {
        cases.push_back(SliceCaseF32{ std::move(name), threads, std::move(data), std::move(shape), std::move(starts),
                                      std::move(ends), std::move(axes), std::move(steps) });
    };

    add("Slice_F32_1D_Basic", { 0.f, 1.f, 2.f, 3.f, 4.f, 5.f }, { 6 }, { 1 }, { 5 });
    add("Slice_F32_1D_Negative", { 0.f, 1.f, 2.f, 3.f, 4.f, 5.f }, { 6 }, { -4 }, { -1 });
    add("Slice_F32_1D_Reverse", { 0.f, 1.f, 2.f, 3.f, 4.f, 5.f }, { 6 }, { -1 }, { -7 }, { 0 }, { -1 });
    add("Slice_F32_2D_Axis1", { 0.f, 1.f, 2.f, 3.f, 4.f, 5.f }, { 2, 3 }, { 1 }, { 3 }, { 1 });
    add("Slice_F32_2D_Step2", { 0.f, 1.f, 2.f, 3.f, 4.f, 5.f }, { 2, 3 }, { 0 }, { 3 }, { 1 }, { 2 });
    add("Slice_F32_3D_MultiAxes", { 0.f,  1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,  10.f, 11.f,
                                    12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f, 21.f, 22.f, 23.f },
        { 2, 3, 4 }, { 0, 1 }, { 2, 4 }, { 0, 2 }, { 1, 2 });

    return cases;
}

static std::vector<SliceCaseS8> GenerateSliceS8Cases() {
    std::vector<SliceCaseS8> cases;
    auto add = [&](std::string name, std::vector<int8_t> data, SpineDims shape, std::vector<int64_t> starts,
                   std::vector<int64_t> ends, std::vector<int64_t> axes = {}, std::vector<int64_t> steps = {},
                   int64_t threads = 1) {
        cases.push_back(SliceCaseS8{ std::move(name), threads, std::move(data), std::move(shape), std::move(starts),
                                     std::move(ends), std::move(axes), std::move(steps) });
    };

    add("Slice_S8_1D_Basic", { 0, 1, 2, 3, 4, 5 }, { 6 }, { 1 }, { 5 });
    add("Slice_S8_1D_Negative", { 0, 1, 2, 3, 4, 5 }, { 6 }, { -4 }, { -1 });
    add("Slice_S8_1D_Reverse", { 0, 1, 2, 3, 4, 5 }, { 6 }, { -1 }, { -7 }, { 0 }, { -1 });
    add("Slice_S8_2D_Axis1", { 0, 1, 2, 3, 4, 5 }, { 2, 3 }, { 1 }, { 3 }, { 1 });
    add("Slice_S8_2D_Step2", { 0, 1, 2, 3, 4, 5 }, { 2, 3 }, { 0 }, { 3 }, { 1 }, { 2 });

    return cases;
}

static std::vector<SliceCaseU8> GenerateSliceU8Cases() {
    std::vector<SliceCaseU8> cases;
    auto add = [&](std::string name, std::vector<uint8_t> data, SpineDims shape, std::vector<int64_t> starts,
                   std::vector<int64_t> ends, std::vector<int64_t> axes = {}, std::vector<int64_t> steps = {},
                   int64_t threads = 1) {
        cases.push_back(SliceCaseU8{ std::move(name), threads, std::move(data), std::move(shape), std::move(starts),
                                     std::move(ends), std::move(axes), std::move(steps) });
    };

    add("Slice_U8_1D_Basic", { 0, 1, 2, 3, 4, 5 }, { 6 }, { 1 }, { 5 });
    add("Slice_U8_1D_Negative", { 0, 1, 2, 3, 4, 5 }, { 6 }, { -4 }, { -1 });
    add("Slice_U8_1D_Reverse", { 0, 1, 2, 3, 4, 5 }, { 6 }, { -1 }, { -7 }, { 0 }, { -1 });
    add("Slice_U8_2D_Axis1", { 0, 1, 2, 3, 4, 5 }, { 2, 3 }, { 1 }, { 3 }, { 1 });
    add("Slice_U8_2D_Step2", { 0, 1, 2, 3, 4, 5 }, { 2, 3 }, { 0 }, { 3 }, { 1 }, { 2 });

    std::vector<uint8_t> memcpy2d_data(static_cast<size_t>(1 * 12 * 868 * 64));
    for (size_t i = 0; i < memcpy2d_data.size(); ++i) {
        memcpy2d_data[i] = static_cast<uint8_t>((i * 13 + i / 7) & 0xff);
    }
    add("Slice_U8_4D_Memcpy2D_Threads4", std::move(memcpy2d_data), { 1, 12, 868, 64 }, { 0 }, { 288 }, { 2 }, { 1 }, 4);

    return cases;
}

class SliceF32TestSuite : public ::testing::TestWithParam<SliceCaseF32> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        std::vector<uint8_t> out_u8;
        SpineDims            out_shape;
        ComputeSliceRef(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_u8, out_shape);

        std::vector<float> out_ref(out_u8.size());
        for (size_t i = 0; i < out_u8.size(); ++i) {
            out_ref[i] = static_cast<float>(out_u8[i]);
        }

        SpineSliceOpTester<float> test(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_ref, out_shape,
                                       c.threads);
        test.Run();
    }
};

class SliceS8TestSuite : public ::testing::TestWithParam<SliceCaseS8> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        std::vector<uint8_t> out_u8;
        SpineDims            out_shape;
        ComputeSliceRef(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_u8, out_shape);

        std::vector<int8_t> out_ref(out_u8.size());
        for (size_t i = 0; i < out_u8.size(); ++i) {
            out_ref[i] = static_cast<int8_t>(out_u8[i]);
        }

        SpineSliceOpTester<int8_t> test(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_ref, out_shape,
                                        c.threads);
        test.Run();
    }
};

class SliceU8TestSuite : public ::testing::TestWithParam<SliceCaseU8> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        std::vector<uint8_t> out_u8;
        SpineDims            out_shape;
        ComputeSliceRef(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_u8, out_shape);

        SpineSliceOpTester<uint8_t> test(c.data, c.data_shape, c.starts, c.ends, c.axes, c.steps, out_u8, out_shape,
                                         c.threads);
        test.Run();
    }
};

TEST_P(SliceF32TestSuite, _) {}

TEST_P(SliceS8TestSuite, _) {}

TEST_P(SliceU8TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(SliceTest,
                         SliceF32TestSuite,
                         ::testing::ValuesIn(GenerateSliceF32Cases()),
                         GenerateSliceCaseNameF32);

INSTANTIATE_TEST_SUITE_P(SliceTest,
                         SliceS8TestSuite,
                         ::testing::ValuesIn(GenerateSliceS8Cases()),
                         GenerateSliceCaseNameS8);

INSTANTIATE_TEST_SUITE_P(SliceTest,
                         SliceU8TestSuite,
                         ::testing::ValuesIn(GenerateSliceU8Cases()),
                         GenerateSliceCaseNameU8);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
