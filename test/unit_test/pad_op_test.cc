// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

// ---------------------------------------------------------------------------
// dtype mapping
// ---------------------------------------------------------------------------

template <typename T> DLDataType GetPadDataType() {
    if constexpr (std::is_same_v<T, float>) {
        return ::spacemit::core::dtype::kFloat32;
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return ::spacemit::core::dtype::kInt8;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return ::spacemit::core::dtype::kUInt8;
    } else {
        static_assert(!sizeof(T), "Unsupported Pad test dtype");
    }
}

template <typename T> static std::optional<float> GetConstantPadValue() {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return 7.0f;
    } else {
        return -1.0f;
    }
}

// ---------------------------------------------------------------------------
// input / reference builders
// ---------------------------------------------------------------------------

template <typename T> std::vector<T> MakeSequentialValues(int64_t count) {
    std::vector<T> values(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        // keep values in a safe range for all dtypes
        values[static_cast<size_t>(i)] = static_cast<T>(i % 100);
    }
    return values;
}

static SpineDims ComputePadOutputShape(const SpineDims & input_shape, const std::vector<int64_t> & pads) {
    const size_t rank = input_shape.size();
    SpineDims    output_shape(rank);
    for (size_t i = 0; i < rank; ++i) {
        output_shape[i] = input_shape[i] + pads[i] + pads[i + rank];
    }
    return output_shape;
}

static int64_t NormalizeReflectIndex(int64_t index, int64_t size) {
    if (size <= 1) {
        return 0;
    }
    while (index < 0 || index >= size) {
        if (index < 0) {
            index = -index;
        } else {
            index = 2 * size - 2 - index;
        }
    }
    return index;
}

template <typename T>
static std::vector<T> BuildPadReference(const std::vector<T> &       input,
                                        const SpineDims &            input_shape,
                                        const std::vector<int64_t> & pads,
                                        std::optional<float>         value,
                                        const std::string &          mode) {
    const size_t rank         = input_shape.size();
    auto         output_shape = ComputePadOutputShape(input_shape, pads);

    std::vector<int64_t> in_strides(rank, 1);
    std::vector<int64_t> out_strides(rank, 1);
    for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
        in_strides[static_cast<size_t>(i)] =
            in_strides[static_cast<size_t>(i + 1)] * input_shape[static_cast<size_t>(i + 1)];
        out_strides[static_cast<size_t>(i)] =
            out_strides[static_cast<size_t>(i + 1)] * output_shape[static_cast<size_t>(i + 1)];
    }

    const int64_t  output_numel   = SpineOptester::ShapeSize(output_shape);
    const T        constant_value = static_cast<T>(value.value_or(0.0f));
    std::vector<T> output(static_cast<size_t>(output_numel));

    std::vector<int64_t> out_coord(rank, 0);
    std::vector<int64_t> in_coord(rank, 0);

    for (int64_t out_index = 0; out_index < output_numel; ++out_index) {
        int64_t tmp = out_index;
        for (size_t d = 0; d < rank; ++d) {
            out_coord[d] = tmp / out_strides[d];
            tmp %= out_strides[d];
        }

        bool use_constant = false;
        for (size_t d = 0; d < rank; ++d) {
            const int64_t shifted = out_coord[d] - pads[d];
            if (mode == "constant") {
                if (shifted < 0 || shifted >= input_shape[d]) {
                    use_constant = true;
                    break;
                }
                in_coord[d] = shifted;
            } else if (mode == "edge") {
                in_coord[d] = std::clamp<int64_t>(shifted, 0, input_shape[d] - 1);
            } else {  // reflect
                in_coord[d] = NormalizeReflectIndex(shifted, input_shape[d]);
            }
        }

        if (use_constant) {
            output[static_cast<size_t>(out_index)] = constant_value;
            continue;
        }

        int64_t in_index = 0;
        for (size_t d = 0; d < rank; ++d) {
            in_index += in_coord[d] * in_strides[d];
        }
        output[static_cast<size_t>(out_index)] = input[static_cast<size_t>(in_index)];
    }

    return output;
}

// ---------------------------------------------------------------------------
// SpinePadOpTester
// ---------------------------------------------------------------------------

template <typename T> class SpinePadOpTester : public SpineOptester {
  public:
    SpinePadOpTester(const std::vector<T> &       input,
                     const SpineDims &            input_shape,
                     const std::vector<int64_t> & pads,
                     std::optional<float>         value,
                     const std::string &          mode,
                     const std::vector<T> &       output_ref,
                     const SpineDims &            output_shape,
                     int64_t                      threads = 1) :
        SpineOptester(threads),
        mode_(mode) {
        ConstructInput(input, input_shape, pads, value);
        ConstructOutputRef(output_ref, output_shape);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor = MakeTensor("x", true, false);
            input_tensors_.push_back(x_tensor);

            auto * pads_tensor = MakeTensor("pads", true, false);
            AddlInitializers(pads_tensor);
            input_tensors_.push_back(pads_tensor);

            std::vector<::spacemit::framework::SpineTensor *> pad_inputs = { x_tensor, pads_tensor };
            if (Value_.data_ != nullptr) {
                auto * value_tensor = MakeTensor("value", true, false);
                AddlInitializers(value_tensor);
                input_tensors_.push_back(value_tensor);
                pad_inputs.push_back(value_tensor);
            }

            auto * pad_node = MakeNode("Pad", "pad_node", pad_inputs, 1);
            pad_node->AddAttribute("mode", mode_);

            auto & output_tensor = pad_node->Output(0);
            output_tensors_.push_back(&output_tensor);
            AddOutputs(&output_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(
            input_tensors_[0]->Name(),
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(GetPadDataType<T>(), Input_.shape_), Input_.data_.get()));
        input_data.emplace(input_tensors_[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Pads_.shape_),
                               Pads_.data_.get()));
        if (Value_.data_ != nullptr) {
            input_data.emplace(input_tensors_[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                              ::spacemit::framework::OnnxTensorInfo(
                                                                  ::spacemit::core::dtype::kFloat32, Value_.shape_),
                                                              Value_.data_.get()));
        }

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor_ref = output_data.find(output_name)->second;
        ASSERT_EQ(output_tensor_ref.tensor_info.shape, Output_Ref_.shape_);

        const int64_t ref_numel  = ShapeSize(Output_Ref_.shape_);
        const int64_t pred_numel = ShapeSize(output_tensor_ref.tensor_info.shape);
        auto *        pred       = reinterpret_cast<T *>(output_tensor_ref.GetBufferRaw());
        auto *        ref        = Output_Ref_.data_.get();

        if constexpr (std::is_integral_v<T>) {
            CheckOutput<T>(pred, ref, pred_numel, ref_numel, 0.0, 0.0);
        } else {
            CheckOutput<T>(pred, ref, pred_numel, ref_numel);
        }
    }

  private:
    void ConstructInput(const std::vector<T> &       input,
                        const SpineDims &            input_shape,
                        const std::vector<int64_t> & pads,
                        std::optional<float>         value) {
        const int64_t input_numel = ShapeSize(input_shape);
        if (Input_.data_ == nullptr) {
            Input_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, input_numel));
        }
        Input_.shape_ = input_shape;
        for (int64_t i = 0; i < input_numel; ++i) {
            Input_.data_.get()[i] = input[static_cast<size_t>(i)];
        }

        const int64_t pads_numel = static_cast<int64_t>(pads.size());
        if (Pads_.data_ == nullptr) {
            Pads_.data_ = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, pads_numel));
        }
        Pads_.shape_ = { pads_numel };
        for (int64_t i = 0; i < pads_numel; ++i) {
            Pads_.data_.get()[i] = pads[static_cast<size_t>(i)];
        }

        if (value.has_value()) {
            if (Value_.data_ == nullptr) {
                Value_.data_ = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, 1));
            }
            Value_.shape_         = { 1 };
            Value_.data_.get()[0] = value.value();
        }
    }

    void ConstructOutputRef(const std::vector<T> & output_ref, const SpineDims & output_shape) {
        const int64_t output_numel = ShapeSize(output_shape);
        if (Output_Ref_.data_ == nullptr) {
            Output_Ref_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, output_numel));
        }
        Output_Ref_.shape_ = output_shape;
        for (int64_t i = 0; i < output_numel; ++i) {
            Output_Ref_.data_.get()[i] = output_ref[static_cast<size_t>(i)];
        }
    }

    std::string mode_;

    FloatTensor<T>       Input_;
    FloatTensor<int64_t> Pads_;
    FloatTensor<float>   Value_;
    FloatTensor<T>       Output_Ref_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

// ---------------------------------------------------------------------------
// Parameterized test suite (conv_op_test style)
// Shape: {B, H, W, C}  with  W = H
// Pads:  pad H and W each by 1 on both sides; B and C untouched
// Params: (B, H, C, T)
// ---------------------------------------------------------------------------

// B, H, C, T(threads)
using PadTestParams = std::tuple<int64_t, int64_t, int64_t, int64_t>;

// pad NHWC rank-4: [N_beg, H_beg, W_beg, C_beg, N_end, H_end, W_end, C_end]
const std::vector<int64_t> kPadsBothHW1 = { 0, 1, 1, 0, 0, 1, 1, 0 };  // pad=1 each side
const std::vector<int64_t> kPadsBothHW2 = { 0, 2, 2, 0, 0, 2, 2, 0 };  // pad=2 each side

inline constexpr char kPadModeConstant[] = "constant";
inline constexpr char kPadModeEdge[]     = "edge";
inline constexpr char kPadModeReflect[]  = "reflect";

template <typename DType, const char * Mode, const std::vector<int64_t> & Pads>
class PadTestSuite : public ::testing::TestWithParam<PadTestParams> {
  protected:
    void SetUp() override {
        int64_t B, H, C, T;
        std::tie(B, H, C, T) = GetParam();

        const SpineDims shape{ B, H, H, C };  // W = H

        std::optional<float> value;
        if (std::string_view(Mode) == "constant") {
            value = GetConstantPadValue<DType>();
        }

        auto input        = MakeSequentialValues<DType>(SpineOptester::ShapeSize(shape));
        auto output_ref   = BuildPadReference<DType>(input, shape, Pads, value, Mode);
        auto output_shape = ComputePadOutputShape(shape, Pads);

        SpinePadOpTester<DType> test(input, shape, Pads, value, Mode, output_ref, output_shape, T);
        test.Run();
    }
};

// ---------------------------------------------------------------------------
// Case generation  (B x H x C nested loops, W=H)
// ---------------------------------------------------------------------------

constexpr int64_t kPadMaxInputElements = 8LL * 1024 * 1024;

std::vector<PadTestParams> GeneratePadTestCases() {
    std::vector<PadTestParams> cases;

    for (int64_t b : { 1, 2, 4 }) {
        for (int64_t h : { 10, 100, 300, 400, 800 }) {
            for (int64_t c : { 16, 32, 64, 128, 256, 512, 1024 }) {
                if (b * h * h * c > kPadMaxInputElements) {
                    continue;
                }
                const int64_t threads = (b >= 2 || c >= 256) ? 8 : 4;
                cases.emplace_back(b, h, c, threads);
            }
        }
    }

    return cases;
}

std::string GeneratePadTestCaseName(const ::testing::TestParamInfo<PadTestParams> & info) {
    auto [B, H, C, T] = info.param;
    return "B" + std::to_string(B) + "_H" + std::to_string(H) + "_W" + std::to_string(H) + "_C" + std::to_string(C) +
           "_T" + std::to_string(T);
}

// ---------------------------------------------------------------------------
// Suite aliases: dtype x mode x pad_size
// ---------------------------------------------------------------------------

// float32
using PAD_F32_Constant_P1 = PadTestSuite<float, kPadModeConstant, kPadsBothHW1>;
using PAD_F32_Edge_P1     = PadTestSuite<float, kPadModeEdge, kPadsBothHW1>;
using PAD_F32_Reflect_P1  = PadTestSuite<float, kPadModeReflect, kPadsBothHW1>;
using PAD_F32_Constant_P2 = PadTestSuite<float, kPadModeConstant, kPadsBothHW2>;
using PAD_F32_Edge_P2     = PadTestSuite<float, kPadModeEdge, kPadsBothHW2>;
using PAD_F32_Reflect_P2  = PadTestSuite<float, kPadModeReflect, kPadsBothHW2>;

// fp16
using PAD_F16_Constant_P1 = PadTestSuite<_spe_fp16_, kPadModeConstant, kPadsBothHW1>;
using PAD_F16_Edge_P1     = PadTestSuite<_spe_fp16_, kPadModeEdge, kPadsBothHW1>;
using PAD_F16_Reflect_P1  = PadTestSuite<_spe_fp16_, kPadModeReflect, kPadsBothHW1>;

// int8
using PAD_S8_Constant_P1 = PadTestSuite<int8_t, kPadModeConstant, kPadsBothHW1>;
using PAD_S8_Edge_P1     = PadTestSuite<int8_t, kPadModeEdge, kPadsBothHW1>;
using PAD_S8_Reflect_P1  = PadTestSuite<int8_t, kPadModeReflect, kPadsBothHW1>;

// uint8
using PAD_U8_Constant_P1 = PadTestSuite<uint8_t, kPadModeConstant, kPadsBothHW1>;
using PAD_U8_Edge_P1     = PadTestSuite<uint8_t, kPadModeEdge, kPadsBothHW1>;
using PAD_U8_Reflect_P1  = PadTestSuite<uint8_t, kPadModeReflect, kPadsBothHW1>;

// ---------------------------------------------------------------------------
// TEST_P bodies (all logic is in SetUp)
// ---------------------------------------------------------------------------

TEST_P(PAD_F32_Constant_P1, _) {}

TEST_P(PAD_F32_Edge_P1, _) {}

TEST_P(PAD_F32_Reflect_P1, _) {}

TEST_P(PAD_F32_Constant_P2, _) {}

TEST_P(PAD_F32_Edge_P2, _) {}

TEST_P(PAD_F32_Reflect_P2, _) {}

TEST_P(PAD_F16_Constant_P1, _) {}

TEST_P(PAD_F16_Edge_P1, _) {}

TEST_P(PAD_F16_Reflect_P1, _) {}

TEST_P(PAD_S8_Constant_P1, _) {}

TEST_P(PAD_S8_Edge_P1, _) {}

TEST_P(PAD_S8_Reflect_P1, _) {}

TEST_P(PAD_U8_Constant_P1, _) {}

TEST_P(PAD_U8_Edge_P1, _) {}

TEST_P(PAD_U8_Reflect_P1, _) {}

// ---------------------------------------------------------------------------
// INSTANTIATE: each suite gets the full B/H/C sweep
// ---------------------------------------------------------------------------

// float32 pad=1
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Constant_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Edge_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Reflect_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);

// float32 pad=2
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Constant_P2,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Edge_P2,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F32_Reflect_P2,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);

// fp16 pad=1
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F16_Constant_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F16_Edge_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_F16_Reflect_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);

// int8 pad=1
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_S8_Constant_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest, PAD_S8_Edge_P1, ::testing::ValuesIn(GeneratePadTestCases()), GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_S8_Reflect_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);

// uint8 pad=1
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_U8_Constant_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest, PAD_U8_Edge_P1, ::testing::ValuesIn(GeneratePadTestCases()), GeneratePadTestCaseName);
INSTANTIATE_TEST_SUITE_P(PadTest,
                         PAD_U8_Reflect_P1,
                         ::testing::ValuesIn(GeneratePadTestCases()),
                         GeneratePadTestCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
