// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_argmax.h"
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

namespace {

inline constexpr char kArgMax[] = "ArgMax";
inline constexpr char kArgMin[] = "ArgMin";

template <typename T> DLDataType GetArgInputDataType() {
    if constexpr (std::is_same_v<T, float>) {
        return ::spacemit::core::dtype::kFloat32;
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return ::spacemit::core::dtype::kInt32;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return ::spacemit::core::dtype::kInt8;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return ::spacemit::core::dtype::kUInt8;
    } else {
        return ::spacemit::core::dtype::kUndefined;
    }
}

}  // namespace

template <typename T> class SpineArgMaxMinOpTester : public SpineOptester {
  public:
    explicit SpineArgMaxMinOpTester(int64_t threads = 1) : SpineOptester(threads) {}

    void SetCase(const std::string & op_type,
                 const SpineDims &   shape,
                 int64_t             axis,
                 int64_t             keepdims,
                 int64_t             select_last_index,
                 bool                inject_ties = false) {
        op_type_           = op_type;
        input_shape_       = shape;
        axis_              = axis;
        keepdims_          = keepdims;
        select_last_index_ = select_last_index;
        inject_ties_       = inject_ties;
    }

    void GenerateInput() {
        auto input_numel = ShapeSize(input_shape_);
        if (input_.data_ == nullptr) {
            input_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, input_numel));
        }
        input_.shape_ = input_shape_;

        for (int64_t i = 0; i < input_numel; ++i) {
            auto value            = static_cast<int32_t>((i * 17 + 11) % 23 - 11);
            input_.data_.get()[i] = static_cast<T>(value);
        }

        if (inject_ties_) {
            InjectAxisTies();
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            BuildGraph();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(
            input_tensor_->Name(),
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(GetArgInputDataType<T>(), input_.shape_), input_.data_.get()));

        SpineDims output_shape;
        ComputeExpected(output_shape);

        Execute(input_data, output_data);

        ASSERT_TRUE(output_data.find(output_tensor_->Name()) != output_data.end())
            << "output name " << output_tensor_->Name() << " not found";

        auto & output_tensor = output_data.find(output_tensor_->Name())->second;
        auto   output_numel  = ShapeSize(output_shape);
        auto   pred_numel    = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred   = reinterpret_cast<int64_t *>(output_tensor.GetBufferRaw());

        EXPECT_EQ(output_tensor.tensor_info.shape, output_shape);
        CheckOutput<int64_t>(output_pred, output_ref_.data(), pred_numel, output_numel, 0, 0);
    }

  private:
    void BuildGraph() {
        SetName("ArgMax_UT");

        input_tensor_ = MakeTensor("X", true, false);
        AddInputs(input_tensor_);

        auto * arg_node = MakeNode(op_type_, op_type_ + "_node", { input_tensor_ }, 1);
        arg_node->AddAttribute("axis", static_cast<int>(axis_));
        arg_node->AddAttribute("keepdims", static_cast<int>(keepdims_));
        arg_node->AddAttribute("select_last_index", static_cast<int>(select_last_index_));

        output_tensor_ = &(arg_node->Output(0));
        AddOutputs(output_tensor_);

        CreateExecutor();
    }

    void ComputeExpected(SpineDims & output_shape) {
        const int64_t rank = static_cast<int64_t>(input_shape_.size());
        int64_t       axis = axis_ < 0 ? axis_ + rank : axis_;

        if (keepdims_ != 0) {
            output_shape       = input_shape_;
            output_shape[axis] = 1;
        } else {
            output_shape.clear();
            for (int64_t i = 0; i < rank; ++i) {
                if (i != axis) {
                    output_shape.push_back(input_shape_[i]);
                }
            }
            if (output_shape.empty()) {
                output_shape.push_back(1);
            }
        }

        const int64_t output_numel = ShapeSize(output_shape);
        output_ref_.assign(output_numel, 0);

        const int64_t outer_size = std::accumulate(input_shape_.begin(), input_shape_.begin() + axis, int64_t{ 1 },
                                                   std::multiplies<int64_t>());
        const int64_t axis_size  = input_shape_[axis];
        const int64_t inner_size = std::accumulate(input_shape_.begin() + axis + 1, input_shape_.end(), int64_t{ 1 },
                                                   std::multiplies<int64_t>());
        const T *     data       = input_.data_.get();

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            const int64_t input_outer_offset  = outer * axis_size * inner_size;
            const int64_t output_outer_offset = outer * inner_size;
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                int64_t best_index = 0;
                T       best_value = data[input_outer_offset + inner];
                for (int64_t a = 1; a < axis_size; ++a) {
                    const T value = data[input_outer_offset + a * inner_size + inner];
                    bool    take  = false;
                    if (op_type_ == "ArgMin") {
                        take = select_last_index_ != 0 ? value <= best_value : value < best_value;
                    } else {
                        take = select_last_index_ != 0 ? value >= best_value : value > best_value;
                    }
                    if (take) {
                        best_value = value;
                        best_index = a;
                    }
                }
                output_ref_[output_outer_offset + inner] = best_index;
            }
        }
    }

    std::string op_type_{ "ArgMax" };
    SpineDims   input_shape_;
    int64_t     axis_{ 0 };
    int64_t     keepdims_{ 1 };
    int64_t     select_last_index_{ 0 };
    bool        inject_ties_{ false };

    FloatTensor<T>                       input_;
    std::vector<int64_t>                 output_ref_;
    ::spacemit::framework::SpineTensor * input_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * output_tensor_{ nullptr };

    void InjectAxisTies() {
        const int64_t rank = static_cast<int64_t>(input_shape_.size());
        int64_t       axis = axis_ < 0 ? axis_ + rank : axis_;

        const int64_t outer_size = std::accumulate(input_shape_.begin(), input_shape_.begin() + axis, int64_t{ 1 },
                                                   std::multiplies<int64_t>());
        const int64_t axis_size  = input_shape_[axis];
        const int64_t inner_size = std::accumulate(input_shape_.begin() + axis + 1, input_shape_.end(), int64_t{ 1 },
                                                   std::multiplies<int64_t>());

        if (axis_size < 2) {
            return;
        }

        T * data = input_.data_.get();
        for (int64_t outer = 0; outer < outer_size; ++outer) {
            const int64_t input_outer_offset = outer * axis_size * inner_size;
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                for (int64_t a = 0; a < axis_size; ++a) {
                    data[input_outer_offset + a * inner_size + inner] =
                        op_type_ == "ArgMin" ? static_cast<T>(9) : static_cast<T>(1);
                }
                data[input_outer_offset + inner] = op_type_ == "ArgMin" ? static_cast<T>(1) : static_cast<T>(9);
                data[input_outer_offset + (axis_size - 1) * inner_size + inner] =
                    op_type_ == "ArgMin" ? static_cast<T>(1) : static_cast<T>(9);
            }
        }
    }
};

using ArgMaxMinTestParams = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

static SpineDims GetArgMaxShape(int64_t B, int64_t H, int64_t C) {
    return { B, H, H, C };
}

std::vector<ArgMaxMinTestParams> GenerateArgMaxFloatCases() {
    std::vector<ArgMaxMinTestParams> test_cases;

    // B, H, C, axis, keepdims, select_last_index, threads, inject_ties
    for (int64_t B : { 1, 2, 4 }) {
        for (int64_t H : { 224, 480 }) {
            for (int64_t C : { 64, 256 }) {
                for (int64_t T : { 1, 4 }) {
                    test_cases.push_back(std::make_tuple(B, H, C, 3, 1, 0, T, 0));
                }
            }
        }
    }

    // test_cases.push_back(std::make_tuple(1, 3, 4, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 3, 4, -1, 0, 0, 1, 0));
    // test_cases.push_back(std::make_tuple(2, 3, 4, 2, 1, 0, 4, 0)); //TODO:非连续情况
    return test_cases;
}

std::vector<ArgMaxMinTestParams> GenerateArgMaxIntegerCases() {
    std::vector<ArgMaxMinTestParams> test_cases;

    // B, H, C, axis, keepdims, select_last_index, threads, inject_ties
    for (int64_t B : { 1, 2, 4 }) {
        for (int64_t H : { 224, 480 }) {
            for (int64_t C : { 64, 256 }) {
                for (int64_t T : { 1, 4 }) {
                    test_cases.push_back(std::make_tuple(B, H, C, 3, 1, 0, T, 0));
                }
            }
        }
    }

    // test_cases.push_back(std::make_tuple(1, 3, 4, 3, 1, 1, 1, 1)); // TODO:select_last_index not supported for integer types
    test_cases.push_back(std::make_tuple(1, 3, 4, -1, 0, 0, 1, 0));
    return test_cases;
}

std::string GenerateArgMaxMinTestCasesName(const ::testing::TestParamInfo<ArgMaxMinTestParams> & info) {
    auto B                 = std::get<0>(info.param);
    auto H                 = std::get<1>(info.param);
    auto C                 = std::get<2>(info.param);
    auto axis              = std::get<3>(info.param);
    auto keepdims          = std::get<4>(info.param);
    auto select_last_index = std::get<5>(info.param);
    auto threads           = std::get<6>(info.param);
    auto inject_ties       = std::get<7>(info.param);

    auto axis_str = axis < 0 ? "neg" + std::to_string(-axis) : std::to_string(axis);
    return "B" + std::to_string(B) + "_H" + std::to_string(H) + "_W" + std::to_string(H) + "_C" + std::to_string(C) +
           "_A" + axis_str + "_K" + std::to_string(keepdims) + "_L" + std::to_string(select_last_index) + "_T" +
           std::to_string(threads) + "_Tie" + std::to_string(inject_ties);
}

template <typename T, const char * op_type>
class ArgMaxMinTestSuite : public ::testing::TestWithParam<ArgMaxMinTestParams> {
  protected:
    void SetUp() override {
        int64_t B, H, C, axis, keepdims, select_last_index, threads, inject_ties;
        std::tie(B, H, C, axis, keepdims, select_last_index, threads, inject_ties) = GetParam();

        SpineArgMaxMinOpTester<T> test(threads);
        test.SetCase(op_type, GetArgMaxShape(B, H, C), axis, keepdims, select_last_index, inject_ties != 0);
        test.GenerateInput();
        test.Run();
    }
};

template class ArgMaxMinTestSuite<float, kArgMax>;
template class ArgMaxMinTestSuite<float, kArgMin>;
template class ArgMaxMinTestSuite<_spe_fp16_, kArgMax>;
template class ArgMaxMinTestSuite<int32_t, kArgMin>;
template class ArgMaxMinTestSuite<int8_t, kArgMax>;
template class ArgMaxMinTestSuite<uint8_t, kArgMin>;

using ARGMAX_FLOAT_F32 = ArgMaxMinTestSuite<float, kArgMax>;
using ARGMIN_FLOAT_F32 = ArgMaxMinTestSuite<float, kArgMin>;
using ARGMAX_FLOAT_F16 = ArgMaxMinTestSuite<_spe_fp16_, kArgMax>;
using ARGMIN_FLOAT_F16 = ArgMaxMinTestSuite<_spe_fp16_, kArgMin>;
using ARGMIN_INT32     = ArgMaxMinTestSuite<int32_t, kArgMin>;
using ARGMAX_INT8      = ArgMaxMinTestSuite<int8_t, kArgMax>;
using ARGMIN_UINT8     = ArgMaxMinTestSuite<uint8_t, kArgMin>;

TEST_P(ARGMAX_FLOAT_F32, _) {}

TEST_P(ARGMIN_FLOAT_F32, _) {}

TEST_P(ARGMAX_FLOAT_F16, _) {}

TEST_P(ARGMIN_FLOAT_F16, _) {}

TEST_P(ARGMAX_INT8, _) {}

INSTANTIATE_TEST_SUITE_P(ArgMaxMinTest,
                         ARGMAX_FLOAT_F32,
                         ::testing::ValuesIn(GenerateArgMaxFloatCases()),
                         GenerateArgMaxMinTestCasesName);

INSTANTIATE_TEST_SUITE_P(ArgMaxMinTest,
                         ARGMIN_FLOAT_F32,
                         ::testing::ValuesIn(GenerateArgMaxFloatCases()),
                         GenerateArgMaxMinTestCasesName);

INSTANTIATE_TEST_SUITE_P(ArgMaxMinTest,
                         ARGMAX_FLOAT_F16,
                         ::testing::ValuesIn(GenerateArgMaxFloatCases()),
                         GenerateArgMaxMinTestCasesName);

INSTANTIATE_TEST_SUITE_P(ArgMaxMinTest,
                         ARGMIN_FLOAT_F16,
                         ::testing::ValuesIn(GenerateArgMaxFloatCases()),
                         GenerateArgMaxMinTestCasesName);

INSTANTIATE_TEST_SUITE_P(ArgMaxMinTest,
                         ARGMAX_INT8,
                         ::testing::ValuesIn(GenerateArgMaxIntegerCases()),
                         GenerateArgMaxMinTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
