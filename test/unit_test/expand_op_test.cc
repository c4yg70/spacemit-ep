// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"
#include <ostream>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineExpandOpTester : public SpineOptester {
  public:
    explicit SpineExpandOpTester(int threads = 1) : SpineOptester(threads) { op_type_ = "Expand"; }

    void SetInputShape(const SpineDims & shape) { input_shape_ = shape; }

    void SetTargetShape(const SpineDims & shape) { target_shape_ = shape; }

    void GenerateSequentialInput() {
        const int64_t numel = ShapeSize(input_shape_);
        if (input_data_size_ < static_cast<size_t>(numel)) {
            input_data_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, numel);
            input_data_size_ = static_cast<size_t>(numel);
        }

        for (int64_t i = 0; i < numel; ++i) {
            input_data_.get()[i] = static_cast<ActType>((i % 11) - 5);
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor     = MakeTensor("X", true, false);
            auto * shape_tensor = MakeTensor("shape", true, false);
            AddlInitializers(shape_tensor);

            input_tensors_.push_back(x_tensor);
            input_tensors_.push_back(shape_tensor);

            auto * expand_node = MakeNode(op_type_, "ExpandNode", { x_tensor, shape_tensor }, 1);
            auto & y_tensor    = expand_node->Output(0);
            output_tensors_.push_back(&y_tensor);
            AddOutputs(&y_tensor);

            CreateExecutor();
        }

        PrepareShapeTensor();

        SpineDims output_shape;
        ComputeExpected(output_shape);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(input_tensors_[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(GetDataType(), input_shape_), input_data_.get()));
        input_data.emplace(input_tensors_[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64,
                                                                     { static_cast<int64_t>(target_shape_.size()) }),
                               shape_data_.get()));

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        EXPECT_EQ(output_tensor.tensor_info.shape, output_shape);

        auto   output_numel = ShapeSize(output_shape);
        auto * output_ptr   = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * ref_ptr      = expected_output_.get();

        CheckOutput<ActType>(output_ptr, ref_ptr, output_numel, output_numel);
    }

  private:
    DLDataType GetDataType() const {
        if constexpr (std::is_same_v<ActType, float>) {
            return ::spacemit::core::dtype::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return ::spacemit::core::dtype::kFloat16;
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            return ::spacemit::core::dtype::kInt8;
        } else {
            return ::spacemit::core::dtype::kUndefined;
        }
    }

    void PrepareShapeTensor() {
        if (shape_data_size_ < target_shape_.size()) {
            shape_data_      = TestAllocator::MakeUniquePtr<int64_t>(allocator_, target_shape_.size());
            shape_data_size_ = target_shape_.size();
        }
        for (size_t i = 0; i < target_shape_.size(); ++i) {
            shape_data_.get()[i] = target_shape_[i];
        }
    }

    void ComputeExpected(SpineDims & output_shape) {
        ASSERT_GE(target_shape_.size(), input_shape_.size());
        output_shape        = target_shape_;
        const auto out_rank = output_shape.size();
        const auto pad      = out_rank - input_shape_.size();

        std::vector<int64_t> padded_input(out_rank, 1);
        for (size_t i = 0; i < input_shape_.size(); ++i) {
            padded_input[pad + i] = input_shape_[i];
        }
        for (size_t i = 0; i < out_rank; ++i) {
            if (output_shape[i] == -1) {
                output_shape[i] = padded_input[i];
            }
            ASSERT_TRUE(padded_input[i] == output_shape[i] || padded_input[i] == 1);
        }

        const int64_t output_numel = ShapeSize(output_shape);
        if (expected_output_size_ < static_cast<size_t>(output_numel)) {
            expected_output_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_numel);
            expected_output_size_ = static_cast<size_t>(output_numel);
        }

        auto input_strides  = MakeRowMajorStrides(padded_input);
        auto output_strides = MakeRowMajorStrides(output_shape);

        for (int64_t out_index = 0; out_index < output_numel; ++out_index) {
            int64_t remain      = out_index;
            int64_t input_index = 0;
            for (size_t axis = 0; axis < output_shape.size(); ++axis) {
                auto coord       = remain / output_strides[axis];
                remain           = remain % output_strides[axis];
                auto input_coord = padded_input[axis] == 0 ? 0 : coord % padded_input[axis];
                input_index += input_coord * input_strides[axis];
            }
            expected_output_.get()[out_index] = input_data_.get()[input_index];
        }
    }

    static std::vector<int64_t> MakeRowMajorStrides(const SpineDims & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        int64_t              running = 1;
        for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = running;
            running *= shape[i];
        }
        return strides;
    }

    std::string                                       op_type_;
    SpineDims                                         input_shape_;
    SpineDims                                         target_shape_;
    IAllocatorUniquePtr<ActType>                      input_data_;
    IAllocatorUniquePtr<int64_t>                      shape_data_;
    IAllocatorUniquePtr<ActType>                      expected_output_;
    size_t                                            input_data_size_{ 0 };
    size_t                                            shape_data_size_{ 0 };
    size_t                                            expected_output_size_{ 0 };
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

struct ExpandCase {
    std::string name;
    int64_t     threads;
    SpineDims   input_shape;
    SpineDims   target_shape;
};

static void PrintTo(const ExpandCase & expand_case, std::ostream * os) {
    *os << "ExpandCase{";
    *os << "name=" << expand_case.name;
    *os << ", threads=" << expand_case.threads;
    *os << ", input_shape=" << ::testing::PrintToString(expand_case.input_shape);
    *os << ", target_shape=" << ::testing::PrintToString(expand_case.target_shape);
    *os << "}";
}

template <typename ActType> class ExpandTestSuite : public ::testing::TestWithParam<ExpandCase> {};

using ExpandF32Test = ExpandTestSuite<float>;
using ExpandF16Test = ExpandTestSuite<_spe_fp16_>;
using ExpandS8Test  = ExpandTestSuite<int8_t>;

template <typename ActType> void RunExpandCase(const ExpandCase & c) {
    SpineExpandOpTester<ActType> tester(static_cast<int>(c.threads));
    tester.SetInputShape(c.input_shape);
    tester.SetTargetShape(c.target_shape);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST_P(ExpandF32Test, Run) {
    RunExpandCase<float>(GetParam());
}

TEST_P(ExpandF16Test, Run) {
    RunExpandCase<_spe_fp16_>(GetParam());
}

TEST_P(ExpandS8Test, Run) {
    RunExpandCase<int8_t>(GetParam());
}

static std::vector<ExpandCase> GetExpandCases() {
    return {
        { "CamPlusUnsqueezeBroadcast_T1", 1, { 1, 128, 1, 1 }, { 1, 128, 1, 100 } },
        { "CamPlusUnsqueezeBroadcast_T4", 4, { 1, 128, 1, 1 }, { 1, 128, 1, 100 } },
        { "IdentityCopy_T1",              1, { 2, 3 },         { 2, 3 }           },
        { "MidDimBroadcast_T1",           1, { 2, 1, 3 },      { 2, 4, 3 }        },
        { "LeadingRankPad_T1",            1, { 5, 1 },         { 2, 5, 3 }        },
    };
}

static std::string ExpandCaseName(const ::testing::TestParamInfo<ExpandCase> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Expand, ExpandF32Test, ::testing::ValuesIn(GetExpandCases()), ExpandCaseName);
INSTANTIATE_TEST_SUITE_P(Expand, ExpandF16Test, ::testing::ValuesIn(GetExpandCases()), ExpandCaseName);
INSTANTIATE_TEST_SUITE_P(Expand, ExpandS8Test, ::testing::ValuesIn(GetExpandCases()), ExpandCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
