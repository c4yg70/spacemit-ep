// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {

namespace spacemit {
namespace test {

namespace {

template <typename ActType>::spacemit::core::SpineDType GetGatherDataType() {
    if constexpr (std::is_same_v<ActType, float>) {
        return ::spacemit::core::SpineDType::kFloat32;
    } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
        return ::spacemit::core::SpineDType::kFloat16;
    } else if constexpr (std::is_same_v<ActType, int32_t>) {
        return ::spacemit::core::SpineDType::kInt32;
    } else if constexpr (std::is_same_v<ActType, int8_t>) {
        return ::spacemit::core::SpineDType::kInt8;
    } else if constexpr (std::is_same_v<ActType, uint8_t> || std::is_same_v<ActType, bool>) {
        return ::spacemit::core::SpineDType::kUInt8;
    } else {
        return ::spacemit::core::SpineDType::kUndefined;
    }
}

template <typename ActType>
static void GatherRef(const std::vector<ActType> &        data,
                      const ::spacemit::core::SpineDims & data_shape,
                      const std::vector<int64_t> &        indices,
                      const ::spacemit::core::SpineDims & indices_shape,
                      int64_t                             axis,
                      std::vector<ActType> &              output,
                      ::spacemit::core::SpineDims &       output_shape) {
    const int64_t rank        = static_cast<int64_t>(data_shape.size());
    const int64_t format_axis = axis < 0 ? axis + rank : axis;

    if (indices_shape.empty()) {
        if (rank == 1) {
            output_shape = { 1 };
        } else {
            output_shape.clear();
            for (int64_t i = 0; i < format_axis; ++i) {
                output_shape.push_back(data_shape[i]);
            }
            for (int64_t i = format_axis + 1; i < rank; ++i) {
                output_shape.push_back(data_shape[i]);
            }
        }
    } else {
        output_shape.clear();
        for (int64_t i = 0; i < format_axis; ++i) {
            output_shape.push_back(data_shape[i]);
        }
        output_shape.insert(output_shape.end(), indices_shape.begin(), indices_shape.end());
        for (int64_t i = format_axis + 1; i < rank; ++i) {
            output_shape.push_back(data_shape[i]);
        }
    }

    const int64_t size_to_axis   = ::spacemit::core::ShapeSize(data_shape.begin(), data_shape.begin() + format_axis);
    const int64_t size_axis      = data_shape[format_axis];
    const int64_t size_from_axis = ::spacemit::core::ShapeSize(data_shape.begin() + format_axis + 1, data_shape.end());
    const int64_t indices_numel  = indices_shape.empty() ? 1 : ::spacemit::core::ShapeSize(indices_shape);

    output.resize(static_cast<size_t>(size_to_axis * indices_numel * size_from_axis));
    for (int64_t outer = 0; outer < size_to_axis; ++outer) {
        for (int64_t j = 0; j < indices_numel; ++j) {
            int64_t gather_index = indices[j];
            if (gather_index < 0) {
                gather_index += size_axis;
            }
            EXPECT_GE(gather_index, 0);
            EXPECT_LT(gather_index, size_axis);

            const int64_t src_base = (outer * size_axis + gather_index) * size_from_axis;
            const int64_t dst_base = (outer * indices_numel + j) * size_from_axis;
            for (int64_t inner = 0; inner < size_from_axis; ++inner) {
                output[dst_base + inner] = data[src_base + inner];
            }
        }
    }
}

template <typename ActType> class SpineGatherOpTester : public SpineOptester {
  public:
    explicit SpineGatherOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(const ::spacemit::core::SpineDims & data_shape,
                 const ::spacemit::core::SpineDims & indices_shape,
                 const std::vector<int64_t> &        indices,
                 int64_t                             axis) {
        data_shape_    = data_shape;
        indices_shape_ = indices_shape;
        indices_       = indices;
        axis_          = axis;
    }

    void GenerateSequentialInput() {
        const int64_t data_numel    = ShapeSize(data_shape_);
        const int64_t indices_numel = ShapeSize(indices_shape_);

        data_.data_    = TestAllocator::MakeUniquePtr<ActType>(allocator_, data_numel);
        indices_data_  = TestAllocator::MakeUniquePtr<int64_t>(allocator_, indices_numel);
        data_.shape_   = data_shape_;
        indices_shape_ = indices_shape_;

        for (int64_t i = 0; i < data_numel; ++i) {
            if constexpr (std::is_same_v<ActType, bool>) {
                data_.data_.get()[i] = (i % 2) == 0;
            } else {
                data_.data_.get()[i] = static_cast<ActType>((i % 17) - 8);
            }
        }

        for (int64_t i = 0; i < indices_numel; ++i) {
            indices_data_.get()[i] = indices_[i];
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * data_tensor    = MakeTensor("data", true, false);
            auto * indices_tensor = MakeTensor("indices", true, false);
            auto * gather_node    = MakeNode("Gather", "gather_node", { data_tensor, indices_tensor }, 1);
            gather_node->AddAttribute("axis", static_cast<int>(axis_));
            auto & output_tensor = gather_node->Output(0);

            output_tensors_.push_back(&output_tensor);
            AddOutputs(&output_tensor);
            CreateExecutor();
        }

        std::vector<ActType>        expected_output;
        ::spacemit::core::SpineDims expected_shape;
        GatherRef(data_vector(), data_shape_, indices_, indices_shape_, axis_, expected_output, expected_shape);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace("data", ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(GetGatherDataType<ActType>(), data_shape_),
                                       data_.data_.get()));
        input_data.emplace(
            "indices", ::spacemit::framework::OnnxTensorData(
                           ::spacemit::framework::OnnxTensorInfo(::spacemit::core::SpineDType::kInt64, indices_shape_),
                           indices_data_.get()));

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        EXPECT_EQ(output_tensor.tensor_info.shape, expected_shape);

        const int64_t output_numel = ShapeSize(expected_shape);
        auto *        output_ptr   = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        CheckOutput<ActType>(output_ptr, expected_output.data(), output_numel, output_numel);
    }

  private:
    std::vector<ActType> data_vector() const {
        const int64_t         data_numel = ShapeSize(data_shape_);
        std::vector<ActType>  data(data_numel);
        const ActType * const data_ptr = data_.data_.get();
        for (int64_t i = 0; i < data_numel; ++i) {
            data[i] = data_ptr[i];
        }
        return data;
    }

    FloatTensor<ActType>                              data_;
    IAllocatorUniquePtr<int64_t>                      indices_data_;
    ::spacemit::core::SpineDims                       data_shape_;
    ::spacemit::core::SpineDims                       indices_shape_;
    std::vector<int64_t>                              indices_;
    int64_t                                           axis_{ 0 };
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

struct GatherCase {
    std::string                 name;
    int64_t                     threads;
    ::spacemit::core::SpineDims data_shape;
    ::spacemit::core::SpineDims indices_shape;
    std::vector<int64_t>        indices;
    int64_t                     axis;
};

}  // namespace

static void PrintTo(const GatherCase & gather_case, std::ostream * os) {
    *os << "GatherCase{";
    *os << "name=" << gather_case.name;
    *os << ", threads=" << gather_case.threads;
    *os << ", data_shape=" << ::testing::PrintToString(gather_case.data_shape);
    *os << ", indices_shape=" << ::testing::PrintToString(gather_case.indices_shape);
    *os << ", indices=" << ::testing::PrintToString(gather_case.indices);
    *os << ", axis=" << gather_case.axis;
    *os << "}";
}

template <typename ActType> class GatherTestSuite : public ::testing::TestWithParam<GatherCase> {};

using GatherF32Test = GatherTestSuite<float>;
using GatherF16Test = GatherTestSuite<_spe_fp16_>;
using GatherS32Test = GatherTestSuite<int32_t>;
using GatherS8Test  = GatherTestSuite<int8_t>;
using GatherU8Test  = GatherTestSuite<uint8_t>;

template <typename ActType> void RunGatherCase(const GatherCase & c) {
    SpineGatherOpTester<ActType> tester(static_cast<int>(c.threads));
    tester.SetCase(c.data_shape, c.indices_shape, c.indices, c.axis);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST_P(GatherF32Test, Run) {
    RunGatherCase<float>(GetParam());
}

TEST_P(GatherF16Test, Run) {
    RunGatherCase<_spe_fp16_>(GetParam());
}

TEST_P(GatherS32Test, Run) {
    RunGatherCase<int32_t>(GetParam());
}

TEST_P(GatherS8Test, Run) {
    RunGatherCase<int8_t>(GetParam());
}

TEST_P(GatherU8Test, Run) {
    RunGatherCase<uint8_t>(GetParam());
}

static std::vector<GatherCase> GetGatherCases() {
    return {
        { "ScalarIndices_Rank1_OutputScalar_T1", 1, { 5 },            {},       { 3 },           0  },
        { "Axis0_PositiveIndices_T1",            1, { 3, 2, 2 },      { 2 },    { 2, 0 },        0  },
        { "Axis1_NegativeIndices_T1",            1, { 2, 4, 3 },      { 3 },    { -1, 1, 0 },    1  },
        { "Axis1_NegativeIndices_T4",            4, { 2, 4, 16, 16 }, { 3 },    { -1, 1, 0 },    1  },
        { "AxisNeg1_PosNegMix_T2",               2, { 2, 3, 4 },      { 2, 2 }, { 3, -1, 0, 2 }, -1 },
        { "ScalarIndices_Axis1_T1",              1, { 2, 3, 4 },      {},       { 1 },           1  },
        { "ScalarIndices_NegAxis_T4",            4, { 2, 3, 4 },      {},       { -2 },          -1 },
        { "Axis2_MultiThread_T4",                4, { 4, 3, 5 },      { 4 },    { 4, 0, -1, 2 }, 2  },
        { "AxisNeg2_HigherRank_T2",              2, { 2, 3, 4, 2 },   { 2, 1 }, { -3, 0 },       -2 },
        { "Axis1_NonScalarIndices2D_T1",         1, { 2, 3, 2 },      { 2, 2 }, { 2, 0, -1, 1 }, 1  },
    };
}

static std::string GatherCaseName(const ::testing::TestParamInfo<GatherCase> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Gather, GatherF32Test, ::testing::ValuesIn(GetGatherCases()), GatherCaseName);
INSTANTIATE_TEST_SUITE_P(Gather, GatherF16Test, ::testing::ValuesIn(GetGatherCases()), GatherCaseName);
INSTANTIATE_TEST_SUITE_P(Gather, GatherS32Test, ::testing::ValuesIn(GetGatherCases()), GatherCaseName);
INSTANTIATE_TEST_SUITE_P(Gather, GatherS8Test, ::testing::ValuesIn(GetGatherCases()), GatherCaseName);
INSTANTIATE_TEST_SUITE_P(Gather, GatherU8Test, ::testing::ValuesIn(GetGatherCases()), GatherCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
