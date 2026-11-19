// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

static std::vector<int64_t> StridesI64(const SpineDims & shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

template <typename ActType>
static void GatherNDRef(const std::vector<ActType> & data,
                        const SpineDims &            data_shape,
                        const std::vector<int64_t> & indices,
                        const SpineDims &            indices_shape,
                        int64_t                      batch_dims,
                        std::vector<ActType> &       output,
                        SpineDims &                  output_shape) {
    const int64_t data_rank    = static_cast<int64_t>(data_shape.size());
    const int64_t indices_rank = static_cast<int64_t>(indices_shape.size());
    const int64_t indices_ndim = indices_shape.back();

    const int64_t output_rank = batch_dims + (indices_rank - batch_dims - 1) + (data_rank - batch_dims - indices_ndim);
    output_shape.assign(output_rank, 0);

    int64_t out_axis = 0;
    for (int64_t i = 0; i < batch_dims; ++i, ++out_axis) {
        output_shape[out_axis] = data_shape[i];
    }
    for (int64_t i = batch_dims; i < indices_rank - 1; ++i, ++out_axis) {
        output_shape[out_axis] = indices_shape[i];
    }
    for (int64_t i = batch_dims + indices_ndim; i < data_rank; ++i, ++out_axis) {
        output_shape[out_axis] = data_shape[i];
    }

    const auto data_strides = StridesI64(data_shape);
    const auto out_numel    = ::spacemit::core::ShapeSize(output_shape);
    const auto slice_size =
        ::spacemit::core::ShapeSize(data_shape.begin() + batch_dims + indices_ndim, data_shape.end());
    const auto batch_stride = ::spacemit::core::ShapeSize(data_shape.begin() + batch_dims, data_shape.end());
    const auto batch_numel  = ::spacemit::core::ShapeSize(data_shape.begin(), data_shape.begin() + batch_dims);
    const auto slices_per_batch =
        ::spacemit::core::ShapeSize(indices_shape.begin() + batch_dims, indices_shape.end() - 1);

    output.resize(static_cast<size_t>(out_numel));
    for (int64_t b = 0; b < batch_numel; ++b) {
        const int64_t batch_offset = b * batch_stride;
        for (int64_t index_in_batch = 0; index_in_batch < slices_per_batch; ++index_in_batch) {
            const int64_t slice_idx      = b * slices_per_batch + index_in_batch;
            const int64_t out_offset     = slice_idx * slice_size;
            const int64_t indices_offset = slice_idx * indices_ndim;

            int64_t index_offset = 0;
            for (int64_t d = 0; d < indices_ndim; ++d) {
                EXPECT_GE(indices_offset + d, 0);
                EXPECT_LT(indices_offset + d, static_cast<int64_t>(indices.size()));
                int64_t axis_idx = indices[indices_offset + d];
                if (axis_idx < 0) {
                    axis_idx += data_shape[batch_dims + d];
                }
                EXPECT_GE(axis_idx, 0);
                EXPECT_LT(axis_idx, data_shape[batch_dims + d]);
                index_offset += axis_idx * data_strides[batch_dims + d];
            }
            EXPECT_GE(index_offset, 0);
            EXPECT_LE(batch_offset + index_offset + slice_size, static_cast<int64_t>(data.size()));
            EXPECT_GE(out_offset, 0);
            EXPECT_LE(out_offset + slice_size, static_cast<int64_t>(output.size()));
            for (int64_t s = 0; s < slice_size; ++s) {
                output[out_offset + s] = data[batch_offset + index_offset + s];
            }
        }
    }
}

template <typename ActType> class SpineGatherNDOpTester : public SpineOptester {
  public:
    SpineGatherNDOpTester(const std::vector<ActType> & data,
                          const SpineDims &            data_shape,
                          const std::vector<int64_t> & indices,
                          const SpineDims &            indices_shape,
                          const std::vector<ActType> & output_ref,
                          const SpineDims &            output_ref_shape,
                          int64_t                      batch_dims = 0,
                          int64_t                      threads    = 1) :
        SpineOptester(threads),
        batch_dims_(batch_dims) {
        ConstructInput(data, data_shape, indices, indices_shape);
        ConstructOutputRef(output_ref, output_ref_shape);
    }

    void ConstructInput(const std::vector<ActType> & data,
                        const SpineDims &            data_shape,
                        const std::vector<int64_t> & indices,
                        const SpineDims &            indices_shape) {
        Data_.data_     = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, ShapeSize(data_shape)));
        Indices_.data_  = std::move(TestAllocator::MakeUniquePtr<int64_t>(allocator_, ShapeSize(indices_shape)));
        Data_.shape_    = data_shape;
        Indices_.shape_ = indices_shape;
        auto * dptr     = Data_.data_.get();
        auto * iptr     = Indices_.data_.get();
        for (size_t i = 0; i < data.size(); ++i) {
            dptr[i] = data[i];
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            iptr[i] = indices[i];
        }
    }

    void ConstructOutputRef(const std::vector<ActType> & output_ref, const SpineDims & output_ref_shape) {
        auto out_ref_numel = ShapeSize(output_ref_shape);
        Output_.data_      = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, out_ref_numel));
        Output_.shape_     = output_ref_shape;
        auto * optr        = Output_.data_.get();
        for (size_t i = 0; i < out_ref_numel; ++i) {
            optr[i] = output_ref[i];
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * data_tensor = MakeTensor("data", true, false);
            auto * idx_tensor  = MakeTensor("indices", true, false);
            auto * node        = MakeNode("GatherND", "gather_nd_node", { data_tensor, idx_tensor }, 1);
            node->AddAttribute("batch_dims", static_cast<int>(batch_dims_));
            auto & out_tensor = node->Output(0);
            output_tensors_   = { &out_tensor };

            AddOutputs(&out_tensor);
            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace("data",
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(GetDataType(), Data_.shape_), Data_.data_.get()));
        input_data.emplace("indices",
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, Indices_.shape_),
                               Indices_.data_.get()));

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        auto * output_pred   = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref    = Output_.data_.get();

        auto output_numel = ShapeSize(Output_.shape_);
        auto pred_numel   = ShapeSize(output_tensor.tensor_info.shape);
        CheckOutput<ActType>(output_pred, output_ref, pred_numel, output_numel);
    }

  private:
    DLDataType GetDataType() const {
        if constexpr (std::is_same_v<ActType, float>) {
            return ::spacemit::core::dtype::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return ::spacemit::core::dtype::kFloat16;
        } else if constexpr (std::is_same_v<ActType, int32_t>) {
            return ::spacemit::core::dtype::kInt32;
        } else if constexpr (std::is_same_v<ActType, int64_t>) {
            return ::spacemit::core::dtype::kInt64;
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            return ::spacemit::core::dtype::kInt8;
        } else if constexpr (std::is_same_v<ActType, uint8_t>) {
            return ::spacemit::core::dtype::kUInt8;
        } else {
            return ::spacemit::core::dtype::kUndefined;
        }
    }

    int64_t              batch_dims_{ 0 };
    FloatTensor<ActType> Data_;
    FloatTensor<int64_t> Indices_;
    FloatTensor<ActType> Output_;

    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

}  // namespace

struct GatherNDCase {
    std::string          name;
    int64_t              batch_dims;
    SpineDims            data_shape;
    SpineDims            indices_shape;
    std::vector<int64_t> indices;
};

static void PrintTo(const GatherNDCase & gather_case, std::ostream * os) {
    *os << "GatherNDCase{";
    *os << "name=" << gather_case.name;
    *os << ", batch_dims=" << gather_case.batch_dims;
    *os << ", data_shape=" << ::testing::PrintToString(gather_case.data_shape);
    *os << ", indices_shape=" << ::testing::PrintToString(gather_case.indices_shape);
    *os << ", indices=" << ::testing::PrintToString(gather_case.indices);
    *os << "}";
}

template <typename ActType> class GatherNDTestSuite : public ::testing::TestWithParam<GatherNDCase> {};

using GatherNDF32Test = GatherNDTestSuite<float>;
using GatherNDF16Test = GatherNDTestSuite<_spe_fp16_>;
using GatherNDS32Test = GatherNDTestSuite<int32_t>;
using GatherNDS64Test = GatherNDTestSuite<int64_t>;
using GatherNDS8Test  = GatherNDTestSuite<int8_t>;
using GatherNDU8Test  = GatherNDTestSuite<uint8_t>;

static std::vector<GatherNDCase> GetGatherNDCases() {
    return {
        { "BasicBatch0",      0, { 2, 3 },       { 2, 1, 2 },    { 0, 2, 1, 0 }       },
        { "BatchDims1",       1, { 2, 2, 2 },    { 2, 1, 1, 1 }, { 0, 1 }             },
        { "NonNegativeIndex", 0, { 2, 3 },       { 2, 1, 2 },    { 0, 2, 1, 1 }       },
        { "NegativeIndex",    0, { 2, 3 },       { 2, 1, 2 },    { 0, -1, 1, -2 }     },
        { "Rank3Slice",       0, { 2, 2, 3 },    { 1, 2, 2 },    { 1, 0, 0, 1 }       },
        { "BatchRank4",       1, { 2, 2, 3, 3 }, { 2, 1, 3 },    { 1, 0, 2, 0, 1, 1 } },
    };
}

static std::string GatherNDCaseName(const ::testing::TestParamInfo<GatherNDCase> & info) {
    return info.param.name;
}

template <typename ActType> static void RunGatherNDCase(const GatherNDCase & c) {
    std::vector<ActType> data(::spacemit::core::ShapeSize(c.data_shape));
    for (size_t i = 0; i < data.size(); ++i) {
        int64_t value = static_cast<int64_t>(i) - 3;
        if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            data[i] = static_cast<_spe_fp16_>(value % 99);
        } else {
            data[i] = static_cast<ActType>(value % 99);
        }
    }
    std::vector<ActType> ref;
    SpineDims            ref_shape;
    GatherNDRef(data, c.data_shape, c.indices, c.indices_shape, c.batch_dims, ref, ref_shape);
    SpineGatherNDOpTester<ActType>(data, c.data_shape, c.indices, c.indices_shape, ref, ref_shape, c.batch_dims).Run();
}

TEST_P(GatherNDF32Test, Run) {
    RunGatherNDCase<float>(GetParam());
}

TEST_P(GatherNDF16Test, Run) {
    RunGatherNDCase<_spe_fp16_>(GetParam());
}

TEST_P(GatherNDS32Test, Run) {
    RunGatherNDCase<int32_t>(GetParam());
}

TEST_P(GatherNDS64Test, Run) {
    RunGatherNDCase<int64_t>(GetParam());
}

TEST_P(GatherNDS8Test, Run) {
    RunGatherNDCase<int8_t>(GetParam());
}

TEST_P(GatherNDU8Test, Run) {
    RunGatherNDCase<uint8_t>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDF32Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);
INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDF16Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);
INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDS32Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);
INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDS64Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);
INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDS8Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);
INSTANTIATE_TEST_SUITE_P(GatherND, GatherNDU8Test, ::testing::ValuesIn(GetGatherNDCases()), GatherNDCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
