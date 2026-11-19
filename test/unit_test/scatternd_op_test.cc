// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

static std::vector<int64_t> InferStrides(const SpineDims & shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    int64_t              running = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = running;
        running *= shape[i];
    }
    return strides;
}

template <typename ActType> class SpineScatterNDOpTester : public SpineOptester {
  public:
    explicit SpineScatterNDOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetDataShape(const SpineDims & shape) { data_shape_ = shape; }

    void SetIndices(const std::vector<int64_t> & indices, const SpineDims & shape) {
        indices_       = indices;
        indices_shape_ = shape;
    }

    void SetUpdatesShape(const SpineDims & shape) { updates_shape_ = shape; }

    void SetReduction(const std::string & reduction) { reduction_ = reduction; }

    void GenerateSequentialInputData() {
        const int64_t numel = ShapeSize(data_shape_);
        if (input_data_size_ < numel) {
            input_data_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, numel);
            input_data_size_ = numel;
        }
        for (int64_t i = 0; i < numel; ++i) {
            input_data_.get()[i] = static_cast<ActType>(i % 11 - 5);
        }
    }

    void GenerateSequentialUpdatesData() {
        const int64_t numel = ShapeSize(updates_shape_);
        if (updates_data_size_ < numel) {
            updates_data_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, numel);
            updates_data_size_ = numel;
        }
        for (int64_t i = 0; i < numel; ++i) {
            updates_data_.get()[i] = static_cast<ActType>(i % 99 - 50);
        }
    }

    void Run() {
        BuildGraph();
        GenerateSequentialInputData();
        GenerateSequentialUpdatesData();

        auto expected = ComputeExpectedOutput();
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(data_tensor_->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(GetValueType(), data_shape_), input_data_.get()));
        input_data.emplace(indices_tensor_->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, indices_shape_),
                               indices_.data()));
        input_data.emplace(
            updates_tensor_->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(GetValueType(), updates_shape_),
                                                  updates_data_.get()));

        Execute(input_data, output_data);

        auto & output_name = output_tensor_->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        EXPECT_EQ(output_tensor.tensor_info.shape, data_shape_);

        auto   output_numel = ShapeSize(data_shape_);
        auto * output_ptr   = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        CheckOutput<ActType>(output_ptr, expected.data(), output_numel, output_numel);
    }

  private:
    DLDataType GetValueType() const {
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

    void BuildGraph() {
        if (IsExecutorCreated()) {
            return;
        }

        data_tensor_    = MakeTensor("data", true, false);
        indices_tensor_ = MakeTensor("indices", true, false);
        updates_tensor_ = MakeTensor("updates", true, false);

        auto * node = MakeNode("ScatterND", "scatternd_node", { data_tensor_, indices_tensor_, updates_tensor_ }, 1);
        if (!reduction_.empty()) {
            node->AddAttribute("reduction", reduction_);
        }

        output_tensor_ = &node->Output(0);
        AddOutputs(output_tensor_);
        CreateExecutor();
    }

    std::vector<ActType> ComputeExpectedOutput() {
        std::vector<ActType> output(input_data_.get(), input_data_.get() + ShapeSize(data_shape_));
        auto                 data_strides = InferStrides(data_shape_);
        const int64_t        k            = indices_shape_.back();
        int64_t              num_updates  = 1;
        for (size_t i = 0; i + 1 < indices_shape_.size(); ++i) {
            num_updates *= indices_shape_[i];
        }

        int64_t slice_size = 1;
        for (int64_t i = k; i < static_cast<int64_t>(data_shape_.size()); ++i) {
            slice_size *= data_shape_[i];
        }

        for (int64_t i = 0; i < num_updates; ++i) {
            int64_t base_offset = 0;
            for (int64_t d = 0; d < k; ++d) {
                int64_t idx = indices_[i * k + d];
                if (idx < 0) {
                    idx += data_shape_[d];
                }
                EXPECT_GE(idx, 0);
                EXPECT_LT(idx, data_shape_[d]);
                base_offset += idx * data_strides[d];
            }

            const int64_t out_offset = base_offset;
            const int64_t upd_offset = i * slice_size;
            EXPECT_GE(out_offset, 0);
            EXPECT_LE(out_offset + slice_size, static_cast<int64_t>(output.size()));
            EXPECT_GE(upd_offset, 0);
            EXPECT_LE(upd_offset + slice_size, ShapeSize(updates_shape_));
            for (int64_t j = 0; j < slice_size; ++j) {
                output[out_offset + j] = updates_data_.get()[upd_offset + j];
            }
        }

        return output;
    }

    std::string                          reduction_;
    SpineDims                            data_shape_;
    std::vector<int64_t>                 indices_;
    SpineDims                            indices_shape_;
    SpineDims                            updates_shape_;
    IAllocatorUniquePtr<ActType>         input_data_;
    IAllocatorUniquePtr<ActType>         updates_data_;
    size_t                               input_data_size_{ 0 };
    size_t                               updates_data_size_{ 0 };
    ::spacemit::framework::SpineTensor * data_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * indices_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * updates_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * output_tensor_{ nullptr };
};

struct ScatterNDCase {
    std::string          name;
    int64_t              threads;
    std::vector<int64_t> indices;
    SpineDims            indices_shape;
    SpineDims            updates_shape;
    SpineDims            data_shape;
};

static std::vector<ScatterNDCase> GenerateScatterNDCases() {
    return {
        { "BasicScatterWriteback", 1, { 1, 3 },       { 2, 1 }, { 2, 2 },    { 4, 2 }       },
        { "KEqualsDataRank",       1, { 0, 1, 1, 2 }, { 2, 2 }, { 2 },       { 2, 3 }       },
        { "KLessThanDataRank",     2, { 1 },          { 1, 1 }, { 1, 2, 3 }, { 2, 2, 3 }    },
        { "Rank3Scatter",          2, { 1, 0 },       { 1, 2 }, { 1, 3 },    { 2, 2, 3 }    },
        { "Rank4Scatter",          4, { 1, 0, 2 },    { 1, 3 }, { 1, 2 },    { 2, 2, 3, 2 } },
        { "WideUpdateSlice",       4, { 1 },          { 1, 1 }, { 1, 4, 2 }, { 2, 4, 2 }    },
    };
}

static std::string GenerateScatterNDCaseName(const ::testing::TestParamInfo<ScatterNDCase> & info) {
    return info.param.name;
}

}  // namespace

template <typename ActType> class ScatterNDTestSuite : public ::testing::TestWithParam<ScatterNDCase> {
  protected:
    void SetUp() override { Run(); }

    void Run() {
        const auto &                    param = GetParam();
        SpineScatterNDOpTester<ActType> tester(param.threads);
        tester.SetDataShape(param.data_shape);
        tester.SetIndices(param.indices, param.indices_shape);
        tester.SetUpdatesShape(param.updates_shape);
        tester.Run();
    }
};

using ScatterNDF32Test = ScatterNDTestSuite<float>;
using ScatterNDF16Test = ScatterNDTestSuite<_spe_fp16_>;
using ScatterNDS32Test = ScatterNDTestSuite<int32_t>;
using ScatterNDS64Test = ScatterNDTestSuite<int64_t>;
using ScatterNDS8Test  = ScatterNDTestSuite<int8_t>;
using ScatterNDU8Test  = ScatterNDTestSuite<uint8_t>;

TEST_P(ScatterNDF32Test, _) {}

TEST_P(ScatterNDF16Test, _) {}

TEST_P(ScatterNDS32Test, _) {}

TEST_P(ScatterNDS64Test, _) {}

TEST_P(ScatterNDS8Test, _) {}

TEST_P(ScatterNDU8Test, _) {}

INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDF32Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);
INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDF16Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);
INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDS32Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);
INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDS64Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);
INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDS8Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);
INSTANTIATE_TEST_SUITE_P(ScatterNDOp,
                         ScatterNDU8Test,
                         ::testing::ValuesIn(GenerateScatterNDCases()),
                         GenerateScatterNDCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
