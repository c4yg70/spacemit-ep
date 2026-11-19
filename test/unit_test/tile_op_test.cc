// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"
#include <ostream>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineTileOpTester : public SpineOptester {
  public:
    explicit SpineTileOpTester(int threads = 1) : SpineOptester(threads) { op_type_ = "Tile"; }

    void SetInputShape(const SpineDims & shape) { input_shape_ = shape; }

    void SetRepeats(const std::vector<int64_t> & repeats) { repeats_ = repeats; }

    void GenerateSequentialInput() {
        const int64_t numel = ShapeSize(input_shape_);
        if (input_data_size_ < static_cast<size_t>(numel)) {
            input_data_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, numel);
            input_data_size_ = static_cast<size_t>(numel);
        }

        for (int64_t i = 0; i < numel; ++i) {
            if constexpr (std::is_same_v<ActType, bool>) {
                input_data_.get()[i] = (i % 2) == 0;
            } else {
                input_data_.get()[i] = static_cast<ActType>((i % 11) - 5);
            }
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor       = MakeTensor("X", true, false);
            auto * repeats_tensor = MakeTensor("repeats", true, false);
            AddlInitializers(repeats_tensor);

            input_tensors_.push_back(x_tensor);
            input_tensors_.push_back(repeats_tensor);

            auto * tile_node = MakeNode(op_type_, "TileNode", { x_tensor, repeats_tensor }, 1);
            auto & y_tensor  = tile_node->Output(0);
            output_tensors_.push_back(&y_tensor);
            AddOutputs(&y_tensor);

            CreateExecutor();
        }

        PrepareRepeatsTensor();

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
                                                                     { static_cast<int64_t>(repeats_.size()) }),
                               repeats_data_.get()));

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

    void PrepareRepeatsTensor() {
        if (repeats_data_size_ < repeats_.size()) {
            repeats_data_      = TestAllocator::MakeUniquePtr<int64_t>(allocator_, repeats_.size());
            repeats_data_size_ = repeats_.size();
        }

        for (size_t i = 0; i < repeats_.size(); ++i) {
            repeats_data_.get()[i] = repeats_[i];
        }
    }

    void ComputeExpected(SpineDims & output_shape) {
        output_shape.resize(input_shape_.size());
        for (size_t i = 0; i < input_shape_.size(); ++i) {
            output_shape[i] = input_shape_[i] * repeats_[i];
        }

        const int64_t output_numel = ShapeSize(output_shape);
        if (expected_output_size_ < static_cast<size_t>(output_numel)) {
            expected_output_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_numel);
            expected_output_size_ = static_cast<size_t>(output_numel);
        }

        auto input_strides  = MakeRowMajorStrides(input_shape_);
        auto output_strides = MakeRowMajorStrides(output_shape);

        for (int64_t out_index = 0; out_index < output_numel; ++out_index) {
            int64_t remain      = out_index;
            int64_t input_index = 0;
            for (size_t axis = 0; axis < output_shape.size(); ++axis) {
                auto coord       = remain / output_strides[axis];
                remain           = remain % output_strides[axis];
                auto input_coord = input_shape_[axis] == 0 ? 0 : coord % input_shape_[axis];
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
    std::vector<int64_t>                              repeats_;
    IAllocatorUniquePtr<ActType>                      input_data_;
    IAllocatorUniquePtr<int64_t>                      repeats_data_;
    IAllocatorUniquePtr<ActType>                      expected_output_;
    size_t                                            input_data_size_{ 0 };
    size_t                                            repeats_data_size_{ 0 };
    size_t                                            expected_output_size_{ 0 };
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

struct TileCase {
    std::string          name;
    int64_t              threads;
    SpineDims            input_shape;
    std::vector<int64_t> repeats;
};

static void PrintTo(const TileCase & tile_case, std::ostream * os) {
    *os << "TileCase{";
    *os << "name=" << tile_case.name;
    *os << ", threads=" << tile_case.threads;
    *os << ", input_shape=" << ::testing::PrintToString(tile_case.input_shape);
    *os << ", repeats=" << ::testing::PrintToString(tile_case.repeats);
    *os << "}";
}

template <typename ActType> class TileTestSuite : public ::testing::TestWithParam<TileCase> {};

using TileF32Test = TileTestSuite<float>;
using TileF16Test = TileTestSuite<_spe_fp16_>;
using TileS32Test = TileTestSuite<int32_t>;
using TileS64Test = TileTestSuite<int64_t>;
using TileS8Test  = TileTestSuite<int8_t>;
using TileU8Test  = TileTestSuite<uint8_t>;

template <typename ActType> void RunTileCase(const TileCase & c) {
    SpineTileOpTester<ActType> tester(static_cast<int>(c.threads));
    tester.SetInputShape(c.input_shape);
    tester.SetRepeats(c.repeats);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST_P(TileF32Test, Run) {
    RunTileCase<float>(GetParam());
}

TEST_P(TileF16Test, Run) {
    RunTileCase<_spe_fp16_>(GetParam());
}

TEST_P(TileS32Test, Run) {
    RunTileCase<int32_t>(GetParam());
}

TEST_P(TileS64Test, Run) {
    RunTileCase<int64_t>(GetParam());
}

TEST_P(TileS8Test, Run) {
    RunTileCase<int8_t>(GetParam());
}

TEST_P(TileU8Test, Run) {
    RunTileCase<uint8_t>(GetParam());
}

static std::vector<TileCase> GetTileCases() {
    return {
        { "Basic2D_T1",            1, { 2, 3 },          { 2, 1 }       },
        { "TileTwice3D_T2",        2, { 2, 1, 3 },       { 1, 4, 2 }    },
        { "TileOnce3D_T1",         1, { 2, 1, 3 },       { 1, 1, 2 }    },
        { "TileTwice3D_T1",        1, { 2, 1, 3 },       { 1, 4, 2 }    },
        { "BoundaryRepeatZero_T1", 1, { 2, 3 },          { 0, 2 }       },
        { "LinearCopy1D_T4",       4, { 5 },             { 3 }          },
        { "IdentityCopy4D_T4",     4, { 1, 16, 32, 32 }, { 1, 1, 1, 1 } },
    };
}

static std::string TileCaseName(const ::testing::TestParamInfo<TileCase> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Tile, TileF32Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);
INSTANTIATE_TEST_SUITE_P(Tile, TileF16Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);
INSTANTIATE_TEST_SUITE_P(Tile, TileS32Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);
INSTANTIATE_TEST_SUITE_P(Tile, TileS64Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);
INSTANTIATE_TEST_SUITE_P(Tile, TileS8Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);
INSTANTIATE_TEST_SUITE_P(Tile, TileU8Test, ::testing::ValuesIn(GetTileCases()), TileCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
