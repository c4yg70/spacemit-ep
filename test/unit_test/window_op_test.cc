// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"

#include <stdexcept>
#include <type_traits>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

template <typename ActType> DLDataType GetActDataType() {
    if constexpr (std::is_same_v<ActType, float>) {
        return ::spacemit::core::dtype::kFloat32;
    } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    } else {
        throw std::invalid_argument("Unsupported Window op data type");
    }
}

SpineDims MaterializeShape(const SpineDims & input_shape, const SpineDims & requested_shape) {
    auto output_shape = requested_shape;

    int64_t input_numel  = SpineOptester::ShapeSize(input_shape);
    int64_t known_prod   = 1;
    int64_t unknown_cnt  = 0;
    int64_t inferred_dim = -1;
    for (size_t i = 0; i < output_shape.size(); ++i) {
        auto dim = output_shape[i];
        if (dim == -1) {
            ++unknown_cnt;
        } else {
            known_prod *= dim;
        }
    }

    if (unknown_cnt > 1) {
        throw std::invalid_argument("shape tensor contains more than one inferred dimension");
    }
    if (unknown_cnt == 1) {
        if (known_prod == 0 || input_numel % known_prod != 0) {
            throw std::invalid_argument("shape tensor cannot be resolved against input numel");
        }
        inferred_dim = input_numel / known_prod;
    } else if (known_prod != input_numel) {
        throw std::invalid_argument("shape tensor numel mismatch");
    }

    if (inferred_dim >= 0) {
        for (auto & dim : output_shape) {
            if (dim == -1) {
                dim = inferred_dim;
                break;
            }
        }
    }

    return output_shape;
}

SpineDims ComputeTransposedShape(const SpineDims & shape_before) {
    if (shape_before.size() != 6) {
        throw std::invalid_argument("ComputeTransposedShape expects a rank-6 shape");
    }
    return { shape_before[0], shape_before[1], shape_before[3], shape_before[2], shape_before[4], shape_before[5] };
}

int64_t FlattenIndex(const SpineDims & shape, const std::vector<int64_t> & index) {
    if (shape.size() != index.size()) {
        throw std::invalid_argument("FlattenIndex shape and index rank mismatch");
    }
    int64_t offset = 0;
    int64_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        const auto dim_index = index[static_cast<size_t>(i)];
        const auto dim_size  = shape[static_cast<size_t>(i)];
        if (dim_index < 0 || dim_index >= dim_size) {
            throw std::out_of_range("FlattenIndex index out of range");
        }
        offset += dim_index * stride;
        stride *= dim_size;
    }
    return offset;
}

template <typename ActType>
void ReferenceWindowPartition(const ActType *                        input,
                              const SpineDims &                      input_shape,
                              const SpineDims &                      shape_before_transpose,
                              const SpineDims &                      shape_after_transpose,
                              const std::shared_ptr<TestAllocator> & allocator,
                              IAllocatorUniquePtr<ActType> &         expected_output,
                              SpineDims &                            output_shape) {
    const auto materialized_before = MaterializeShape(input_shape, shape_before_transpose);
    const auto transposed_shape    = ComputeTransposedShape(materialized_before);
    output_shape                   = MaterializeShape(transposed_shape, shape_after_transpose);
    const int64_t output_numel     = SpineOptester::ShapeSize(output_shape);
    expected_output                = TestAllocator::MakeUniquePtr<ActType>(allocator, output_numel);

    const int64_t batch             = materialized_before[0];
    const int64_t height_tiles      = materialized_before[1];
    const int64_t width_tiles       = materialized_before[3];
    const int64_t window_size       = materialized_before[2];
    const int64_t channels          = materialized_before[5];
    const int64_t windows_per_batch = height_tiles * width_tiles;
    const int64_t elems_per_window  = window_size * window_size * channels;

    for (int64_t b = 0; b < transposed_shape[0]; ++b) {
        for (int64_t ht = 0; ht < transposed_shape[1]; ++ht) {
            for (int64_t wt = 0; wt < transposed_shape[2]; ++wt) {
                for (int64_t wh = 0; wh < transposed_shape[3]; ++wh) {
                    for (int64_t ww = 0; ww < transposed_shape[4]; ++ww) {
                        for (int64_t c = 0; c < transposed_shape[5]; ++c) {
                            const std::vector<int64_t> input_idx = {
                                b,
                                ht * window_size + wh,
                                wt * window_size + ww,
                                c,
                            };
                            const int64_t window_index = b * windows_per_batch + ht * width_tiles + wt;
                            const int64_t row_offset   = wh * window_size * channels + ww * channels + c;
                            expected_output.get()[window_index * elems_per_window + row_offset] =
                                input[FlattenIndex(input_shape, input_idx)];
                        }
                    }
                }
            }
        }
    }
}

template <typename ActType>
void ReferenceWindowReverse(const ActType *                        input,
                            const SpineDims &                      input_shape,
                            const SpineDims &                      shape_before_transpose,
                            const SpineDims &                      shape_after_transpose,
                            const std::shared_ptr<TestAllocator> & allocator,
                            IAllocatorUniquePtr<ActType> &         expected_output,
                            SpineDims &                            output_shape) {
    const auto transposed_shape    = MaterializeShape(input_shape, shape_before_transpose);
    const auto materialized_before = ComputeTransposedShape(transposed_shape);
    output_shape                   = MaterializeShape(materialized_before, shape_after_transpose);
    const int64_t output_numel     = SpineOptester::ShapeSize(output_shape);
    expected_output                = TestAllocator::MakeUniquePtr<ActType>(allocator, output_numel);

    const int64_t batch        = transposed_shape[0];
    const int64_t height_tiles = transposed_shape[1];
    const int64_t width_tiles  = transposed_shape[2];
    const int64_t window_size  = transposed_shape[3];
    const int64_t channels     = transposed_shape[5];
    const int64_t hw_size      = output_shape[1];

    for (int64_t b = 0; b < transposed_shape[0]; ++b) {
        for (int64_t ht = 0; ht < transposed_shape[1]; ++ht) {
            for (int64_t wt = 0; wt < transposed_shape[2]; ++wt) {
                for (int64_t wh = 0; wh < transposed_shape[3]; ++wh) {
                    for (int64_t ww = 0; ww < transposed_shape[4]; ++ww) {
                        for (int64_t c = 0; c < transposed_shape[5]; ++c) {
                            const std::vector<int64_t> input_idx = { b, ht, wt, wh, ww, c };
                            const int64_t              dst_h     = ht * window_size + wh;
                            const int64_t              dst_w     = wt * window_size + ww;
                            const int64_t              row = b * hw_size + dst_h * (width_tiles * window_size) + dst_w;
                            expected_output.get()[row * channels + c] =
                                input[FlattenIndex(transposed_shape, input_idx)];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

enum class WindowTestOpKind {
    Partition,
    Reverse,
};

template <typename ActType, WindowTestOpKind op_kind> class SpineWindowOpTester : public SpineOptester {
  public:
    explicit SpineWindowOpTester(int threads = 1) : SpineOptester(threads) {
        if constexpr (op_kind == WindowTestOpKind::Partition) {
            op_type_ = "WindowPartition";
        } else {
            op_type_ = "WindowReverse";
        }
    }

    void SetCase(const SpineDims & input_shape,
                 const SpineDims & shape_before,
                 const SpineDims & shape_after,
                 int64_t           window_size) {
        input_shape_            = input_shape;
        shape_before_transpose_ = shape_before;
        shape_after_transpose_  = shape_after;
        window_size_            = window_size;
    }

    void GenerateSequentialInput() {
        const int64_t numel = ShapeSize(input_shape_);
        input_data_         = TestAllocator::MakeUniquePtr<ActType>(allocator_, numel);
        for (int64_t i = 0; i < numel; ++i) {
            input_data_.get()[i] = static_cast<ActType>(i);
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor            = MakeTensor("X", true, false);
            auto * shape_before_tensor = MakeTensor("shape_before", true, false);
            auto * shape_after_tensor  = MakeTensor("shape_after", true, false);
            AddlInitializers(shape_before_tensor);
            AddlInitializers(shape_after_tensor);

            input_tensors_.push_back(x_tensor);
            input_tensors_.push_back(shape_before_tensor);
            input_tensors_.push_back(shape_after_tensor);

            auto * node =
                MakeNode(op_type_, op_type_ + "Node", { x_tensor, shape_before_tensor, shape_after_tensor }, 1);
            node->OpDomain() = "spacemit_functions";
            node->AddAttribute("window_size", static_cast<int>(window_size_));
            auto & y_tensor = node->Output(0);
            output_tensors_.push_back(&y_tensor);
            AddOutputs(&y_tensor);

            CreateExecutor();
        }

        if (input_data_ == nullptr) {
            throw std::runtime_error("input_data_ is null. Call GenerateSequentialInput() before Run().");
        }

        PrepareShapeTensors();
        SpineDims output_shape;
        ComputeExpected(output_shape);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(
            input_tensors_[0]->Name(),
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(GetActDataType<ActType>(), input_shape_), input_data_.get()));
        input_data.emplace(input_tensors_[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                          ::spacemit::framework::OnnxTensorInfo(
                                                              ::spacemit::core::dtype::kInt64,
                                                              { static_cast<int64_t>(shape_before_transpose_.size()) }),
                                                          shape_before_data_.get()));
        input_data.emplace(input_tensors_[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                          ::spacemit::framework::OnnxTensorInfo(
                                                              ::spacemit::core::dtype::kInt64,
                                                              { static_cast<int64_t>(shape_after_transpose_.size()) }),
                                                          shape_after_data_.get()));

        Execute(input_data, output_data);

        auto & output_name   = output_tensors_[0]->Name();
        auto & output_tensor = output_data.at(output_name);
        EXPECT_EQ(output_tensor.tensor_info.shape, output_shape);

        auto output_numel = ShapeSize(output_shape);
        CheckOutput<ActType>(reinterpret_cast<ActType *>(output_tensor.GetBufferRaw()), expected_output_.get(),
                             output_numel, output_numel);
    }

  private:
    void PrepareShapeTensors() {
        shape_before_data_ = TestAllocator::MakeUniquePtr<int64_t>(allocator_, shape_before_transpose_.size());
        shape_after_data_  = TestAllocator::MakeUniquePtr<int64_t>(allocator_, shape_after_transpose_.size());
        for (size_t i = 0; i < shape_before_transpose_.size(); ++i) {
            shape_before_data_.get()[i] = shape_before_transpose_[i];
        }
        for (size_t i = 0; i < shape_after_transpose_.size(); ++i) {
            shape_after_data_.get()[i] = shape_after_transpose_[i];
        }
    }

    void ComputeExpected(SpineDims & output_shape) {
        if constexpr (op_kind == WindowTestOpKind::Partition) {
            ReferenceWindowPartition(input_data_.get(), input_shape_, shape_before_transpose_, shape_after_transpose_,
                                     allocator_, expected_output_, output_shape);
        } else {
            ReferenceWindowReverse(input_data_.get(), input_shape_, shape_before_transpose_, shape_after_transpose_,
                                   allocator_, expected_output_, output_shape);
        }
    }

    std::string                                       op_type_;
    int64_t                                           window_size_{ 0 };
    SpineDims                                         input_shape_;
    SpineDims                                         shape_before_transpose_;
    SpineDims                                         shape_after_transpose_;
    IAllocatorUniquePtr<ActType>                      input_data_;
    IAllocatorUniquePtr<int64_t>                      shape_before_data_;
    IAllocatorUniquePtr<int64_t>                      shape_after_data_;
    IAllocatorUniquePtr<ActType>                      expected_output_;
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

template <typename ActType>
using SpineWindowPartitionTester = SpineWindowOpTester<ActType, WindowTestOpKind::Partition>;

template <typename ActType> using SpineWindowReverseTester = SpineWindowOpTester<ActType, WindowTestOpKind::Reverse>;

TEST(WindowPartitionOpTest, BasicF32) {
    SpineWindowPartitionTester<float> tester(2);
    tester.SetCase({ 1, 4, 4, 2 }, { 1, -1, 2, 2, 2, 2 }, { 16, 2 }, 2);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST(WindowPartitionOpTest, BasicF16) {
    SpineWindowPartitionTester<_spe_fp16_> tester(2);
    tester.SetCase({ 1, 4, 4, 2 }, { 1, -1, 2, 2, 2, 2 }, { 16, 2 }, 2);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST(WindowReverseOpTest, BasicF32) {
    SpineWindowReverseTester<float> tester(2);
    tester.SetCase({ 4, 8 }, { 1, 2, 2, 2, 2, 2 }, { 1, 16, 2 }, 2);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST(WindowReverseOpTest, BasicF16) {
    SpineWindowReverseTester<_spe_fp16_> tester(2);
    tester.SetCase({ 4, 8 }, { 1, 2, 2, 2, 2, 2 }, { 1, 16, 2 }, 2);
    tester.GenerateSequentialInput();
    tester.Run();
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
