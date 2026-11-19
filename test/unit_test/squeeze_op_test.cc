// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "algorithm"
#include "spe_kernel_cxx.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineSqueezeOpTester : public SpineOptester {
  public:
    SpineSqueezeOpTester() : SpineOptester() { op_type_ = "Squeeze"; }

    void SetAxes(const std::vector<int> & axes) { axes_ = axes; }

    void GenerateRandomInput(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Input_, shape, range_min, range_max);
    }

    std::string VectorToString(const SpineDims & shape) {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                oss << ", ";
            }
            oss << shape[i];
        }
        oss << "]";
        return oss.str();
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * X_in_tensor = MakeTensor("X", true, false);
            input_tensors.push_back(X_in_tensor);

            auto * squeeze_node = MakeNode(op_type_, "SqueezeNode", { X_in_tensor }, 1);
            if (!axes_.empty()) {
                squeeze_node->AddAttribute("axes", axes_);
            }

            auto & Y_out_tensor = squeeze_node->Output(0);
            output_tensors.push_back(&Y_out_tensor);
            AddOutputs(&Y_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(input_tensors[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, Input_.shape_),
                               Input_.data_.get()));

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);

        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;

        auto output_numel      = ShapeSize(Y_shape);
        auto pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        ASSERT_TRUE(output_numel == pred_output_numel)
            << "output shape mismatch, expected: " << output_numel << ", actual: " << pred_output_numel;

        auto output_shape = output_tensor.tensor_info.shape;
        ASSERT_TRUE(Y_shape == output_shape) << "Output shape mismatch, expected: " << VectorToString(Y_shape)
                                             << ", actual: " << VectorToString(output_shape);

        auto * output_pred = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref  = reinterpret_cast<ActType *>(Y_Ref_.get());

        for (size_t i = 0; i < output_numel; ++i) {
            EXPECT_EQ(output_pred[i], output_ref[i]) << "value mismatch at index " << i;
        }
    }

  private:
    std::string                  op_type_;
    std::vector<int>             axes_;
    FloatTensor<ActType>         Input_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        Y_shape = Input_.shape_;

        if (axes_.empty()) {
            Y_shape.erase(std::remove(Y_shape.begin(), Y_shape.end(), 1), Y_shape.end());
        } else {
            for (int axis : axes_) {
                if (axis < Y_shape.size() && Y_shape[axis] == 1) {
                    Y_shape[axis] = 0;
                }
            }
            Y_shape.erase(std::remove(Y_shape.begin(), Y_shape.end(), 0), Y_shape.end());
        }

        const int64_t output_shape_numel = ShapeSize(Y_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        for (size_t i = 0; i < output_shape_numel; ++i) {
            Y_Ref_.get()[i] = Input_.data_.get()[i];
        }
    }
};

TEST(SqueezeTest, Squeeze_F32_T1) {
    SpineSqueezeOpTester<float> test;
    test.SetAxes({ 0, 1 });
    for (int i = 0; i < 10; i++) {
        test.GenerateRandomInput({ 1, 1, 32, 32 }, -5.0f, 5.0f);
        test.Run();
    }
}

TEST(SqueezeTest, Squeeze_F32_T2) {
    SpineSqueezeOpTester<float> test;
    test.SetAxes({});
    for (int i = 0; i < 10; i++) {
        test.GenerateRandomInput({ 1, 32, 1, 32 }, -5.0f, 5.0f);
        test.Run();
    }
}

TEST(SqueezeTest, Squeeze_F32_T3) {
    SpineSqueezeOpTester<float> test;
    test.SetAxes({ 0, 2 });
    for (int i = 0; i < 10; i++) {
        test.GenerateRandomInput({ 1, 32, 1, 32 }, -5.0f, 5.0f);
        test.Run();
    }
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
