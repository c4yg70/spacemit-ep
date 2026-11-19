// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/spine_binary.h"
#include "spe_kernel_cxx.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineBinaryOpTester : public SpineOptester {
  public:
    SpineBinaryOpTester(const std::string & op_type, bool is_quantize = false, int64_t threads = 1) :
        SpineOptester(threads) {
        op_type_      = op_type;
        is_quantized_ = is_quantize;
    }

    void SetOutputScaleAndZeroPoint(float output_scale, ActType output_zero_point) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    void GenerateRandomInputLHSF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(LHS_F_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    void GenerateRandomInputRHSF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(RHS_F_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    void GenerateRandomInputLHS(const SpineDims & shape, float scale, ActType zero_point) {
        GenerateRandom(LHS_, shape, 1, scale, zero_point, std::numeric_limits<ActType>::min(),
                       std::numeric_limits<ActType>::max());
    }

    void GenerateRandomInputRHS(const SpineDims & shape, float scale, ActType zero_point) {
        GenerateRandom(RHS_, shape, 1, scale, zero_point, std::numeric_limits<ActType>::min(),
                       std::numeric_limits<ActType>::max());
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * q_in_tensor     = MakeTensor("q_in", true, false);
            auto * q_rhs_in_tensor = MakeTensor("q_rhs_in", true, false);

            std::vector<::spacemit::framework::SpineTensor *> binary_input = { q_in_tensor, q_rhs_in_tensor };

            if (is_quantized_) {
                auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
                AddlInitializers(q_in_scale_tensor);
                auto * q_in_zp_tensor = MakeTensor("q_in_zp", true, false);
                AddlInitializers(q_in_zp_tensor);
                auto * q_in_node =
                    MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
                auto & dq_in_tensor = q_in_node->Output(0);

                input_tensors.push_back(q_in_tensor);
                input_tensors.push_back(q_in_scale_tensor);
                input_tensors.push_back(q_in_zp_tensor);

                auto * q_rhs_in_scale_tensor = MakeTensor("q_rhs_in_scale", true, false);
                AddlInitializers(q_rhs_in_scale_tensor);
                auto * q_rhs_in_zp_tensor = MakeTensor("q_rhs_in_zp", true, false);
                AddlInitializers(q_rhs_in_zp_tensor);
                auto * q_rhs_in_node    = MakeNode("DequantizeLinear", "q_rhs_in_node",
                                                   { q_rhs_in_tensor, q_rhs_in_scale_tensor, q_rhs_in_zp_tensor }, 1);
                auto & dq_rhs_in_tensor = q_rhs_in_node->Output(0);

                input_tensors.push_back(q_rhs_in_tensor);
                input_tensors.push_back(q_rhs_in_scale_tensor);
                input_tensors.push_back(q_rhs_in_zp_tensor);

                binary_input[0] = &dq_in_tensor;
                binary_input[1] = &dq_rhs_in_tensor;
            } else {
                input_tensors.push_back(q_in_tensor);
                input_tensors.push_back(q_rhs_in_tensor);
            }

            auto * binary_node   = MakeNode(op_type_, "binary_node", binary_input, 1);
            auto & dq_out_tensor = binary_node->Output(0);

            if (is_quantized_) {
                auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
                AddlInitializers(q_out_scale_tensor);
                auto * q_out_zp_tensor = MakeTensor("q_out_zp", true, false);
                AddlInitializers(q_out_zp_tensor);
                input_tensors.push_back(q_out_scale_tensor);
                input_tensors.push_back(q_out_zp_tensor);
                auto * q_out_node   = MakeNode("QuantizeLinear", "q_out_node",
                                               { &dq_out_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
                auto & q_out_tensor = q_out_node->Output(0);

                output_tensors.push_back(&q_out_tensor);

                AddOutputs(&q_out_tensor);
            } else {
                output_tensors.push_back(&dq_out_tensor);
                AddOutputs(&dq_out_tensor);
            }

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        if (is_quantized_) {
            // input lhs
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kInt8, LHS_.shape_),
                                                                 LHS_.data_.get()));
                input_data.emplace(input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                             LHS_.quantize_parameter_shape_),
                                       LHS_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kUInt8, LHS_.shape_),
                                                                 LHS_.data_.get()));
                input_data.emplace(input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8,
                                                                             LHS_.quantize_parameter_shape_),
                                       LHS_.zero_point_.get()));
            }
            input_data.emplace(input_tensors[1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         LHS_.quantize_parameter_shape_),
                                   LHS_.scale_.get()));

            // input rhs
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kInt8, RHS_.shape_),
                                                                 RHS_.data_.get()));
                input_data.emplace(input_tensors[5]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                             RHS_.quantize_parameter_shape_),
                                       RHS_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kUInt8, RHS_.shape_),
                                                                 RHS_.data_.get()));
                input_data.emplace(input_tensors[5]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8,
                                                                             RHS_.quantize_parameter_shape_),
                                       RHS_.zero_point_.get()));
            }
            input_data.emplace(input_tensors[4]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         RHS_.quantize_parameter_shape_),
                                   RHS_.scale_.get()));

            // output
            input_data.emplace(
                input_tensors[6]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &output_scale_));
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[7]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       &output_zero_point_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[7]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       &output_zero_point_));
            }
        } else {
            if constexpr (std::is_same_v<ActType, float>) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kFloat32, LHS_F_.shape_),
                                                                 LHS_F_.data_.get()));
                input_data.emplace(input_tensors[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kFloat32, RHS_F_.shape_),
                                                                 RHS_F_.data_.get()));
            } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kFloat16, LHS_F_.shape_),
                                                                 LHS_F_.data_.get()));
                input_data.emplace(input_tensors[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kFloat16, RHS_F_.shape_),
                                                                 RHS_F_.data_.get()));
            }
        }

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);

        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor     = output_data.find(output_name)->second;
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());
        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);

        if (is_quantized_) {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 1.0f, 0.0f);
        } else {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
        }
    }

  private:
    std::string                  op_type_;
    QuantizedTensor<ActType>     LHS_;
    QuantizedTensor<ActType>     RHS_;
    FloatTensor<ActType>         LHS_F_;
    FloatTensor<ActType>         RHS_F_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };

    bool is_quantized_{ false };

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        auto &               lhs_shape   = is_quantized_ ? LHS_.shape_ : LHS_F_.shape_;
        auto &               rhs_shape   = is_quantized_ ? RHS_.shape_ : RHS_F_.shape_;
        auto                 lhs_rank    = lhs_shape.size();
        auto                 rhs_rank    = rhs_shape.size();
        int64_t              output_rank = std::max(lhs_rank, rhs_rank);
        SpineDims            lhs_expand_shape(output_rank);
        SpineDims            rhs_expand_shape(output_rank);
        std::vector<int64_t> lhs_expand_stride(output_rank, 0);
        std::vector<int64_t> rhs_expand_stride(output_rank, 0);
        SpineDims            lhs_expand_shape_stride(output_rank, 0);
        SpineDims            rhs_expand_shape_stride(output_rank, 0);
        Y_shape.resize(output_rank);

        int64_t broadcast_dim = output_rank;
        for (size_t i = 0; i < output_rank; ++i) {
            int64_t lhs_dim = 1;
            if (i < lhs_rank) {
                lhs_dim = lhs_shape[lhs_rank - 1 - i];
            }
            int64_t rhs_dim = 1;
            if (i < rhs_rank) {
                rhs_dim = rhs_shape[rhs_rank - 1 - i];
            }

            if (lhs_dim > 1 && rhs_dim > 1 && lhs_dim != rhs_dim) {
                SPINE_THROW_EX("can not broadcast {0} with {1} at dim {2}", lhs_dim, rhs_dim, i);
            }

            int64_t out_dim                       = std::max(lhs_dim, rhs_dim);
            lhs_expand_shape[output_rank - 1 - i] = lhs_dim;
            rhs_expand_shape[output_rank - 1 - i] = rhs_dim;
            Y_shape[output_rank - 1 - i]          = out_dim;

            if (i == 0) {
                lhs_expand_stride[output_rank - 1 - i] = 1;
                rhs_expand_stride[output_rank - 1 - i] = 1;
            } else {
                lhs_expand_stride[output_rank - 1 - i] =
                    lhs_expand_shape[output_rank - i] * lhs_expand_stride[output_rank - i];
                rhs_expand_stride[output_rank - 1 - i] =
                    rhs_expand_shape[output_rank - i] * rhs_expand_stride[output_rank - i];
            }
        }

        for (size_t i = 0; i < output_rank; ++i) {
            if (lhs_expand_shape[i] != Y_shape[i]) {
                lhs_expand_shape_stride[i] = 0;
            } else {
                lhs_expand_shape_stride[i] = lhs_expand_stride[i];
            }

            if (rhs_expand_shape[i] != Y_shape[i]) {
                rhs_expand_shape_stride[i] = 0;
            } else {
                rhs_expand_shape_stride[i] = rhs_expand_stride[i];
            }
        }

        const int64_t lhs_shape_numel    = ShapeSize(lhs_expand_shape);
        const int64_t rhs_shape_numel    = ShapeSize(rhs_expand_shape);
        const int64_t output_shape_numel = ShapeSize(Y_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        std::function<float(float, float)> binary_func;
        if (op_type_ == "Add") {
            binary_func = [&](float lhs, float rhs) {
                return lhs + rhs;
            };
        } else if (op_type_ == "Sub") {
            binary_func = [&](float lhs, float rhs) {
                return lhs - rhs;
            };
        } else if (op_type_ == "Mul") {
            binary_func = [&](float lhs, float rhs) {
                return lhs * rhs;
            };
        } else if (op_type_ == "Div") {
            binary_func = [&](float lhs, float rhs) {
                return lhs / rhs;
            };
        } else {
            throw std::invalid_argument("Unsupported op type " + op_type_);
        }

        const ActType * lhs_data = is_quantized_ ? LHS_.data_.get() : LHS_F_.data_.get();
        const ActType * rhs_data = is_quantized_ ? RHS_.data_.get() : RHS_F_.data_.get();

        const float   lhs_scale      = is_quantized_ ? (LHS_.scale_.get())[0] : 1.0f;
        const float   rhs_scale      = is_quantized_ ? (RHS_.scale_.get())[0] : 1.0f;
        const int32_t lhs_zero_point = is_quantized_ ? (LHS_.zero_point_.get())[0] : 0;
        const int32_t rhs_zero_point = is_quantized_ ? (RHS_.zero_point_.get())[0] : 0;

        ActType *                 Ydata = Y_Ref_.get();
        RequantizeValues<ActType> requantize_values(output_zero_point_);
        float                     requantize_scale = 1.0f / output_scale_;

        auto compute_input_index = [&](int64_t output_index, const SpineDims & input_shape, int64_t input_shape_numel,
                                       const SpineDims & expand_shape_stride) {
            int64_t input_index = 0;
            int64_t temp_index  = output_index;
            for (int64_t i = output_rank - 1; i >= 0; i--) {
                int64_t dim_size = Y_shape[i];
                int64_t pos      = temp_index % dim_size;
                temp_index       = temp_index / dim_size;

                input_index += pos * expand_shape_stride[i];
            }

            return input_index % input_shape_numel;
        };

        for (size_t i = 0; i < output_shape_numel; i++) {
            auto lhs_index = compute_input_index(i, lhs_expand_shape, lhs_shape_numel, lhs_expand_shape_stride);
            auto rhs_index = compute_input_index(i, rhs_expand_shape, rhs_shape_numel, rhs_expand_shape_stride);

            float lhs_dequant =
                is_quantized_ ?
                    static_cast<float>(static_cast<int32_t>(lhs_data[lhs_index]) - lhs_zero_point) * lhs_scale :
                    lhs_data[lhs_index];
            float rhs_dequant =
                is_quantized_ ?
                    static_cast<float>(static_cast<int32_t>(rhs_data[rhs_index]) - rhs_zero_point) * rhs_scale :
                    rhs_data[rhs_index];

            float output_f32 = 0.0f;
            output_f32       = binary_func(lhs_dequant, rhs_dequant);

            if (is_quantized_) {
                Ydata[i] = RequantizeOutput<ActType>(output_f32, requantize_scale, requantize_values);
            } else {
                Ydata[i] = static_cast<ActType>(output_f32);
            }
        }
    }
};

// -------- F16（非量化）测试：对应原来的 QLinearBinaryTest 里 Add/Sub/Mul/Div_F16_F1 --------
struct BinaryF16Case {
    std::string name;
    std::string op_type;
    int64_t     threads;
    SpineDims   shape;
    int         iters;
};

static std::vector<BinaryF16Case> GenerateBinaryF16Cases() {
    std::vector<BinaryF16Case> cases;
    const SpineDims            shape = { 1, 32, 32, 32 };

    // 原代码都是 threads=1, iters=10
    cases.push_back({ "Add_F16_F1", "Add", 1, shape, 10 });
    cases.push_back({ "Sub_F16_F1", "Sub", 1, shape, 10 });
    cases.push_back({ "Mul_F16_F1", "Mul", 1, shape, 10 });
    cases.push_back({ "Div_F16_F1", "Div", 1, shape, 10 });

    return cases;
}

static std::string GenerateBinaryF16CaseName(const ::testing::TestParamInfo<BinaryF16Case> & info) {
    return info.param.name;
}

class QLinearBinaryF16TestSuite : public ::testing::TestWithParam<BinaryF16Case> {
  protected:
    void SetUp() override {
        const auto &                    c = GetParam();
        SpineBinaryOpTester<_spe_fp16_> test(c.op_type, false, c.threads);

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInputLHSF(c.shape);
            test.GenerateRandomInputRHSF(c.shape);
            test.Run();
        }
    }
};

TEST_P(QLinearBinaryF16TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(QLinearBinaryTest,
                         QLinearBinaryF16TestSuite,
                         ::testing::ValuesIn(GenerateBinaryF16Cases()),
                         GenerateBinaryF16CaseName);

// -------- S8（量化）测试：对应原来的 QLinearBinaryTest 里 Add/Mul 的 int8 用例 --------
struct QLinearBinaryS8Case {
    std::string name;
    std::string op_type;
    int64_t     threads;

    // 输出量化参数（原代码里有些 case 调了两次，这里支持“预设一次+最终一次”以保持行为）
    bool    has_pre_out{ false };
    float   pre_out_scale{ 1.0f };
    int32_t pre_out_zp{ 0 };

    float   out_scale{ 1.0f };
    int32_t out_zp{ 0 };

    // LHS/RHS
    SpineDims lhs_shape;
    float     lhs_scale{ 1.0f };
    int32_t   lhs_zp{ 0 };

    SpineDims rhs_shape;
    float     rhs_scale{ 1.0f };
    int32_t   rhs_zp{ 0 };

    int iters{ 10 };
};

static std::vector<QLinearBinaryS8Case> GenerateQLinearBinaryS8Cases() {
    std::vector<QLinearBinaryS8Case> cases;

    // Add_S8_T1
    cases.push_back(QLinearBinaryS8Case{
        "Add_S8_T1",
        "Add",
        1,
        false,
        1.0f,
        0,
        0.06436f,
        -128,
        { 1, 32, 32, 32 },
        0.0578f,
        -52,
        { 1, 32, 32, 32 },
        0.03195f,
        -128,
        10
    });

    // Add_S8_T4（原代码先 SetOutputScaleAndZeroPoint(0.125f,4) 再设置 (0.06436,-128)，最终以后者为准）
    cases.push_back(QLinearBinaryS8Case{
        "Add_S8_T4",
        "Add",
        4,
        true,
        0.125f,
        4,
        0.06436f,
        -128,
        { 1, 32, 32, 32 },
        0.0578f,
        -52,
        { 1, 32, 32, 32 },
        0.03195f,
        -128,
        10
    });

    // Add_S8_T8（shape 更大）
    cases.push_back(QLinearBinaryS8Case{
        "Add_S8_T8",
        "Add",
        8,
        true,
        0.125f,
        4,
        0.06436f,
        -128,
        { 1, 64, 64, 128 },
        0.0578f,
        -52,
        { 1, 64, 64, 128 },
        0.03195f,
        -128,
        10
    });

    // Add_S8_B2_T4
    cases.push_back(QLinearBinaryS8Case{
        "Add_S8_B2_T4",
        "Add",
        4,
        true,
        0.125f,
        4,
        0.06436f,
        -128,
        { 2, 32, 32, 32 },
        0.0578f,
        -52,
        { 2, 32, 32, 32 },
        0.03195f,
        -128,
        10
    });

    // Add_S8_B2_T8
    cases.push_back(QLinearBinaryS8Case{
        "Add_S8_B2_T8",
        "Add",
        8,
        true,
        0.125f,
        4,
        0.06436f,
        -128,
        { 2, 64, 64, 128 },
        0.0578f,
        -52,
        { 2, 64, 64, 128 },
        0.03195f,
        -128,
        10
    });

    // Mul_S8_T1
    cases.push_back(QLinearBinaryS8Case{
        "Mul_S8_T1",
        "Mul",
        1,
        false,
        1.0f,
        0,
        0.125f,
        4,
        { 1, 32, 32, 32 },
        0.0625f,
        4,
        { 1, 32, 32, 32 },
        0.125f,
        -20,
        10
    });

    // Mul_S8_T4
    cases.push_back(QLinearBinaryS8Case{
        "Mul_S8_T4",
        "Mul",
        4,
        false,
        1.0f,
        0,
        0.125f,
        4,
        { 1, 32, 32, 32 },
        0.0625f,
        4,
        { 1, 32, 32, 32 },
        0.125f,
        -20,
        10
    });

    // Mul_S8_B2_T1
    cases.push_back(QLinearBinaryS8Case{
        "Mul_S8_B2_T1",
        "Mul",
        1,
        false,
        1.0f,
        0,
        0.125f,
        4,
        { 2, 32, 32, 32 },
        0.0625f,
        4,
        { 2, 32, 32, 32 },
        0.125f,
        -20,
        10
    });

    // Mul_S8_B2_T4
    cases.push_back(QLinearBinaryS8Case{
        "Mul_S8_B2_T4",
        "Mul",
        4,
        false,
        1.0f,
        0,
        0.125f,
        4,
        { 2, 32, 32, 32 },
        0.0625f,
        4,
        { 2, 32, 32, 32 },
        0.125f,
        -20,
        10
    });

    return cases;
}

static std::string GenerateQLinearBinaryS8CaseName(const ::testing::TestParamInfo<QLinearBinaryS8Case> & info) {
    return info.param.name;
}

class QLinearBinaryS8TestSuite : public ::testing::TestWithParam<QLinearBinaryS8Case> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        SpineBinaryOpTester<int8_t> test(c.op_type, true, c.threads);

        if (c.has_pre_out) {
            test.SetOutputScaleAndZeroPoint(c.pre_out_scale, static_cast<int8_t>(c.pre_out_zp));
        }
        test.SetOutputScaleAndZeroPoint(c.out_scale, static_cast<int8_t>(c.out_zp));

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInputLHS(c.lhs_shape, c.lhs_scale, static_cast<int8_t>(c.lhs_zp));
            test.GenerateRandomInputRHS(c.rhs_shape, c.rhs_scale, static_cast<int8_t>(c.rhs_zp));
            test.Run();
        }
    }
};

TEST_P(QLinearBinaryS8TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(QLinearBinaryTest,
                         QLinearBinaryS8TestSuite,
                         ::testing::ValuesIn(GenerateQLinearBinaryS8Cases()),
                         GenerateQLinearBinaryS8CaseName);

// -------- F32（非量化）测试：对应原来的 BINARY_TEST_SUITE(Add/Sub/Mul/Div_F32, ...) --------
struct BinaryF32Case {
    std::string name;
    std::string op_type;
    int64_t     threads;
    SpineDims   lhs_shape;
    SpineDims   rhs_shape;
    int         iters;
};

static std::vector<BinaryF32Case> GenerateBinaryF32Cases() {
    std::vector<BinaryF32Case> cases;

    auto add = [&](const std::string & name, const std::string & op, int64_t threads, std::vector<int64_t> lhs,
                   std::vector<int64_t> rhs, int iters) {
        cases.push_back(BinaryF32Case{ name, op, threads, std::move(lhs), std::move(rhs), iters });
    };

    const std::vector<std::string> ops = { "Add", "Sub", "Mul", "Div" };
    for (const auto & op : ops) {
        const std::string prefix = op + "_F32";

        // 原宏里的两组基础用例
        add(prefix + "_T4", op, 4, { 1, 32, 32, 32 }, { 1, 32, 32, 32 }, 10);
        add(prefix + "_MultiBatch_T4", op, 4, { 2, 32, 32, 32 }, { 2, 32, 32, 32 }, 10);

        // 广播用例（严格按原宏的 shape / threads / iters）
        add(prefix + "_Broadcast_0_T1", op, 1, { 1, 2, 5, 11 }, { 1, 2, 5, 1 }, 1);
        add(prefix + "_Broadcast_0_T4", op, 4, { 1, 5, 71 }, { 1, 5, 1 }, 10);
        add(prefix + "_Broadcast_1_T1", op, 1, { 5, 1, 71 }, { 1, 5, 1 }, 1);
        add(prefix + "_Broadcast_2_T1", op, 1, { 1, 5, 54 }, { 1, 1, 54 }, 1);
        add(prefix + "_Broadcast_3_T1", op, 1, { 1, 5, 31 }, { 7, 1, 31 }, 1);
        add(prefix + "_Broadcast_3_T4", op, 4, { 1, 5, 31 }, { 7, 1, 31 }, 10);
        add(prefix + "_Broadcast_4_T1", op, 1, { 1, 1, 5, 31 }, { 1, 7, 5, 31 }, 1);
        add(prefix + "_Broadcast_5_T1", op, 1, { 1, 5, 1, 5 }, { 7, 1, 1, 1 }, 1);
        add(prefix + "_Broadcast_6_T4", op, 4, { 1, 512, 1 }, { 1, 1, 512 }, 1);
    }

    return cases;
}

static std::string GenerateBinaryF32CaseName(const ::testing::TestParamInfo<BinaryF32Case> & info) {
    return info.param.name;
}

class BinaryF32TestSuite : public ::testing::TestWithParam<BinaryF32Case> {
  protected:
    void SetUp() override {
        const auto &               c = GetParam();
        SpineBinaryOpTester<float> test(c.op_type, false, c.threads);

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInputLHSF(c.lhs_shape);
            test.GenerateRandomInputRHSF(c.rhs_shape);
            test.Run();
        }
    }
};

TEST_P(BinaryF32TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(BinaryTest,
                         BinaryF32TestSuite,
                         ::testing::ValuesIn(GenerateBinaryF32Cases()),
                         GenerateBinaryF32CaseName);
}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
