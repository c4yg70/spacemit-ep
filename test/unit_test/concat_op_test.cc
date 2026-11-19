// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineConcatOpTester : public SpineOptester {
  public:
    SpineConcatOpTester(const std::vector<std::vector<ActType>> & inputs,
                        const std::vector<std::vector<int64_t>> & input_shapes,
                        const std::vector<ActType> &              output_ref,
                        const SpineDims &                         output_ref_shape,
                        int                                       axis,
                        int64_t                                   threads = 1) :
        SpineOptester(threads) {
        ConstructInput(inputs, input_shapes);
        ConstructOutputRef(output_ref, output_ref_shape);
        axis_ = axis;
    }

    SpineConcatOpTester(const std::vector<std::vector<ActType>> & inputs,
                        const std::vector<std::vector<int64_t>> & input_shapes,
                        const std::vector<float> &                input_scales,
                        const std::vector<ActType> &              input_zero_points,
                        const std::vector<ActType> &              output_ref,
                        const SpineDims &                         output_ref_shape,
                        const float                               output_ref_scale,
                        const ActType                             output_ref_zero_point,
                        int                                       axis,
                        int64_t                                   threads = 1) :
        SpineOptester(threads) {
        ConstructQuantizedInput(inputs, input_shapes, input_scales, input_zero_points);
        ConstructOutputRef(output_ref, output_ref_shape);
        axis_                  = axis;
        output_ref_scale_      = output_ref_scale;
        output_ref_zero_point_ = output_ref_zero_point;
        is_quantized_          = true;
    }

    // 构造输入tensor
    void ConstructInput(const std::vector<std::vector<ActType>> & inputs,
                        const std::vector<std::vector<int64_t>> & input_shapes) {
        auto input_size = inputs.size();
        Inputs_.resize(input_size);

        for (size_t i = 0; i < input_size; i++) {
            auto input       = inputs[i];
            auto input_shape = input_shapes[i];
            auto shape_size  = ShapeSize(input_shape);
            if (Inputs_[i].data_ == nullptr) {
                Inputs_[i].data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
            }
            Inputs_[i].shape_ = input_shape;

            auto * tensor_data = Inputs_[i].data_.get();
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<ActType>(input[n]);
            }
        }
    }

    // 构造输出tensor理论值
    void ConstructOutputRef(const std::vector<ActType> & output_ref, const SpineDims & output_ref_shape) {
        int64_t shape_size = ShapeSize(output_ref_shape);
        if (Output_Ref_.data_ == nullptr) {
            Output_Ref_.data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
        }
        Output_Ref_.shape_ = output_ref_shape;

        auto * tensor_data = Output_Ref_.data_.get();
        for (size_t n = 0; n < shape_size; n++) {
            tensor_data[n] = static_cast<ActType>(output_ref[n]);
        }
    }

    // 构造量化输入tensor
    void ConstructQuantizedInput(const std::vector<std::vector<ActType>> & inputs,
                                 const std::vector<std::vector<int64_t>> & input_shapes,
                                 std::vector<float>                        input_scales,
                                 const std::vector<ActType> &              input_zero_points) {
        auto input_size = inputs.size();
        QuantizedInputs_.resize(input_size);

        for (size_t i = 0; i < input_size; i++) {
            auto input                                    = inputs[i];
            auto input_shape                              = input_shapes[i];
            auto shape_size                               = ShapeSize(input_shape);
            QuantizedInputs_[i].shape_                    = input_shape;
            QuantizedInputs_[i].quantize_parameter_shape_ = { 1 };

            if (QuantizedInputs_[i].data_ == nullptr) {
                QuantizedInputs_[i].data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, shape_size));
            }
            if (QuantizedInputs_[i].scale_ == nullptr) {
                QuantizedInputs_[i].scale_ = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, 1));
            }
            if (QuantizedInputs_[i].zero_point_ == nullptr) {
                QuantizedInputs_[i].zero_point_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, 1));
            }

            auto * tensor_data      = QuantizedInputs_[i].data_.get();
            auto * scales_data      = QuantizedInputs_[i].scale_.get();
            auto * zero_points_data = QuantizedInputs_[i].zero_point_.get();

            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<ActType>(input[n]);
            }
            scales_data[0]      = input_scales[i];
            zero_points_data[0] = input_zero_points[i];
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            // 量化计算图
            if (is_quantized_) {
                auto                                              input_size = QuantizedInputs_.size();
                std::vector<::spacemit::framework::SpineTensor *> concat_inputs(input_size);

                // 给每个输入tensor做反量化
                for (size_t i = 0; i < input_size; i++) {
                    auto * DequantizeInput_      = MakeTensor("x_" + std::to_string(i), true, false);
                    auto * DequantizeInputScale_ = MakeTensor("x_" + std::to_string(i) + "_scale", true, false);
                    AddlInitializers(DequantizeInputScale_);
                    auto * DequantizeInputZeroPoint_ =
                        MakeTensor("x_" + std::to_string(i) + "_zero_point", true, false);
                    AddlInitializers(DequantizeInputZeroPoint_);

                    auto * dequantize_node =
                        MakeNode("DequantizeLinear", "dequantize_x_" + std::to_string(i),
                                 { DequantizeInput_, DequantizeInputScale_, DequantizeInputZeroPoint_ }, 1);

                    concat_inputs[i] = &dequantize_node->Output(0);

                    input_tensors.emplace_back(DequantizeInput_);
                    input_tensors.emplace_back(DequantizeInputScale_);
                    input_tensors.emplace_back(DequantizeInputZeroPoint_);
                }

                // 创建concat节点
                auto * concat_node = MakeNode("Concat", "concat_node", concat_inputs, 1);

                // 设置axis到concat节点
                concat_node->AddAttribute("axis", axis_);

                // 拿到concat输出
                auto & concat_output = concat_node->Output(0);

                // 再次量化
                auto * QuantizeInputScale_ = MakeTensor("y_scale", true, false);
                AddlInitializers(QuantizeInputScale_);
                auto * QuantizeInputZeroPoint_ = MakeTensor("y_zero_point", true, false);
                AddlInitializers(QuantizeInputZeroPoint_);

                auto * quantize_node = MakeNode("QuantizeLinear", "quantize_y",
                                                { &concat_output, QuantizeInputScale_, QuantizeInputZeroPoint_ }, 1);
                auto & output_tensor = quantize_node->Output(0);

                input_tensors.emplace_back(QuantizeInputScale_);
                input_tensors.emplace_back(QuantizeInputZeroPoint_);

                output_tensors.push_back(&output_tensor);
                AddOutputs(&output_tensor);
            }
            // 非量化计算图
            else {
                // 准备输入tensor
                auto input_size = Inputs_.size();
                for (size_t i = 0; i < input_size; i++) {
                    auto * Input_ = MakeTensor("x_" + std::to_string(i), true, false);
                    input_tensors.emplace_back(Input_);
                }
                // 创建计算节点
                auto * concat_node = MakeNode("Concat", "concat_node", input_tensors, 1);

                // 设置axis到节点
                concat_node->AddAttribute("axis", axis_);

                // 拿到输出tensor
                auto & output_tensor = concat_node->Output(0);
                output_tensors.push_back(&output_tensor);
                AddOutputs(&output_tensor);
            }
            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        if (is_quantized_) {
            // 输入tensor放入map
            if constexpr (std::is_same_v<ActType, float>) {
                auto input_size = QuantizedInputs_.size();
                for (size_t i = 0; i < input_size; i++) {
                    // tensor真实数据
                    input_data.emplace(input_tensors[i * 3]->Name(),
                                       ::spacemit::framework::OnnxTensorData(
                                           ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                                 QuantizedInputs_[i].shape_),
                                           QuantizedInputs_[i].data_.get()));
                    // tensor scale 固定是f32格式
                    input_data.emplace(
                        input_tensors[i * 3 + 1]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                  QuantizedInputs_[i].quantize_parameter_shape_),
                            QuantizedInputs_[i].scale_.get()));
                    // tensor zero_point
                    input_data.emplace(
                        input_tensors[i * 3 + 2]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                  QuantizedInputs_[i].quantize_parameter_shape_),
                            QuantizedInputs_[i].zero_point_.get()));
                }
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                auto input_size = QuantizedInputs_.size();
                for (size_t i = 0; i < input_size; i++) {
                    // tensor真实数据
                    input_data.emplace(input_tensors[i * 3]->Name(),
                                       ::spacemit::framework::OnnxTensorData(
                                           ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                                 QuantizedInputs_[i].shape_),
                                           QuantizedInputs_[i].data_.get()));
                    // tensor scale 固定是f32格式
                    input_data.emplace(
                        input_tensors[i * 3 + 1]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                  QuantizedInputs_[i].quantize_parameter_shape_),
                            QuantizedInputs_[i].scale_.get()));
                    // tensor zero_point
                    input_data.emplace(
                        input_tensors[i * 3 + 2]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                  QuantizedInputs_[i].quantize_parameter_shape_),
                            QuantizedInputs_[i].zero_point_.get()));
                }
            }
            // 再次量化的输入放入map中
            input_data.emplace(input_tensors[input_tensors.size() - 2]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                   &output_ref_scale_));
            if constexpr (std::is_same_v<ActType, float>) {
                input_data.emplace(input_tensors[input_tensors.size() - 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_ref_zero_point_));
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[input_tensors.size() - 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       &output_ref_zero_point_));
            }
        } else {
            // 把tensor数据放入map中
            if constexpr (std::is_same_v<ActType, float>) {
                auto input_size = Inputs_.size();
                for (size_t i = 0; i < input_size; i++) {
                    input_data.emplace(
                        input_tensors[i]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, Inputs_[i].shape_),
                            Inputs_[i].data_.get()));
                }
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                auto input_size = Inputs_.size();
                for (size_t i = 0; i < input_size; i++) {
                    input_data.emplace(
                        input_tensors[i]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, Inputs_[i].shape_),
                            Inputs_[i].data_.get()));
                }
            }
        }

        auto output_ref_shape = Output_Ref_.shape_;
        // 推理
        Execute(input_data, output_data);

        // 取出计算结果
        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";
        auto & output_tensor = output_data.find(output_name)->second;

        // 进行比较
        auto   output_numel      = ShapeSize(output_ref_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Output_Ref_.data_.get());

        if (is_quantized_) {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 1.0f, 0.0f);
        } else {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
        }
    }

  private:
    // 输入tensor列表
    std::vector<FloatTensor<ActType>> Inputs_;
    // 输出tensor
    FloatTensor<ActType>              Output_Ref_;
    int                               axis_{ -1 };

    // 量化变量
    bool                                  is_quantized_{ false };
    std::vector<QuantizedTensor<ActType>> QuantizedInputs_;
    QuantizedTensor<ActType>              QuantizedOutputRefs_;
    float                                 output_ref_scale_{ 1.0f };
    ActType                               output_ref_zero_point_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

enum class ConcatElementType {
    S8,
    F32,
};

enum class ConcatShapeId {
    Shape3D_Axis0,
    Shape3D_Axis1,
    Shape3D_Axis2,
    Shape2D_Axis0,
    Shape2D_Axis1,
};

enum class ConcatQuantMode {
    None,
    Quantize,
    QDQ,
};

struct ConcatCase {
    ConcatElementType element_type;
    ConcatShapeId     shape;
    ConcatQuantMode   quant_mode;
};

struct ConcatShapeSpec {
    const char *                      name;
    std::vector<std::vector<int64_t>> input_shapes;
    SpineDims                         output_shape;
    int                               axis;
};

template <typename T> struct ConcatData {
    std::vector<std::vector<T>>       inputs;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<T>                    output_ref;
    SpineDims                         output_shape;
    int                               axis;
};

static std::vector<ConcatShapeId> GenerateConcatShapes() {
    return {
        ConcatShapeId::Shape3D_Axis0, ConcatShapeId::Shape3D_Axis1, ConcatShapeId::Shape3D_Axis2,
        ConcatShapeId::Shape2D_Axis0, ConcatShapeId::Shape2D_Axis1,
    };
}

static ConcatShapeSpec GetConcatShapeSpec(ConcatShapeId shape) {
    const SpineDims x3_shape{ 3, 3, 3 };

    switch (shape) {
        case ConcatShapeId::Shape3D_Axis0:
            return {
                "3D_Axis0", { x3_shape, x3_shape, x3_shape },
                 { 9,        3,        3        },
                 0
            };
        case ConcatShapeId::Shape3D_Axis1:
            return {
                "3D_Axis1", { x3_shape, x3_shape, x3_shape },
                 { 3,        9,        3        },
                 1
            };
        case ConcatShapeId::Shape3D_Axis2:
            return {
                "3D_Axis2", { x3_shape, x3_shape, x3_shape },
                 { 3,        3,        9        },
                 2
            };
        case ConcatShapeId::Shape2D_Axis0:
            return {
                "2D_Axis0", { { 2, 3 }, { 4, 3 } },
                 { 6,        3        },
                 0
            };
        case ConcatShapeId::Shape2D_Axis1:
            return {
                "2D_Axis1", { { 3, 2 }, { 3, 4 } },
                 { 3,        6        },
                 1
            };
        default:
            return { "Unknown", {}, {}, -1 };
    }
}

static const char * GetConcatElementTypeName(ConcatElementType element_type) {
    switch (element_type) {
        case ConcatElementType::S8:
            return "S8";
        case ConcatElementType::F32:
            return "F32";
        default:
            return "Unknown";
    }
}

static std::vector<ConcatCase> GenerateConcatCases() {
    std::vector<ConcatCase> test_cases{
        { ConcatElementType::S8, ConcatShapeId::Shape3D_Axis0, ConcatQuantMode::Quantize },
        { ConcatElementType::S8, ConcatShapeId::Shape3D_Axis0, ConcatQuantMode::QDQ      },
        { ConcatElementType::S8, ConcatShapeId::Shape3D_Axis2, ConcatQuantMode::QDQ      },
    };

    for (const auto shape : GenerateConcatShapes()) {
        test_cases.push_back({ ConcatElementType::S8, shape, ConcatQuantMode::None });
    }
    for (const auto shape : GenerateConcatShapes()) {
        test_cases.push_back({ ConcatElementType::F32, shape, ConcatQuantMode::None });
    }

    return test_cases;
}

static std::string GenerateConcatCaseName(const ::testing::TestParamInfo<ConcatCase> & info) {
    const auto & test_case = info.param;
    if (test_case.quant_mode == ConcatQuantMode::Quantize) {
        return "Concat_Quantize";
    }
    if (test_case.quant_mode == ConcatQuantMode::QDQ) {
        if (test_case.shape == ConcatShapeId::Shape3D_Axis0) {
            return "Concat_QDQ";
        }
        return std::string("Concat_QDQ_") + GetConcatShapeSpec(test_case.shape).name;
    }

    return std::string("Concat_") + GetConcatElementTypeName(test_case.element_type) + "_" +
           GetConcatShapeSpec(test_case.shape).name;
}

template <typename T> static std::vector<T> MakeSeq(int start, int end_inclusive) {
    std::vector<T> v;
    v.reserve(static_cast<size_t>(end_inclusive - start + 1));
    for (int i = start; i <= end_inclusive; ++i) {
        v.push_back(static_cast<T>(i));
    }
    return v;
}

// 3D 输入：三个 {3,3,3}，内容分别 1..27 / 28..54 / 55..81（这是原测试数据的结构）
template <typename T> static void Make3DInputs(std::vector<T> & x0, std::vector<T> & x1, std::vector<T> & x2) {
    x0 = MakeSeq<T>(1, 27);
    x1 = MakeSeq<T>(28, 54);
    x2 = MakeSeq<T>(55, 81);
}

template <typename T>
static std::vector<T> ConcatAxis0_3D(const std::vector<T> & x0, const std::vector<T> & x1, const std::vector<T> & x2) {
    std::vector<T> out;
    out.reserve(x0.size() + x1.size() + x2.size());
    out.insert(out.end(), x0.begin(), x0.end());
    out.insert(out.end(), x1.begin(), x1.end());
    out.insert(out.end(), x2.begin(), x2.end());
    return out;
}

// axis=1：按“层”拼，每层 9 个元素（3x3），每层 concat 成 3x9
template <typename T>
static std::vector<T> ConcatAxis1_3D(const std::vector<T> & x0, const std::vector<T> & x1, const std::vector<T> & x2) {
    std::vector<T> out;
    out.reserve(x0.size() + x1.size() + x2.size());
    for (int layer = 0; layer < 3; ++layer) {
        out.insert(out.end(), x0.begin() + layer * 9, x0.begin() + (layer + 1) * 9);
        out.insert(out.end(), x1.begin() + layer * 9, x1.begin() + (layer + 1) * 9);
        out.insert(out.end(), x2.begin() + layer * 9, x2.begin() + (layer + 1) * 9);
    }
    return out;
}

// axis=2：按“层+行”拼，每行 3 个元素，拼成 9 个元素
template <typename T>
static std::vector<T> ConcatAxis2_3D(const std::vector<T> & x0, const std::vector<T> & x1, const std::vector<T> & x2) {
    std::vector<T> out;
    out.reserve(x0.size() + x1.size() + x2.size());
    for (int layer = 0; layer < 3; ++layer) {
        for (int row = 0; row < 3; ++row) {
            const int base = layer * 9 + row * 3;
            out.insert(out.end(), x0.begin() + base, x0.begin() + base + 3);
            out.insert(out.end(), x1.begin() + base, x1.begin() + base + 3);
            out.insert(out.end(), x2.begin() + base, x2.begin() + base + 3);
        }
    }
    return out;
}

template <typename T> static std::vector<T> ConcatAxis1_2D(const std::vector<T> & x0, const std::vector<T> & x1) {
    std::vector<T> out;
    out.reserve(x0.size() + x1.size());
    for (int row = 0; row < 3; ++row) {
        out.insert(out.end(), x0.begin() + row * 2, x0.begin() + row * 2 + 2);
        out.insert(out.end(), x1.begin() + row * 4, x1.begin() + row * 4 + 4);
    }
    return out;
}

template <typename T> static std::vector<std::vector<T>> MakeConcatInputs(ConcatShapeId shape) {
    switch (shape) {
        case ConcatShapeId::Shape3D_Axis0:
        case ConcatShapeId::Shape3D_Axis1:
        case ConcatShapeId::Shape3D_Axis2:
            {
                std::vector<T> x0, x1, x2;
                Make3DInputs(x0, x1, x2);
                return { x0, x1, x2 };
            }
        case ConcatShapeId::Shape2D_Axis0:
            return { MakeSeq<T>(1, 6), MakeSeq<T>(7, 18) };
        case ConcatShapeId::Shape2D_Axis1:
            return { MakeSeq<T>(1, 6), MakeSeq<T>(7, 18) };
        default:
            return {};
    }
}

template <typename T>
static std::vector<T> MakeConcatOutputRef(ConcatShapeId shape, const std::vector<std::vector<T>> & inputs) {
    switch (shape) {
        case ConcatShapeId::Shape3D_Axis0:
            return ConcatAxis0_3D(inputs[0], inputs[1], inputs[2]);
        case ConcatShapeId::Shape3D_Axis1:
            return ConcatAxis1_3D(inputs[0], inputs[1], inputs[2]);
        case ConcatShapeId::Shape3D_Axis2:
            return ConcatAxis2_3D(inputs[0], inputs[1], inputs[2]);
        case ConcatShapeId::Shape2D_Axis0:
            return ConcatAxis0_3D(inputs[0], inputs[1], std::vector<T>{});
        case ConcatShapeId::Shape2D_Axis1:
            return ConcatAxis1_2D(inputs[0], inputs[1]);
        default:
            return {};
    }
}

template <typename T> static ConcatData<T> MakeConcatData(ConcatShapeId shape) {
    const auto spec   = GetConcatShapeSpec(shape);
    auto       inputs = MakeConcatInputs<T>(shape);

    return {
        inputs, spec.input_shapes, MakeConcatOutputRef(shape, inputs), spec.output_shape, spec.axis,
    };
}

static inline int8_t ClampInt8(int32_t q) {
    if (q > 127) {
        q = 127;
    }
    if (q < -128) {
        q = -128;
    }
    return static_cast<int8_t>(q);
}

static std::vector<int8_t> QuantizeToS8(const std::vector<float> & src, float scale, int8_t zp) {
    std::vector<int8_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const int32_t q = static_cast<int32_t>(std::round(static_cast<double>(src[i]) / scale) + zp);
        out[i]          = ClampInt8(q);
    }
    return out;
}

static std::vector<float> DequantizeFromS8(const std::vector<int8_t> & src, float scale, int8_t zp) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = (static_cast<int32_t>(src[i]) - zp) * scale;
    }
    return out;
}

template <typename T> static void RunPlainConcatCase(ConcatShapeId shape) {
    const auto             data = MakeConcatData<T>(shape);
    SpineConcatOpTester<T> test(data.inputs, data.input_shapes, data.output_ref, data.output_shape, data.axis);
    test.Run();
}

static void RunQuantizedConcatCase(ConcatShapeId shape, ConcatQuantMode quant_mode) {
    const auto                data     = MakeConcatData<int8_t>(shape);
    const std::vector<float>  x_scales = quant_mode == ConcatQuantMode::Quantize ?
                                             std::vector<float>{ 0.125f, 0.125f, 0.125f } :
                                             std::vector<float>{ 0.125f, 0.25f, 0.375f };
    const std::vector<int8_t> x_zps = quant_mode == ConcatQuantMode::Quantize ? std::vector<int8_t>{ -20, -20, -20 } :
                                                                                std::vector<int8_t>{ -20, -40, -60 };
    const float               out_scale = quant_mode == ConcatQuantMode::Quantize ? 0.125f : 0.25f;
    const int8_t              out_zp    = quant_mode == ConcatQuantMode::Quantize ? -20 : -40;
    std::vector<int8_t>       out_ref;

    if (quant_mode == ConcatQuantMode::Quantize) {
        out_ref = data.output_ref;
    } else {
        std::vector<std::vector<float>> dequantized_inputs;
        dequantized_inputs.reserve(data.inputs.size());
        for (size_t i = 0; i < data.inputs.size(); ++i) {
            dequantized_inputs.push_back(DequantizeFromS8(data.inputs[i], x_scales[i], x_zps[i]));
        }
        out_ref = QuantizeToS8(MakeConcatOutputRef(shape, dequantized_inputs), out_scale, out_zp);
    }

    SpineConcatOpTester<int8_t> test(data.inputs, data.input_shapes, x_scales, x_zps, out_ref, data.output_shape,
                                     out_scale, out_zp, data.axis);
    test.Run();
}

class ConcatTestSuite : public ::testing::TestWithParam<ConcatCase> {
  protected:
    void SetUp() override {
        const auto test_case = GetParam();

        if (test_case.quant_mode != ConcatQuantMode::None) {
            RunQuantizedConcatCase(test_case.shape, test_case.quant_mode);
            return;
        }

        switch (test_case.element_type) {
            case ConcatElementType::S8:
                RunPlainConcatCase<int8_t>(test_case.shape);
                break;
            case ConcatElementType::F32:
                RunPlainConcatCase<float>(test_case.shape);
                break;
            default:
                FAIL() << "Unsupported concat element type";
        }
    }
};

TEST_P(ConcatTestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(ConcatTest,
                         ConcatTestSuite,
                         ::testing::ValuesIn(GenerateConcatCases()),
                         GenerateConcatCaseName);

// N=1 concat on axis 1. Old overlap treated leading 1s as axis 0 and skipped
// the copy. Keep this case on the memcpy path. CenterPoint's EP graph is NHWC
// axis=3 and does not hit this condition.
TEST(ConcatOp, NchwN1Axis1) {
    const std::vector<std::vector<float>> inputs = {
        { 1, 2, 3, 4 },
        { 5, 6, 7, 8, 9, 10, 11, 12 }
    };
    const std::vector<std::vector<int64_t>> input_shapes = {
        { 1, 1, 2, 2 },
        { 1, 2, 2, 2 }
    };
    const std::vector<float>   output_ref   = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const SpineDims            output_shape = { 1, 3, 2, 2 };
    SpineConcatOpTester<float> tester(inputs, input_shapes, output_ref, output_shape, 1);
    tester.Run();
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
