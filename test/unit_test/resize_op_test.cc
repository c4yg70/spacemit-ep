// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "algorithm"
#include <ostream>

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, QTypeEnum QType> class SpineResizeOpTester : public SpineOptester {
  public:
    SpineResizeOpTester(int threads = 1) : SpineOptester(threads) { op_type_ = "Resize"; }

    void SetMode(const std::string & mode) { mode_ = mode; }

    void SetCoordinateTransformationMode(const std::string & mode) { coordinate_transformation_mode_ = mode; }

    void SetNearestMode(const std::string & mode) { nearest_mode_ = mode; }

    void SetScales(const std::vector<float> scales) {
        int64_t scale_shape_size = scales.size();

        if (scales_.data_ == nullptr) {
            scales_.data_ = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, scale_shape_size));
        }

        auto * scale_data = scales_.data_.get();
        for (size_t i = 0; i < scale_shape_size; ++i) {
            scale_data[i] = static_cast<ActType>(scales[i]);
        }

        scales_.shape_ = { scale_shape_size };
    }

    void GenerateRandomInputF(const SpineDims & shape,
                              ActType           min = static_cast<ActType>(-5.0f),
                              ActType           max = static_cast<ActType>(5.0f)) {
        GenerateRandom(InputF_, shape, min, max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * X_tensor = MakeTensor("X", true, false);
            input_tensors.push_back(X_tensor);

            auto * roi_tensor = MakeTensor("roi", true, false);
            input_tensors.push_back(roi_tensor);

            auto * scales_tensor = MakeTensor("scales", true, false);
            input_tensors.push_back(scales_tensor);

            auto * resize_node = MakeNode(op_type_, "ResizeNode", { X_tensor, roi_tensor, scales_tensor }, 1);

            resize_node->AddAttribute("mode", mode_);

            resize_node->AddAttribute("coordinate_transformation_mode", coordinate_transformation_mode_);

            resize_node->AddAttribute("nearest_mode", nearest_mode_);

            auto & Y_out_tensor = resize_node->Output(0);
            output_tensors.push_back(&Y_out_tensor);
            AddOutputs(&Y_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, InputF_.shape_),
                                                             InputF_.data_.get()));
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, {}), nullptr));
            input_data.emplace(input_tensors[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, scales_.shape_),
                                                             scales_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, InputF_.shape_),
                                                             InputF_.data_.get()));
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, {}), nullptr));
            input_data.emplace(input_tensors[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, scales_.shape_),
                                                             scales_.data_.get()));
        }

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);

        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "Output name " << output_name << " not found";
        auto & output_tensor = output_data.find(output_name)->second;

        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());

        CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
    }

  private:
    std::string op_type_;
    std::string coordinate_transformation_mode_;
    std::string mode_;
    std::string nearest_mode_;

    QuantizedTensor<ActType>     Input_;
    QuantizedTensor<float>       scales_;
    FloatTensor<ActType>         InputF_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    ActType LinearInterpolation(const ActType * input,
                                int64_t         N,
                                int64_t         H,
                                int64_t         W,
                                int64_t         C,
                                int64_t         n,
                                float           h_in,
                                float           w_in,
                                int64_t         c) {
        // 计算四个邻域坐标
        const int64_t h0 = static_cast<int64_t>(std::floor(h_in));
        const int64_t h1 = std::min(h0 + 1, H - 1);
        const int64_t w0 = static_cast<int64_t>(std::floor(w_in));
        const int64_t w1 = std::min(w0 + 1, W - 1);

        // 计算插值权重
        const float h_weight = h_in - h0;
        const float w_weight = w_in - w0;

        // 读取四个邻域值
        const int64_t idx00 = ((n * H + h0) * W + w0) * C + c;
        const int64_t idx01 = ((n * H + h0) * W + w1) * C + c;
        const int64_t idx10 = ((n * H + h1) * W + w0) * C + c;
        const int64_t idx11 = ((n * H + h1) * W + w1) * C + c;

        const float val00 = static_cast<float>(input[idx00]);
        const float val01 = static_cast<float>(input[idx01]);
        const float val10 = static_cast<float>(input[idx10]);
        const float val11 = static_cast<float>(input[idx11]);

        // 双线性插值计算
        const float val_h0 = val00 * (1 - w_weight) + val01 * w_weight;
        const float val_h1 = val10 * (1 - w_weight) + val11 * w_weight;
        const float val    = val_h0 * (1 - h_weight) + val_h1 * h_weight;

        // 转换回原类型
        return static_cast<ActType>(val);
    }

    ActType NearestInterpolation(const ActType * input,
                                 int64_t         N,
                                 int64_t         H,
                                 int64_t         W,
                                 int64_t         C,
                                 int64_t         n,
                                 float           h_in,
                                 float           w_in,
                                 int64_t         c) {
        int64_t ih = 0, iw = 0;

        // 按 nearest_mode 计算整数坐标
        if (nearest_mode_ == "floor") {
            ih = static_cast<int64_t>(std::floor(h_in));
            iw = static_cast<int64_t>(std::floor(w_in));
        } else if (nearest_mode_ == "round_prefer_floor") {
            ih = static_cast<int64_t>(std::round(h_in));
            iw = static_cast<int64_t>(std::round(w_in));
        } else if (nearest_mode_ == "ceil") {
            ih = static_cast<int64_t>(std::ceil(h_in));
            iw = static_cast<int64_t>(std::ceil(w_in));
        }

        // 边界保护
        ih = std::clamp(ih, 0L, H - 1);
        iw = std::clamp(iw, 0L, W - 1);

        // 读取输入值
        const int64_t idx = ((n * H + ih) * W + iw) * C + c;
        return input[idx];
    }

    void ComputeInputCoordinate(int64_t oh,
                                int64_t ow,
                                float   scale_h,
                                float   scale_w,
                                int64_t H,
                                int64_t W,
                                float & h_in,
                                float & w_in) {
        if (coordinate_transformation_mode_ == "asymmetric") {
            h_in = oh / scale_h;
            w_in = ow / scale_w;
        } else if (coordinate_transformation_mode_ == "half_pixel") {
            h_in = (oh + 0.5f) / scale_h - 0.5f;
            w_in = (ow + 0.5f) / scale_w - 0.5f;
        } else if (coordinate_transformation_mode_ == "pytorch_half_pixel") {
            h_in = std::max(0.0f, (oh + 0.5f) / scale_h - 0.5f);
            w_in = std::max(0.0f, (ow + 0.5f) / scale_w - 0.5f);
        }

        h_in = std::clamp(h_in, 0.0f, static_cast<float>(H - 1));
        w_in = std::clamp(w_in, 0.0f, static_cast<float>(W - 1));
    }

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        const ActType * input_data;
        SpineDims       in_shape = std::vector<int64_t>{ 0, 0, 0, 0 };
        if constexpr (std::is_same<ActType, float>::value || std::is_same<ActType, _spe_fp16_>::value) {
            in_shape   = InputF_.shape_;
            input_data = InputF_.data_.get();
        }
        const auto    rank       = in_shape.size() - 2;
        const float * scale_data = scales_.data_.get();
        const size_t  dims       = in_shape.size();

        // 计算输出 shape
        Y_shape.resize(dims);
        for (size_t i = 0; i < dims; ++i) {
            Y_shape[i] = static_cast<int64_t>(std::round(in_shape[i] * scale_data[i]));
        }

        const int64_t output_shape_numel = ShapeSize(Y_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        ActType * output_data = Y_Ref_.get();

        auto channel = Y_shape[Y_shape.size() - 1];

        auto input_h  = in_shape[1];
        auto input_w  = in_shape[2];
        auto output_h = Y_shape[1];
        auto output_w = Y_shape[2];
        auto batch    = Y_shape[0];

        auto scale_h = scale_data[1];
        auto scale_w = scale_data[2];

        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t h = 0; h < output_h; ++h) {
                for (int64_t w = 0; w < output_w; ++w) {
                    float h_in, w_in;
                    ComputeInputCoordinate(h, w, scale_h, scale_w, input_h, input_w, h_in, w_in);
                    for (int64_t c = 0; c < channel; ++c) {
                        ActType val = static_cast<ActType>(0.0f);
                        if (mode_ == "nearest") {
                            val = NearestInterpolation(input_data, batch, input_h, input_w, channel, n, h_in, w_in, c);
                        } else if (mode_ == "linear") {
                            val = LinearInterpolation(input_data, batch, input_h, input_w, channel, n, h_in, w_in, c);
                        }

                        output_data[((n * output_h + h) * output_w + w) * channel + c] = val;
                    }
                }
            }
        }
    }
};

struct ResizeCase {
    std::string        name;
    int64_t            threads{ 1 };
    std::string        mode;  // "nearest" / "linear"
    std::string        ctm;   // coordinate_transformation_mode
    std::string        nearest_mode;
    std::vector<float> scales;
    SpineDims          input_shape;
    int                iters{ 10 };
};

static void PrintTo(const ResizeCase & resize_case, std::ostream * os) {
    *os << "ResizeCase{";
    *os << "name=" << resize_case.name;
    *os << ", threads=" << resize_case.threads;
    *os << ", mode=" << resize_case.mode;
    *os << ", ctm=" << resize_case.ctm;
    *os << ", nearest_mode=" << resize_case.nearest_mode;
    *os << ", scales=" << ::testing::PrintToString(resize_case.scales);
    *os << ", input_shape=" << ::testing::PrintToString(resize_case.input_shape);
    *os << ", iters=" << resize_case.iters;
    *os << "}";
}

static std::string GenerateResizeCaseName(const ::testing::TestParamInfo<ResizeCase> & info) {
    return info.param.name;
}

static void AppendNearestBaseCases(std::vector<ResizeCase> &    out,
                                   const std::string &          dtype_tag,  // "F16"/"F32"
                                   const std::string &          case_tag,   // "" or "_CASE0"
                                   const std::vector<float> &   scales,
                                   const SpineDims &            shape_b1,
                                   const SpineDims &            shape_b2,
                                   const std::vector<int64_t> & threads_list) {
    for (auto t : threads_list) {
        // batch=1
        {
            ResizeCase c;
            c.name         = "Resize_Nearest_" + dtype_tag + case_tag + "_T" + std::to_string(t);
            c.threads      = t;
            c.mode         = "nearest";
            c.ctm          = "asymmetric";
            c.nearest_mode = "floor";
            c.scales       = scales;
            c.input_shape  = shape_b1;
            out.push_back(std::move(c));
        }
        // batch=2
        {
            ResizeCase c;
            c.name         = "Resize_Nearest_" + dtype_tag + "_B2" + case_tag + "_T" + std::to_string(t);
            c.threads      = t;
            c.mode         = "nearest";
            c.ctm          = "asymmetric";
            c.nearest_mode = "floor";
            c.scales       = scales;
            c.input_shape  = shape_b2;
            out.push_back(std::move(c));
        }
    }
}

static std::vector<ResizeCase> GenerateResizeF16Cases() {
    std::vector<ResizeCase> cases;

    // 1) 基础 nearest：batch{1,2} × threads{1,4}（笛卡尔积 2×2=4）
    AppendNearestBaseCases(cases,
                           /*dtype_tag=*/"F16",
                           /*case_tag=*/"",
                           /*scales=*/{ 1.0f, 2.0f, 2.0f, 1.0f },
                           /*shape_b1=*/{ 1, 16, 16, 32 },
                           /*shape_b2=*/{ 2, 16, 16, 32 },
                           /*threads_list=*/{ 1, 4 });

    // 2) 额外 nearest：原来 T4_2 ~ T4_9（保持数量/名字/重复 scales 不变）
    struct Extra {
        const char *       suffix;  // "_2" ... "_9"
        std::vector<float> scales;
    };

    const Extra extras[] = {
        { "_2", { 1.0f, 3.0f, 3.0f, 1.0f } },
        { "_3", { 1.0f, 4.0f, 3.0f, 1.0f } },
        { "_4", { 1.0f, 2.0f, 1.0f, 1.0f } },
        { "_5", { 1.0f, 2.0f, 4.0f, 1.0f } },
        { "_6", { 1.0f, 3.0f, 4.0f, 1.0f } },
        { "_7", { 1.0f, 4.0f, 3.0f, 1.0f } }, // 原文件就是重复
        { "_8", { 1.0f, 3.0f, 2.0f, 1.0f } },
        { "_9", { 1.0f, 4.0f, 4.0f, 1.0f } },
    };

    for (const auto & e : extras) {
        ResizeCase c;
        c.name         = std::string("Resize_Nearest_F16_T4") + e.suffix;
        c.threads      = 4;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = e.scales;
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    for (const auto & e : extras) {
        ResizeCase c;
        c.name         = std::string("Resize_Nearest_F16_B2_T4") + e.suffix;
        c.threads      = 4;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = e.scales;
        c.input_shape  = { 2, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    // 用例数应为 12（4 + 8）
    return cases;
}

static std::vector<ResizeCase> GenerateResizeF32Cases() {
    std::vector<ResizeCase> cases;

    // 1) nearest CASE0：batch{1,2} × threads{1,4}（笛卡尔积 4）
    AppendNearestBaseCases(cases,
                           /*dtype_tag=*/"F32",
                           /*case_tag=*/"_CASE0",
                           /*scales=*/{ 1.0f, 2.0f, 2.0f, 1.0f },
                           /*shape_b1=*/{ 1, 16, 16, 32 },
                           /*shape_b2=*/{ 2, 16, 16, 32 },
                           /*threads_list=*/{ 1, 4 });

    // 2) nearest CASE1：threads{1,4}（2）
    for (auto t : std::vector<int64_t>{ 1, 4 }) {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_CASE1_T" + std::to_string(t);
        c.threads      = t;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 4.0f, 4.0f, 1.0f };
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    for (auto t : std::vector<int64_t>{ 1, 4 }) {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_B2_CASE1_T" + std::to_string(t);
        c.threads      = t;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 2.0f, 2.0f, 1.0f };
        c.input_shape  = { 2, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    for (auto t : std::vector<int64_t>{ 1, 4 }) {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_B2_CASE2_T" + std::to_string(t);
        c.threads      = t;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 4.0f, 4.0f, 1.0f };
        c.input_shape  = { 2, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    for (auto t : std::vector<int64_t>{ 1, 4 }) {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_B5_CASE1_T" + std::to_string(t);
        c.threads      = t;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 2.0f, 2.0f, 1.0f };
        c.input_shape  = { 5, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    for (auto t : std::vector<int64_t>{ 1, 4 }) {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_B5_CASE2_T" + std::to_string(t);
        c.threads      = t;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 4.0f, 4.0f, 1.0f };
        c.input_shape  = { 5, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    // 3) linear：三个固定用例（保持原名/数量）
    {
        ResizeCase c;
        c.name         = "Resize_Linear_F32_CASE0_T1";
        c.threads      = 1;
        c.mode         = "linear";
        c.ctm          = "half_pixel";
        c.nearest_mode = "floor";  // 原用例也设置了
        c.scales       = { 1.0f, 5.0f, 5.0f, 1.0f };
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }
    {
        ResizeCase c;
        c.name         = "Resize_Linear_F32_CASE1_T1";
        c.threads      = 1;
        c.mode         = "linear";
        c.ctm          = "half_pixel";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 2.0f, 2.0f, 1.0f };
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }
    {
        ResizeCase c;
        c.name         = "Resize_Linear_F32_B2_CASE1_T1";
        c.threads      = 1;
        c.mode         = "linear";
        c.ctm          = "half_pixel";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 2.0f, 2.0f, 1.0f };
        c.input_shape  = { 2, 16, 16, 32 };
        cases.push_back(std::move(c));
    }
    {
        ResizeCase c;
        c.name         = "Resize_Nearest_F32_Downsample_HALF_T1";
        c.threads      = 1;
        c.mode         = "nearest";
        c.ctm          = "asymmetric";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 0.5f, 0.5f, 1.0f };
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }
    {
        ResizeCase c;
        c.name         = "Resize_Linear_F32_Downsample_HALF_T1";
        c.threads      = 1;
        c.mode         = "linear";
        c.ctm          = "half_pixel";
        c.nearest_mode = "floor";
        c.scales       = { 1.0f, 0.5f, 0.5f, 1.0f };
        c.input_shape  = { 1, 16, 16, 32 };
        cases.push_back(std::move(c));
    }

    // 用例数应为 17（12 nearest + 3 linear + 2 downsample）
    return cases;
}

template <typename ActType> class ResizeTestSuite : public ::testing::TestWithParam<ResizeCase> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        SpineResizeOpTester<ActType, QTypeEnum::FLOAT_ENUM> test(static_cast<int>(c.threads));
        test.SetMode(c.mode);
        test.SetCoordinateTransformationMode(c.ctm);
        test.SetNearestMode(c.nearest_mode);
        test.SetScales(c.scales);

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInputF(c.input_shape);
            test.Run();
        }
    }
};

using ResizeF16TestSuite = ResizeTestSuite<_spe_fp16_>;
using ResizeF32TestSuite = ResizeTestSuite<float>;

TEST_P(ResizeF16TestSuite, _) {}

TEST_P(ResizeF32TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(ResizeTest,
                         ResizeF16TestSuite,
                         ::testing::ValuesIn(GenerateResizeF16Cases()),
                         GenerateResizeCaseName);

INSTANTIATE_TEST_SUITE_P(ResizeTest,
                         ResizeF32TestSuite,
                         ::testing::ValuesIn(GenerateResizeF32Cases()),
                         GenerateResizeCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
