#include "spine_graph_test_builder.h"
// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_lstm.h"
#include "optimizer/spine_graph_transformer.h"
#include "spe_kernel_data_types.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include "onnx/onnx_pb.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {
namespace {

float Sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

void Dequant(const int8_t * src,
             const float *  scale,
             const int8_t * zp,
             float *        dst,
             int64_t        rows,
             int64_t        cols,
             int64_t        param_size) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const float s     = param_size == 1 ? scale[0] : scale[c];
            const float z     = param_size == 1 ? static_cast<float>(zp[0]) : static_cast<float>(zp[c]);
            dst[r * cols + c] = (static_cast<float>(src[r * cols + c]) - z) * s;
        }
    }
}

std::vector<_spe_fp16_> ToFp16(const std::vector<float> & src) {
    std::vector<_spe_fp16_> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = _spe_fp16_(src[i]);
    }
    return dst;
}

std::vector<float> FromFp16(const std::vector<_spe_fp16_> & src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
    return dst;
}

std::vector<float> RoundTripFp16(const std::vector<float> & src) {
    return FromFp16(ToFp16(src));
}

void Gemm(const float * a, const float * b, float * c, int64_t m, int64_t n, int64_t k) {
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

void ReferenceLstm(const float * x,
                   const float * w,
                   const float * r,
                   const float * bias,
                   const float * init_h,
                   const float * init_c,
                   float *       y,
                   float *       y_h,
                   float *       y_c,
                   int64_t       seq,
                   int64_t       batch,
                   int64_t       input,
                   int64_t       hidden) {
    const int64_t      gate = hidden * 4;
    std::vector<float> xw(static_cast<size_t>(seq * batch * gate));
    std::vector<float> h(init_h, init_h + batch * hidden);
    std::vector<float> c(init_c, init_c + batch * hidden);
    std::vector<float> hr(static_cast<size_t>(batch * gate));
    Gemm(x, w, xw.data(), seq * batch, gate, input);

    const float * wb = bias;
    const float * rb = bias + gate;
    for (int64_t t = 0; t < seq; ++t) {
        Gemm(h.data(), r, hr.data(), batch, gate, hidden);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t j = 0; j < hidden; ++j) {
                const int64_t idx = b * hidden + j;
                auto          g   = [&](int64_t off) {
                    return xw[(t * batch + b) * gate + off + j] + hr[b * gate + off + j] + wb[off + j] + rb[off + j];
                };
                const float i_t                 = Sigmoid(g(0));
                const float o_t                 = Sigmoid(g(hidden));
                const float f_t                 = Sigmoid(g(hidden * 2));
                const float g_t                 = std::tanh(g(hidden * 3));
                c[idx]                          = f_t * c[idx] + i_t * g_t;
                h[idx]                          = o_t * std::tanh(c[idx]);
                y[(t * batch + b) * hidden + j] = h[idx];
            }
        }
    }
    if (y_h != nullptr) {
        std::memcpy(y_h, h.data(), static_cast<size_t>(batch * hidden) * sizeof(float));
    }
    if (y_c != nullptr) {
        std::memcpy(y_c, c.data(), static_cast<size_t>(batch * hidden) * sizeof(float));
    }
}

}  // namespace

struct LstmCase {
    const char * name;
    int          threads;
    int64_t      seq;
    int64_t      batch;
    int64_t      input;
    int64_t      hidden;
    bool         per_tensor_scale;
    bool         nonzero_zp;
};

class SpineLstmOpTester : public SpineOptester {
  public:
    explicit SpineLstmOpTester(int threads) : SpineOptester(threads) {}

    void SetCase(const LstmCase & c) { c_ = c; }

    void Generate() {
        const int64_t gate       = c_.hidden * 4;
        const int64_t scale_size = c_.per_tensor_scale ? 1 : gate;
        x_.assign(static_cast<size_t>(c_.seq * c_.batch * c_.input), 0.0f);
        w_.assign(static_cast<size_t>(c_.input * gate), 0);
        r_.assign(static_cast<size_t>(c_.hidden * gate), 0);
        w_scale_.assign(static_cast<size_t>(scale_size), 0.02f);
        r_scale_.assign(static_cast<size_t>(scale_size), 0.03f);
        w_zp_.assign(static_cast<size_t>(scale_size), 0);
        r_zp_.assign(static_cast<size_t>(scale_size), 0);
        bias_.assign(static_cast<size_t>(8 * c_.hidden), 0.0f);
        h0_.assign(static_cast<size_t>(c_.batch * c_.hidden), 0.0f);
        c0_.assign(static_cast<size_t>(c_.batch * c_.hidden), 0.0f);

        for (size_t i = 0; i < x_.size(); ++i) {
            x_[i] = static_cast<float>((static_cast<int>(i) % 7) - 3) * 0.1f;
        }
        for (size_t i = 0; i < w_.size(); ++i) {
            w_[i] = static_cast<int8_t>((static_cast<int>(i) % 13) - 6);
        }
        for (size_t i = 0; i < r_.size(); ++i) {
            r_[i] = static_cast<int8_t>((static_cast<int>(i) % 11) - 5);
        }
        for (size_t i = 0; i < bias_.size(); ++i) {
            bias_[i] = static_cast<float>((static_cast<int>(i) % 5) - 2) * 0.01f;
        }
        for (size_t i = 0; i < h0_.size(); ++i) {
            h0_[i] = static_cast<float>((static_cast<int>(i) % 7) - 3) * 0.1f;
            c0_[i] = static_cast<float>((static_cast<int>(i) % 5) - 2) * 0.05f;
        }
        if (c_.nonzero_zp) {
            for (size_t i = 0; i < w_zp_.size(); ++i) {
                w_zp_[i] = static_cast<int8_t>((static_cast<int>(i) % 5) - 2);
                r_zp_[i] = static_cast<int8_t>((static_cast<int>(i) % 3) - 1);
            }
        }
    }

    void ExpectDecomposedGraph() {
        bool saw_lstm = false;
        bool saw_dq   = false;
        bool saw_tr   = false;
        for (auto * node : GetSpineGraph().GetSpineNodes()) {
            if (node == nullptr) {
                continue;
            }
            EXPECT_NE(node->OpType(), "DynamicQuantizeLSTM");
            if (node->OpType() == "LSTM") {
                saw_lstm = true;
            } else if (node->OpType() == "DequantizeLinear") {
                saw_dq = true;
                EXPECT_TRUE(node->IsFoldConstantCandidate());
            } else if (node->OpType() == "Transpose") {
                saw_tr = true;
                EXPECT_TRUE(node->IsFoldConstantCandidate());
            }
        }
        ASSERT_TRUE(saw_lstm && saw_dq && saw_tr);
    }

    void CheckOutputs(
        const ::spacemit::framework::SpineTensor &                                              y_t,
        const ::spacemit::framework::SpineTensor &                                              yh_t,
        const ::spacemit::framework::SpineTensor &                                              yc_t,
        const std::vector<float> &                                                              expected_y,
        const std::vector<float> &                                                              expected_yh,
        const std::vector<float> &                                                              expected_yc,
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data,
        bool                                                                                    fp16 = false) {
        auto check = [&](const ::spacemit::framework::SpineTensor & tensor, const SpineDims & shape,
                         const std::vector<float> & expected) {
            ASSERT_TRUE(output_data.find(tensor.Name()) != output_data.end());
            auto &     out        = output_data.find(tensor.Name())->second;
            const auto pred_numel = ShapeSize(out.tensor_info.shape);
            EXPECT_EQ(out.tensor_info.shape, shape);
            if (fp16) {
                EXPECT_EQ(out.tensor_info.dtype, ::spacemit::core::dtype::kFloat16);
                std::vector<float> pred(static_cast<size_t>(pred_numel));
                const auto *       pred16 = reinterpret_cast<const _spe_fp16_ *>(out.GetBufferRaw());
                for (int64_t i = 0; i < pred_numel; ++i) {
                    pred[static_cast<size_t>(i)] = static_cast<float>(pred16[i]);
                }
                CheckOutput<float>(pred.data(), expected.data(), pred_numel, static_cast<int64_t>(expected.size()),
                                   1e-3, 1e-3);
            } else {
                CheckOutput<float>(reinterpret_cast<float *>(out.GetBufferRaw()), expected.data(), pred_numel,
                                   static_cast<int64_t>(expected.size()), 1e-5, 1e-4);
            }
        };

        check(y_t, { c_.seq, 1, c_.batch, c_.hidden }, expected_y);
        check(yh_t, { 1, c_.batch, c_.hidden }, expected_yh);
        check(yc_t, { 1, c_.batch, c_.hidden }, expected_yc);
    }

    void ReferenceOutputs(std::vector<float> & expected_y,
                          std::vector<float> & expected_yh,
                          std::vector<float> & expected_yc,
                          std::vector<float> & w_f,
                          std::vector<float> & r_f) {
        const int64_t gate       = c_.hidden * 4;
        const int64_t scale_size = c_.per_tensor_scale ? 1 : gate;
        w_f.assign(static_cast<size_t>(c_.input * gate), 0.0f);
        r_f.assign(static_cast<size_t>(c_.hidden * gate), 0.0f);
        Dequant(w_.data(), w_scale_.data(), w_zp_.data(), w_f.data(), c_.input, gate, scale_size);
        Dequant(r_.data(), r_scale_.data(), r_zp_.data(), r_f.data(), c_.hidden, gate, scale_size);
        expected_y.assign(static_cast<size_t>(c_.seq * c_.batch * c_.hidden), 0.0f);
        expected_yh.assign(static_cast<size_t>(c_.batch * c_.hidden), 0.0f);
        expected_yc.assign(static_cast<size_t>(c_.batch * c_.hidden), 0.0f);
        ReferenceLstm(x_.data(), w_f.data(), r_f.data(), bias_.data(), h0_.data(), c0_.data(), expected_y.data(),
                      expected_yh.data(), expected_yc.data(), c_.seq, c_.batch, c_.input, c_.hidden);
    }

    void RunOnnxLstm(bool fp16 = false) {
        const int64_t gate = c_.hidden * 4;

        auto * x_t  = MakeTensor("X", true, false);
        auto * w_t  = MakeTensor("W", true, false);
        auto * r_t  = MakeTensor("R", true, false);
        auto * b_t  = MakeTensor("B", true, false);
        auto * h0_t = MakeTensor("H0", true, false);
        auto * c0_t = MakeTensor("C0", true, false);

        AddlInitializers(w_t);
        AddlInitializers(r_t);
        AddlInitializers(b_t);
        AddlInitializers(h0_t);
        AddlInitializers(c0_t);

        auto * node = MakeNode("LSTM", "lstm", { x_t, w_t, r_t, b_t, nullptr, h0_t, c0_t, nullptr }, 3);
        node->AddAttribute("hidden_size", static_cast<int>(c_.hidden));
        node->AddAttribute("direction", std::string("forward"));
        node->AddAttribute("input_forget", 0);

        auto & y_t  = node->Output(0);
        auto & yh_t = node->Output(1);
        auto & yc_t = node->Output(2);
        AddOutputs(&y_t);
        AddOutputs(&yh_t);
        AddOutputs(&yc_t);
        CreateExecutor();

        std::vector<float> w_f;
        std::vector<float> r_f;
        std::vector<float> expected_y;
        std::vector<float> expected_yh;
        std::vector<float> expected_yc;
        ReferenceOutputs(expected_y, expected_yh, expected_yc, w_f, r_f);

        // [K, 4*hidden] -> ONNX [4*hidden, K], matching the decompose transpose.
        std::vector<float> w_onnx(w_f.size());
        std::vector<float> r_onnx(r_f.size());
        for (int64_t r = 0; r < c_.input; ++r) {
            for (int64_t c = 0; c < gate; ++c) {
                w_onnx[static_cast<size_t>(c * c_.input + r)] = w_f[static_cast<size_t>(r * gate + c)];
            }
        }
        for (int64_t r = 0; r < c_.hidden; ++r) {
            for (int64_t c = 0; c < gate; ++c) {
                r_onnx[static_cast<size_t>(c * c_.hidden + r)] = r_f[static_cast<size_t>(r * gate + c)];
            }
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        if (fp16) {
            auto x16  = ToFp16(x_);
            auto w16  = ToFp16(w_onnx);
            auto r16  = ToFp16(r_onnx);
            auto b16  = ToFp16(bias_);
            auto h016 = ToFp16(h0_);
            auto c016 = ToFp16(c0_);
            auto x_rt = FromFp16(x16);
            auto w_rt = FromFp16(ToFp16(w_f));
            auto r_rt = FromFp16(ToFp16(r_f));
            auto b_rt = FromFp16(b16);
            auto h_rt = FromFp16(h016);
            auto c_rt = FromFp16(c016);
            ReferenceLstm(x_rt.data(), w_rt.data(), r_rt.data(), b_rt.data(), h_rt.data(), c_rt.data(),
                          expected_y.data(), expected_yh.data(), expected_yc.data(), c_.seq, c_.batch, c_.input,
                          c_.hidden);
            expected_y  = RoundTripFp16(expected_y);
            expected_yh = RoundTripFp16(expected_yh);
            expected_yc = RoundTripFp16(expected_yc);
            input_data.emplace("X", ::spacemit::framework::OnnxTensorData(
                                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16,
                                                                              { c_.seq, c_.batch, c_.input }),
                                        x16.data()));
            input_data.emplace("W", ::spacemit::framework::OnnxTensorData(
                                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16,
                                                                              { 1, gate, c_.input }),
                                        w16.data()));
            input_data.emplace("R", ::spacemit::framework::OnnxTensorData(
                                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16,
                                                                              { 1, gate, c_.hidden }),
                                        r16.data()));
            input_data.emplace(
                "B", ::spacemit::framework::OnnxTensorData(
                         ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, { 1, 8 * c_.hidden }),
                         b16.data()));
            input_data.emplace("H0", ::spacemit::framework::OnnxTensorData(
                                         ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16,
                                                                               { 1, c_.batch, c_.hidden }),
                                         h016.data()));
            input_data.emplace("C0", ::spacemit::framework::OnnxTensorData(
                                         ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16,
                                                                               { 1, c_.batch, c_.hidden }),
                                         c016.data()));
            Execute(input_data, output_data);
            CheckOutputs(y_t, yh_t, yc_t, expected_y, expected_yh, expected_yc, output_data, true);
            return;
        }
        input_data.emplace("X", ::spacemit::framework::OnnxTensorData(
                                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                          { c_.seq, c_.batch, c_.input }),
                                    x_.data()));
        input_data.emplace(
            "W", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1, gate, c_.input }),
                     w_onnx.data()));
        input_data.emplace(
            "R", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1, gate, c_.hidden }),
                     r_onnx.data()));
        input_data.emplace(
            "B", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1, 8 * c_.hidden }),
                     bias_.data()));
        input_data.emplace("H0", ::spacemit::framework::OnnxTensorData(
                                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                           { 1, c_.batch, c_.hidden }),
                                     h0_.data()));
        input_data.emplace("C0", ::spacemit::framework::OnnxTensorData(
                                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                           { 1, c_.batch, c_.hidden }),
                                     c0_.data()));

        Execute(input_data, output_data);
        CheckOutputs(y_t, yh_t, yc_t, expected_y, expected_yh, expected_yc, output_data);
    }

    void RunDynamicQuantizeLstm() {
        const int64_t gate       = c_.hidden * 4;
        const int64_t scale_size = c_.per_tensor_scale ? 1 : gate;

        auto * x_t       = MakeTensor("X", true, false);
        auto * w_t       = MakeTensor("W", true, false);
        auto * r_t       = MakeTensor("R", true, false);
        auto * b_t       = MakeTensor("B", true, false);
        auto * h0_t      = MakeTensor("H0", true, false);
        auto * c0_t      = MakeTensor("C0", true, false);
        auto * w_scale_t = MakeTensor("W_scale", true, false);
        auto * w_zp_t    = MakeTensor("W_zp", true, false);
        auto * r_scale_t = MakeTensor("R_scale", true, false);
        auto * r_zp_t    = MakeTensor("R_zp", true, false);

        AddlInitializers(w_t);
        AddlInitializers(r_t);
        AddlInitializers(b_t);
        AddlInitializers(h0_t);
        AddlInitializers(c0_t);
        AddlInitializers(w_scale_t);
        AddlInitializers(w_zp_t);
        AddlInitializers(r_scale_t);
        AddlInitializers(r_zp_t);

        auto * node =
            MakeNode("DynamicQuantizeLSTM", "dq_lstm",
                     { x_t, w_t, r_t, b_t, nullptr, h0_t, c0_t, nullptr, w_scale_t, w_zp_t, r_scale_t, r_zp_t }, 3);
        node->AddAttribute("hidden_size", static_cast<int>(c_.hidden));
        node->AddAttribute("direction", std::string("forward"));
        node->AddAttribute("input_forget", 0);

        auto & y_t  = node->Output(0);
        auto & yh_t = node->Output(1);
        auto & yc_t = node->Output(2);
        AddOutputs(&y_t);
        AddOutputs(&yh_t);
        AddOutputs(&yc_t);

        ::spacemit::optimizer::SpineGraphTransformer::DecomposeDynamicQuantizeLSTM(GetSpineGraph());
        ExpectDecomposedGraph();
        CreateExecutor();

        std::vector<float> w_f;
        std::vector<float> r_f;
        std::vector<float> expected_y;
        std::vector<float> expected_yh;
        std::vector<float> expected_yc;
        ReferenceOutputs(expected_y, expected_yh, expected_yc, w_f, r_f);

        const SpineDims scale_shape = scale_size == 1 ? std::vector<int64_t>{ 1 } : std::vector<int64_t>{ gate };
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace("X", ::spacemit::framework::OnnxTensorData(
                                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                          { c_.seq, c_.batch, c_.input }),
                                    x_.data()));
        input_data.emplace(
            "W", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1, c_.input, gate }),
                     w_.data()));
        input_data.emplace(
            "R", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1, c_.hidden, gate }),
                     r_.data()));
        input_data.emplace(
            "B", ::spacemit::framework::OnnxTensorData(
                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1, 8 * c_.hidden }),
                     bias_.data()));
        input_data.emplace("H0", ::spacemit::framework::OnnxTensorData(
                                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                           { 1, c_.batch, c_.hidden }),
                                     h0_.data()));
        input_data.emplace("C0", ::spacemit::framework::OnnxTensorData(
                                     ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                           { 1, c_.batch, c_.hidden }),
                                     c0_.data()));
        input_data.emplace("W_scale",
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, scale_shape),
                               w_scale_.data()));
        input_data.emplace(
            "W_zp",
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, scale_shape), w_zp_.data()));
        input_data.emplace("R_scale",
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, scale_shape),
                               r_scale_.data()));
        input_data.emplace(
            "R_zp",
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, scale_shape), r_zp_.data()));

        Execute(input_data, output_data);
        CheckOutputs(y_t, yh_t, yc_t, expected_y, expected_yh, expected_yc, output_data);
    }

  private:
    LstmCase            c_{};
    std::vector<float>  x_;
    std::vector<int8_t> w_;
    std::vector<int8_t> r_;
    std::vector<float>  w_scale_;
    std::vector<float>  r_scale_;
    std::vector<int8_t> w_zp_;
    std::vector<int8_t> r_zp_;
    std::vector<float>  bias_;
    std::vector<float>  h0_;
    std::vector<float>  c0_;
};

class LstmNumericalTest : public ::testing::TestWithParam<LstmCase> {};

TEST_P(LstmNumericalTest, ForwardMatchesReference) {
    SpineLstmOpTester tester(GetParam().threads);
    tester.SetCase(GetParam());
    tester.Generate();
    tester.RunOnnxLstm(false);
}

TEST_P(LstmNumericalTest, ForwardMatchesFp16Reference) {
    SpineLstmOpTester tester(GetParam().threads);
    tester.SetCase(GetParam());
    tester.Generate();
    tester.RunOnnxLstm(true);
}

class DynamicQuantizeLstmTest : public ::testing::TestWithParam<LstmCase> {};

TEST_P(DynamicQuantizeLstmTest, ForwardMatchesDequantReference) {
    SpineLstmOpTester tester(GetParam().threads);
    tester.SetCase(GetParam());
    tester.Generate();
    tester.RunDynamicQuantizeLstm();
}

static std::vector<LstmCase> GetLstmCases() {
    return {
        { "TinyT1",    1, 2, 1, 4, 4, false, false },
        { "TinyT4",    4, 2, 1, 4, 4, false, false },
        { "BatchT2",   2, 3, 2, 8, 8, false, false },
        { "MixT1",     1, 2, 1, 6, 4, false, false },
        { "ZpT1",      1, 2, 1, 4, 4, false, true  },
        { "PerTensor", 1, 2, 1, 4, 4, true,  true  },
    };
}

static std::string LstmCaseName(const ::testing::TestParamInfo<LstmCase> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(OnnxLSTM, LstmNumericalTest, ::testing::ValuesIn(GetLstmCases()), LstmCaseName);

INSTANTIATE_TEST_SUITE_P(DynamicQuantizeLSTM,
                         DynamicQuantizeLstmTest,
                         ::testing::ValuesIn(GetLstmCases()),
                         LstmCaseName);

namespace {

void AddValueInfo(ONNX_NAMESPACE::GraphProto * graph,
                  const std::string &          name,
                  int                          elem_type,
                  const SpineDims &            dims,
                  bool                         as_input) {
    auto * info = as_input ? graph->add_input() : graph->add_output();
    info->set_name(name);
    auto * type = info->mutable_type()->mutable_tensor_type();
    type->set_elem_type(elem_type);
    auto * shape = type->mutable_shape();
    for (auto d : dims) {
        shape->add_dim()->set_dim_value(d);
    }
}

void AddInitializer(ONNX_NAMESPACE::GraphProto * graph,
                    const std::string &          name,
                    int                          elem_type,
                    const SpineDims &            dims,
                    const void *                 data,
                    size_t                       nbytes) {
    auto * init = graph->add_initializer();
    init->set_name(name);
    init->set_data_type(elem_type);
    for (auto d : dims) {
        init->add_dims(d);
    }
    init->set_raw_data(data, nbytes);
    // Keep constant weights out of graph.input so SpineGraph::IsConstantInitializer
    // treats them as true constants (ORT warns and refuses otherwise).
}

struct LstmCapOptions {
    std::string direction{ "forward" };
    int64_t     hidden_size{ 2 };
    bool        has_sequence_lens{ false };
    bool        has_peephole{ false };
    bool        w_constant{ true };
    bool        r_constant{ true };
    int         input_count{ 12 };
};

struct LstmCapGraph {
    ::spacemit::framework::SpineGraph view;
};

LstmCapGraph MakeCapabilityGraph(const ONNX_NAMESPACE::ModelProto & proto) {
    SpineGraphTestBuilder builder(proto);
    return { builder.Graph() };
}

LstmCapGraph MakeLstmCapabilityModel(const LstmCapOptions & opt) {
    ONNX_NAMESPACE::ModelProto proto;
    proto.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
    auto * onnx_opset = proto.add_opset_import();
    onnx_opset->set_domain("");
    onnx_opset->set_version(18);
    auto * ms_opset = proto.add_opset_import();
    ms_opset->set_domain("com.microsoft");
    ms_opset->set_version(1);

    auto * graph = proto.mutable_graph();
    graph->set_name("lstm_cap");

    const int64_t hidden = opt.hidden_size > 0 ? opt.hidden_size : 2;
    const int64_t gate   = hidden * 4;
    const int64_t input  = 2;

    AddValueInfo(graph, "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 1, input }, true);

    std::vector<int8_t>  w(static_cast<size_t>(input * gate), 1);
    std::vector<int8_t>  r(static_cast<size_t>(hidden * gate), 1);
    std::vector<float>   b(static_cast<size_t>(8 * hidden), 0.0f);
    std::vector<float>   h0(static_cast<size_t>(hidden), 0.0f);
    std::vector<float>   c0(static_cast<size_t>(hidden), 0.0f);
    std::vector<float>   scale(1, 0.02f);
    std::vector<int8_t>  zp(1, 0);
    std::vector<int32_t> seq(1, 1);
    std::vector<float>   p(static_cast<size_t>(3 * hidden), 0.0f);

    if (opt.w_constant) {
        AddInitializer(graph, "W", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1, input, gate }, w.data(),
                       w.size() * sizeof(int8_t));
    } else {
        AddValueInfo(graph, "W", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1, input, gate }, true);
    }
    if (opt.r_constant) {
        AddInitializer(graph, "R", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1, hidden, gate }, r.data(),
                       r.size() * sizeof(int8_t));
    } else {
        AddValueInfo(graph, "R", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1, hidden, gate }, true);
    }
    AddInitializer(graph, "B", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 8 * hidden }, b.data(),
                   b.size() * sizeof(float));
    AddInitializer(graph, "H0", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 1, hidden }, h0.data(),
                   h0.size() * sizeof(float));
    AddInitializer(graph, "C0", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 1, hidden }, c0.data(),
                   c0.size() * sizeof(float));
    AddInitializer(graph, "W_scale", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1 }, scale.data(), sizeof(float));
    AddInitializer(graph, "W_zp", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1 }, zp.data(), sizeof(int8_t));
    AddInitializer(graph, "R_scale", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1 }, scale.data(), sizeof(float));
    AddInitializer(graph, "R_zp", ONNX_NAMESPACE::TensorProto_DataType_INT8, { 1 }, zp.data(), sizeof(int8_t));
    if (opt.has_sequence_lens) {
        AddInitializer(graph, "seq_lens", ONNX_NAMESPACE::TensorProto_DataType_INT32, { 1 }, seq.data(),
                       sizeof(int32_t));
    }
    if (opt.has_peephole) {
        AddInitializer(graph, "P", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 3 * hidden }, p.data(),
                       p.size() * sizeof(float));
    }

    AddValueInfo(graph, "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 1, 1, 1, hidden }, false);

    auto * node = graph->add_node();
    node->set_name("lstm");
    node->set_op_type("DynamicQuantizeLSTM");
    node->set_domain("com.microsoft");
    const char * default_inputs[12] = { "X", "W", "R", "B", "", "H0", "C0", "", "W_scale", "W_zp", "R_scale", "R_zp" };
    const int    n_in               = std::min(opt.input_count, 12);
    for (int i = 0; i < n_in; ++i) {
        if (i == 4 && opt.has_sequence_lens) {
            node->add_input("seq_lens");
        } else if (i == 7 && opt.has_peephole) {
            node->add_input("P");
        } else {
            node->add_input(default_inputs[i]);
        }
    }
    node->add_output("Y");
    auto * hidden_attr = node->add_attribute();
    hidden_attr->set_name("hidden_size");
    hidden_attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    hidden_attr->set_i(opt.hidden_size);
    auto * dir_attr = node->add_attribute();
    dir_attr->set_name("direction");
    dir_attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
    dir_attr->set_s(opt.direction);

    return MakeCapabilityGraph(std::move(proto));
}

LstmCapGraph MakeOnnxLstmCapModel(int x_type, int weight_type) {
    ONNX_NAMESPACE::ModelProto proto;
    proto.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
    auto * onnx_opset = proto.add_opset_import();
    onnx_opset->set_domain("");
    onnx_opset->set_version(18);

    auto * graph = proto.mutable_graph();
    graph->set_name("onnx_lstm_cap");

    const int64_t hidden = 2;
    const int64_t gate   = hidden * 4;
    const int64_t input  = 2;
    const size_t  w_n    = static_cast<size_t>(input * gate);
    const size_t  r_n    = static_cast<size_t>(hidden * gate);
    const size_t  elem = weight_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
    std::vector<uint8_t> w(w_n * elem, 0);
    std::vector<uint8_t> r(r_n * elem, 0);
    std::vector<uint8_t> b(static_cast<size_t>(8 * hidden) * elem, 0);

    AddValueInfo(graph, "X", x_type, { 1, 1, input }, true);
    AddInitializer(graph, "W", weight_type, { 1, gate, input }, w.data(), w.size());
    AddInitializer(graph, "R", weight_type, { 1, gate, hidden }, r.data(), r.size());
    AddInitializer(graph, "B", weight_type, { 1, 8 * hidden }, b.data(), b.size());
    AddValueInfo(graph, "Y", x_type, { 1, 1, 1, hidden }, false);

    auto * node = graph->add_node();
    node->set_name("lstm");
    node->set_op_type("LSTM");
    node->add_input("X");
    node->add_input("W");
    node->add_input("R");
    node->add_input("B");
    node->add_output("Y");
    auto * hidden_attr = node->add_attribute();
    hidden_attr->set_name("hidden_size");
    hidden_attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    hidden_attr->set_i(hidden);
    auto * dir_attr = node->add_attribute();
    dir_attr->set_name("direction");
    dir_attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
    dir_attr->set_s("forward");

    return MakeCapabilityGraph(std::move(proto));
}

const ::spacemit::framework::SpineNode * FirstNode(const ::spacemit::framework::SpineGraph & viewer) {
    const auto & order = viewer.GetSpineNodesInTopologicalOrder();
    if (order.empty()) {
        return nullptr;
    }
    return viewer.GetSpineNode(order.front());
}

}  // namespace

TEST(DynamicQuantizeLstmCapability, AcceptsForwardConstantWeights) {
    auto                                      cap_graph = MakeLstmCapabilityModel({});
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsReverseDirection) {
    LstmCapOptions opt;
    opt.direction                                       = "reverse";
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsSequenceLens) {
    LstmCapOptions opt;
    opt.has_sequence_lens                               = true;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsPeephole) {
    LstmCapOptions opt;
    opt.has_peephole                                    = true;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsNonConstantW) {
    LstmCapOptions opt;
    opt.w_constant                                      = false;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsNonConstantR) {
    LstmCapOptions opt;
    opt.r_constant                                      = false;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmCapability, RejectsNonPositiveHiddenSize) {
    LstmCapOptions opt;
    opt.hidden_size                                     = 0;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(DynamicQuantizeLstmDecompose, ThrowsOnSequenceLens) {
    SpineOptester tester(1);
    auto *        x   = tester.MakeTensor("X", true, false);
    auto *        w   = tester.MakeTensor("W", true, false);
    auto *        r   = tester.MakeTensor("R", true, false);
    auto *        ws  = tester.MakeTensor("W_scale", true, false);
    auto *        wz  = tester.MakeTensor("W_zp", true, false);
    auto *        rs  = tester.MakeTensor("R_scale", true, false);
    auto *        rz  = tester.MakeTensor("R_zp", true, false);
    auto *        seq = tester.MakeTensor("seq_lens", true, false);
    tester.MakeNode("DynamicQuantizeLSTM", "dq", { x, w, r, nullptr, seq, nullptr, nullptr, nullptr, ws, wz, rs, rz },
                    1);
    EXPECT_THROW(::spacemit::optimizer::SpineGraphTransformer::DecomposeDynamicQuantizeLSTM(tester.GetSpineGraph()),
                 std::runtime_error);
}

TEST(DynamicQuantizeLstmDecompose, ThrowsOnMissingScale) {
    SpineOptester tester(1);
    auto *        x = tester.MakeTensor("X", true, false);
    auto *        w = tester.MakeTensor("W", true, false);
    auto *        r = tester.MakeTensor("R", true, false);
    tester.MakeNode("DynamicQuantizeLSTM", "dq", { x, w, r }, 1);
    EXPECT_THROW(::spacemit::optimizer::SpineGraphTransformer::DecomposeDynamicQuantizeLSTM(tester.GetSpineGraph()),
                 std::runtime_error);
}

TEST(DynamicQuantizeLstmCapability, RejectsFewerThanTwelveInputs) {
    LstmCapOptions opt;
    opt.input_count                                     = 8;
    auto                                      cap_graph = MakeLstmCapabilityModel(opt);
    const ::spacemit::framework::SpineGraph & viewer    = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node      = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsDynamicQuantizeLstmSupported(node, viewer));
}

TEST(LstmCapability, AcceptsFp32ConstantWeights) {
    auto cap_graph =
        MakeOnnxLstmCapModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    const ::spacemit::framework::SpineGraph & viewer = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node   = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(::spacemit::operators::IsLstmSupported(node, viewer));
}

TEST(LstmCapability, AcceptsFp16ConstantWeights) {
    auto cap_graph = MakeOnnxLstmCapModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
                                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    const ::spacemit::framework::SpineGraph & viewer = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node   = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(::spacemit::operators::IsLstmSupported(node, viewer));
}

TEST(LstmCapability, RejectsFp16XWithFp32Weights) {
    auto cap_graph =
        MakeOnnxLstmCapModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    const ::spacemit::framework::SpineGraph & viewer = cap_graph.view;
    const ::spacemit::framework::SpineNode *  node   = FirstNode(viewer);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(::spacemit::operators::IsLstmSupported(node, viewer));
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
