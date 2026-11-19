// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "test_ops.h"

#include "backend/default_legacy/impl/spine_compute_attention_impl.h"
#include "backend/default_legacy/spine_attention_head_parallel_schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

inline void SoftmaxRef(std::vector<float> & x) {
    float maxv = -std::numeric_limits<float>::infinity();
    for (float v : x) {
        maxv = std::max(maxv, v);
    }

    float sum = 0.0f;
    for (float & v : x) {
        v = std::exp(v - maxv);
        sum += v;
    }
    float inv = 1.0f / sum;
    for (float & v : x) {
        v *= inv;
    }
}

template <typename T> inline float ToFloat(T v) {
    return static_cast<float>(v);
}

template <> inline float ToFloat<float>(float v) {
    return v;
}

template <typename T> inline T FromFloat(float v) {
    return static_cast<T>(v);
}

template <> inline float FromFloat<float>(float v) {
    return v;
}

template <typename T> inline DLDataType GetDType() {
    if constexpr (std::is_same_v<T, float>) {
        return ::spacemit::core::dtype::kFloat32;
    }
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    }
    return ::spacemit::core::dtype::kUndefined;
}

template <typename T> inline DLDataType GetQuantDType() {
    if constexpr (std::is_same_v<T, int8_t>) {
        return ::spacemit::core::dtype::kInt8;
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        return ::spacemit::core::dtype::kUInt8;
    }
    return ::spacemit::core::dtype::kUndefined;
}

template <typename T> inline int64_t GetOnnxQuantDType() {
    if constexpr (std::is_same_v<T, int8_t>) {
        return ONNX_NAMESPACE::TensorProto_DataType_INT8;
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
    }
    return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
}

template <typename T> inline float DequantizeValue(T v, float scale, T zero_point) {
    return static_cast<float>(static_cast<int32_t>(v) - static_cast<int32_t>(zero_point)) * scale;
}

template <typename T> inline T QuantizeValue(float v, float scale, T zero_point) {
    const int32_t qmin = static_cast<int32_t>(std::numeric_limits<T>::min());
    const int32_t qmax = static_cast<int32_t>(std::numeric_limits<T>::max());
    const int32_t q =
        std::clamp(static_cast<int32_t>(std::nearbyintf(v / scale) + static_cast<int32_t>(zero_point)), qmin, qmax);
    return static_cast<T>(q);
}

template <typename T> inline float QuantizeDequantizeValue(float v, float scale, T zero_point) {
    return DequantizeValue(QuantizeValue(v, scale, zero_point), scale, zero_point);
}

template <typename T> inline T DefaultActivationZeroPoint() {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return static_cast<T>(128);
    }
    return static_cast<T>(0);
}

template <typename T> inline T DefaultProbabilityZeroPoint() {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return static_cast<T>(0);
    }
    return static_cast<T>(-128);
}

}  // namespace

template <typename T> class SpineAttentionOpTester : public SpineOptester {
  public:
    explicit SpineAttentionOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(int64_t B, int64_t H, int64_t S, int64_t D, float scale, int64_t qk_matmul_output_mode = 0) {
        B_ = B;
        H_ = H;
        S_ = S;
        D_ = D;

        qk_shape_ = { B_, H_, S_, D_ };

        v_shape_ = { B_, H_, D_, S_ };

        scale_                 = scale;
        qk_matmul_output_mode_ = qk_matmul_output_mode;

        q_num_heads_  = H_;
        kv_num_heads_ = H_;
    }

    void UseNonTransposedValueLayout() {
        value_transposed_layout_ = false;
        v_shape_                 = { B_, H_, S_, D_ };
    }

    void ExpectHeadParallelDispatch(bool expected = true) { expected_head_parallel_dispatch_ = expected; }

    void BuildGraph() {
        SetName("Attention_UT");

        Q_t_ = MakeTensor("Q", true, false);
        K_t_ = MakeTensor("K", true, false);
        V_t_ = MakeTensor("V", true, false);

        AddInputs(Q_t_);
        AddInputs(K_t_);
        AddInputs(V_t_);

        node_ = MakeNode("Attention", "AttentionNode", { Q_t_, K_t_, V_t_ }, /*output_count*/ 1);
        SetNodeAttributes(node_);

        Y_t_ = &(node_->Output(0));
        AddOutputs(Y_t_);
        output_name_ = Y_t_->Name();

        CreateExecutor();
    }

    void GenerateRandomInputs() {
        if constexpr (std::is_same_v<T, float>) {
            GenerateRandom(Q_, qk_shape_, -0.5f, 0.5f);
            GenerateRandom(K_, qk_shape_, -0.5f, 0.5f);
            GenerateRandom(V_, v_shape_, -0.5f, 0.5f);
        } else {
            GenerateRandom(Q_, qk_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
            GenerateRandom(K_, qk_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
            GenerateRandom(V_, v_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
        }
    }

    void ComputeRef() {
        const int64_t B = B_, H = H_, S = S_, D = D_;
        const int64_t qk_head_stride = S * D;
        const int64_t v_head_stride  = D * S;
        const float   scale          = (scale_ > 0.0f) ? scale_ : (1.0f / std::sqrt((float) D));

        const int64_t numel = ShapeSize(qk_shape_);
        if (!Y_ref_.data_) {
            Y_ref_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, numel));
        }
        Y_ref_.shape_ = qk_shape_;

        const T * Qp = Q_.data_.get();
        const T * Kp = K_.data_.get();
        const T * Vp = V_.data_.get();
        T *       Yp = Y_ref_.data_.get();

        std::vector<float> logits((size_t) S);
        std::vector<float> prob((size_t) S);

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                const int64_t qk_base = (b * H + h) * qk_head_stride;
                const int64_t v_base  = (b * H + h) * v_head_stride;

                for (int64_t i = 0; i < S; ++i) {
                    for (int64_t j = 0; j < S; ++j) {
                        float         acc = 0.0f;
                        const int64_t qi  = qk_base + i * D;
                        const int64_t kj  = qk_base + j * D;
                        for (int64_t d = 0; d < D; ++d) {
                            acc += ToFloat(Qp[(size_t) (qi + d)]) * ToFloat(Kp[(size_t) (kj + d)]);
                        }
                        logits[(size_t) j] = acc * scale;
                    }

                    prob = logits;
                    SoftmaxRef(prob);

                    const int64_t yi = qk_base + i * D;
                    for (int64_t d = 0; d < D; ++d) {
                        float out = 0.0f;
                        for (int64_t j = 0; j < S; ++j) {
                            const int64_t v_idx =
                                value_transposed_layout_ ? (v_base + d * S + j) : (v_base + j * D + d);
                            out += prob[(size_t) j] * ToFloat(Vp[(size_t) v_idx]);
                        }
                        Yp[(size_t) (yi + d)] = FromFloat<T>(out);
                    }
                }
            }
        }
    }

    void RunOnce(double atol, double rtol) {
        GenerateRandomInputs();
        ComputeRef();

        const auto    dtype    = GetDType<T>();
        const int64_t qk_numel = ShapeSize(qk_shape_);
        const int64_t v_numel  = ShapeSize(v_shape_);
        const size_t  qk_bytes = (size_t) qk_numel * ::spacemit::core::DTypeBytes(dtype);
        const size_t  v_bytes  = (size_t) v_numel * ::spacemit::core::DTypeBytes(dtype);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data["Q"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, qk_shape_), nullptr);
        input_data["Q"].SetBufferRaw((void *) Q_.data_.get(), qk_bytes);

        input_data["K"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, qk_shape_), nullptr);
        input_data["K"].SetBufferRaw((void *) K_.data_.get(), qk_bytes);

        input_data["V"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, v_shape_), nullptr);
        input_data["V"].SetBufferRaw((void *) V_.data_.get(), v_bytes);

        Execute(input_data, output_data);

        auto it = output_data.find(output_name_);
        ASSERT_TRUE(it != output_data.end()) << "Output not found: " << output_name_;

        auto &    Y_out   = it->second;
        const T * out_ptr = Y_out.GetBuffer<T>();
        const T * ref_ptr = Y_ref_.data_.get();

        const int64_t out_size = Y_out.tensor_info.ElementCount();
        const int64_t ref_size = ShapeSize(Y_ref_.shape_);

        CheckOutput<T>(out_ptr, ref_ptr, out_size, ref_size, atol, rtol);

        if (expected_head_parallel_dispatch_.has_value()) {
            auto * op = static_cast<::spacemit::operators::SpineAttentionOperator *>(node_->GetOperatorHandle());
            ASSERT_NE(op, nullptr);
            const bool uses_head_parallel = dynamic_cast<::spacemit::operators::SpineAttentionHeadParallelDispatch *>(
                                                op->GetComputeDispatch()) != nullptr;
            EXPECT_EQ(uses_head_parallel, *expected_head_parallel_dispatch_);
        }
    }

  private:
    void SetNodeAttributes(::spacemit::framework::SpineNode * node) {
        auto & attrs = node->Attributes();
        attrs["is_causal"].set_i(0);
        attrs["kv_num_heads"].set_i(kv_num_heads_);
        attrs["q_num_heads"].set_i(q_num_heads_);
        attrs["qk_matmul_output_mode"].set_i(qk_matmul_output_mode_);
        attrs["scale"].set_f(scale_);
        attrs["softcap"].set_f(0.0f);
        if (!value_transposed_layout_) {
            attrs["value_transposed_layout"].set_i(0);
        }
    }

  private:
    // graph objects
    ::spacemit::framework::SpineTensor * Q_t_{ nullptr };
    ::spacemit::framework::SpineTensor * K_t_{ nullptr };
    ::spacemit::framework::SpineTensor * V_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Y_t_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
    std::string                          output_name_;

    // case config
    int64_t   B_{ 1 }, H_{ 1 }, S_{ 1 }, D_{ 8 };
    SpineDims qk_shape_;
    SpineDims v_shape_;

    int64_t             kv_num_heads_{ 1 };
    int64_t             q_num_heads_{ 1 };
    int64_t             qk_matmul_output_mode_{ 0 };
    float               scale_{ 0.0f };
    bool                value_transposed_layout_{ true };
    std::optional<bool> expected_head_parallel_dispatch_;

    // tensors
    FloatTensor<T> Q_;
    FloatTensor<T> K_;
    FloatTensor<T> V_;
    FloatTensor<T> Y_ref_;
};

template <typename T> class SpineAttentionPacked3DOpTester : public SpineOptester {
  public:
    explicit SpineAttentionPacked3DOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(int64_t B, int64_t H, int64_t S, int64_t D, float scale) {
        SetCase(/*q_batch*/ B, /*kv_batch*/ B, /*q_heads*/ H, /*kv_heads*/ H, /*q_sequence*/ S,
                /*kv_sequence*/ S, /*qk_head_size*/ D, /*value_head_size*/ D, scale);
    }

    void SetCase(int64_t q_batch,
                 int64_t kv_batch,
                 int64_t q_heads,
                 int64_t kv_heads,
                 int64_t q_sequence,
                 int64_t kv_sequence,
                 int64_t qk_head_size,
                 int64_t value_head_size,
                 float   scale) {
        q_batch_         = q_batch;
        kv_batch_        = kv_batch;
        q_heads_         = q_heads;
        kv_heads_        = kv_heads;
        q_sequence_      = q_sequence;
        kv_sequence_     = kv_sequence;
        qk_head_size_    = qk_head_size;
        value_head_size_ = value_head_size;
        scale_           = scale;

        SetPackedShapes();
    }

    void SetBatchIndexMap(const SpineDims & batch_index_map) { batch_index_map_ = batch_index_map; }

    void UsePackedRank4Layout() {
        packed_rank4_layout_ = true;
        SetPackedShapes();
    }

    void ExpectHeadParallelDispatch(bool expected = true) { expected_head_parallel_dispatch_ = expected; }

    void BuildGraph() {
        SetName("Attention_Packed3D_UT");

        Q_t_ = MakeTensor("Q", true, false);
        K_t_ = MakeTensor("K", true, false);
        V_t_ = MakeTensor("V", true, false);

        AddInputs(Q_t_);
        AddInputs(K_t_);
        AddInputs(V_t_);

        node_ = MakeNode("Attention", "AttentionNode", { Q_t_, K_t_, V_t_ }, 1);
        SetNodeAttributes(node_);

        Y_t_ = &(node_->Output(0));
        AddOutputs(Y_t_);
        output_name_ = Y_t_->Name();

        CreateExecutor();
    }

    void GenerateRandomInputs() {
        if constexpr (std::is_same_v<T, float>) {
            GenerateRandom(Q_, q_shape_, -0.5f, 0.5f);
            GenerateRandom(K_, k_shape_, -0.5f, 0.5f);
            GenerateRandom(V_, v_shape_, -0.5f, 0.5f);
        } else {
            GenerateRandom(Q_, q_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
            GenerateRandom(K_, k_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
            GenerateRandom(V_, v_shape_, (_spe_fp16_) -0.5f, (_spe_fp16_) 0.5f);
        }
    }

    void ComputeRef() {
        ASSERT_GT(q_heads_, 0);
        ASSERT_GT(kv_heads_, 0);
        ASSERT_EQ(q_heads_ % kv_heads_, 0);
        ASSERT_TRUE(batch_index_map_.empty() || batch_index_map_.size() == static_cast<size_t>(q_batch_));
        ASSERT_TRUE(!batch_index_map_.empty() || q_batch_ == kv_batch_ || kv_batch_ == 1);

        const int64_t q_hidden      = q_heads_ * qk_head_size_;
        const int64_t k_hidden      = kv_heads_ * qk_head_size_;
        const int64_t v_hidden      = kv_heads_ * value_head_size_;
        const int64_t output_hidden = q_heads_ * value_head_size_;
        const int64_t heads_per_kv  = q_heads_ / kv_heads_;
        const float   scale         = (scale_ > 0.0f) ? scale_ : (1.0f / std::sqrt(static_cast<float>(qk_head_size_)));

        const int64_t numel = ShapeSize(output_shape_);
        if (!Y_ref_.data_) {
            Y_ref_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, numel));
        }
        Y_ref_.shape_ = output_shape_;

        const T * Qp = Q_.data_.get();
        const T * Kp = K_.data_.get();
        const T * Vp = V_.data_.get();
        T *       Yp = Y_ref_.data_.get();

        std::vector<float> logits(static_cast<size_t>(kv_sequence_));
        std::vector<float> prob(static_cast<size_t>(kv_sequence_));

        for (int64_t qb = 0; qb < q_batch_; ++qb) {
            const int64_t kb =
                batch_index_map_.empty() ? (kv_batch_ == 1 ? 0 : qb) : batch_index_map_[static_cast<size_t>(qb)];
            ASSERT_GE(kb, 0);
            ASSERT_LT(kb, kv_batch_);

            const int64_t q_batch_base      = qb * q_sequence_ * q_hidden;
            const int64_t k_batch_base      = kb * kv_sequence_ * k_hidden;
            const int64_t v_batch_base      = kb * kv_sequence_ * v_hidden;
            const int64_t output_batch_base = qb * q_sequence_ * output_hidden;
            for (int64_t qh = 0; qh < q_heads_; ++qh) {
                const int64_t kvh           = qh / heads_per_kv;
                const int64_t q_head_offset = qh * qk_head_size_;
                const int64_t k_head_offset = kvh * qk_head_size_;
                const int64_t v_head_offset = kvh * value_head_size_;
                const int64_t o_head_offset = qh * value_head_size_;
                for (int64_t i = 0; i < q_sequence_; ++i) {
                    const int64_t qi = q_batch_base + i * q_hidden + q_head_offset;
                    for (int64_t j = 0; j < kv_sequence_; ++j) {
                        const int64_t kj  = k_batch_base + j * k_hidden + k_head_offset;
                        float         acc = 0.0f;
                        for (int64_t d = 0; d < qk_head_size_; ++d) {
                            acc += ToFloat(Qp[(size_t) (qi + d)]) * ToFloat(Kp[(size_t) (kj + d)]);
                        }
                        logits[(size_t) j] = acc * scale;
                    }

                    prob = logits;
                    SoftmaxRef(prob);

                    const int64_t oi = output_batch_base + i * output_hidden + o_head_offset;
                    for (int64_t d = 0; d < value_head_size_; ++d) {
                        float out = 0.0f;
                        for (int64_t j = 0; j < kv_sequence_; ++j) {
                            const int64_t v_idx = v_batch_base + j * v_hidden + v_head_offset + d;
                            out += prob[(size_t) j] * ToFloat(Vp[(size_t) v_idx]);
                        }
                        Yp[(size_t) (oi + d)] = FromFloat<T>(out);
                    }
                }
            }
        }
    }

    void RunOnce(double atol, double rtol) {
        GenerateRandomInputs();
        ComputeRef();

        const auto   dtype         = GetDType<T>();
        const size_t element_bytes = ::spacemit::core::DTypeBytes(dtype);
        const size_t q_bytes       = static_cast<size_t>(ShapeSize(q_shape_)) * element_bytes;
        const size_t k_bytes       = static_cast<size_t>(ShapeSize(k_shape_)) * element_bytes;
        const size_t v_bytes       = static_cast<size_t>(ShapeSize(v_shape_)) * element_bytes;

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data["Q"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, q_shape_), nullptr);
        input_data["Q"].SetBufferRaw((void *) Q_.data_.get(), q_bytes);

        input_data["K"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, k_shape_), nullptr);
        input_data["K"].SetBufferRaw((void *) K_.data_.get(), k_bytes);

        input_data["V"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, v_shape_), nullptr);
        input_data["V"].SetBufferRaw((void *) V_.data_.get(), v_bytes);

        Execute(input_data, output_data);

        auto it = output_data.find(output_name_);
        ASSERT_TRUE(it != output_data.end()) << "Output not found: " << output_name_;

        auto &    Y_out   = it->second;
        const T * out_ptr = Y_out.GetBuffer<T>();
        const T * ref_ptr = Y_ref_.data_.get();

        EXPECT_EQ(Y_out.tensor_info.shape, output_shape_);
        CheckOutput<T>(out_ptr, ref_ptr, Y_out.tensor_info.ElementCount(), ShapeSize(Y_ref_.shape_), atol, rtol);

        if (expected_head_parallel_dispatch_.has_value()) {
            auto * op = static_cast<::spacemit::operators::SpineAttentionOperator *>(node_->GetOperatorHandle());
            ASSERT_NE(op, nullptr);
            const bool uses_head_parallel = dynamic_cast<::spacemit::operators::SpineAttentionHeadParallelDispatch *>(
                                                op->GetComputeDispatch()) != nullptr;
            EXPECT_EQ(uses_head_parallel, *expected_head_parallel_dispatch_);
        }
    }

  private:
    void SetPackedShapes() {
        if (packed_rank4_layout_) {
            q_shape_      = { q_batch_, q_sequence_, q_heads_, qk_head_size_ };
            k_shape_      = { kv_batch_, kv_sequence_, kv_heads_, qk_head_size_ };
            v_shape_      = { kv_batch_, kv_sequence_, kv_heads_, value_head_size_ };
            output_shape_ = { q_batch_, q_sequence_, q_heads_, value_head_size_ };
        } else {
            q_shape_      = { q_batch_, q_sequence_, q_heads_ * qk_head_size_ };
            k_shape_      = { kv_batch_, kv_sequence_, kv_heads_ * qk_head_size_ };
            v_shape_      = { kv_batch_, kv_sequence_, kv_heads_ * value_head_size_ };
            output_shape_ = { q_batch_, q_sequence_, q_heads_ * value_head_size_ };
        }
    }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) {
        auto & attrs = node->Attributes();
        attrs["is_causal"].set_i(0);
        attrs["kv_num_heads"].set_i(kv_heads_);
        attrs["q_num_heads"].set_i(q_heads_);
        attrs["qk_matmul_output_mode"].set_i(0);
        attrs["scale"].set_f(scale_);
        attrs["softcap"].set_f(0.0f);
        if (packed_rank4_layout_) {
            attrs["packed_qkv_layout"].set_i(1);
        }
        if (!batch_index_map_.empty()) {
            node->AddAttribute("batch_index_map", batch_index_map_);
        }
    }

  private:
    ::spacemit::framework::SpineTensor * Q_t_{ nullptr };
    ::spacemit::framework::SpineTensor * K_t_{ nullptr };
    ::spacemit::framework::SpineTensor * V_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Y_t_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
    std::string                          output_name_;

    int64_t q_batch_{ 1 };
    int64_t kv_batch_{ 1 };
    int64_t q_heads_{ 1 };
    int64_t kv_heads_{ 1 };
    int64_t q_sequence_{ 1 };
    int64_t kv_sequence_{ 1 };
    int64_t qk_head_size_{ 8 };
    int64_t value_head_size_{ 8 };

    SpineDims           q_shape_;
    SpineDims           k_shape_;
    SpineDims           v_shape_;
    SpineDims           output_shape_;
    SpineDims           batch_index_map_;
    float               scale_{ 0.0f };
    bool                packed_rank4_layout_{ false };
    std::optional<bool> expected_head_parallel_dispatch_;

    FloatTensor<T> Q_;
    FloatTensor<T> K_;
    FloatTensor<T> V_;
    FloatTensor<T> Y_ref_;
};

template <typename T> class SpineQuantizedAttentionOpTester : public SpineOptester {
  public:
    explicit SpineQuantizedAttentionOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(int64_t B, int64_t H, int64_t S, int64_t D, float scale) {
        B_ = B;
        H_ = H;
        S_ = S;
        D_ = D;

        qk_shape_ = { B_, H_, S_, D_ };
        v_shape_  = { B_, H_, D_, S_ };

        scale_        = scale;
        q_num_heads_  = H_;
        kv_num_heads_ = H_;
    }

    void BuildGraph() {
        SetName("Attention_QDQ_UT");

        Q_t_ = MakeTensor("Q", true, false);
        K_t_ = MakeTensor("K", true, false);
        V_t_ = MakeTensor("V", true, false);
        AddInputs(Q_t_);
        AddInputs(K_t_);
        AddInputs(V_t_);

        auto * q_scale_t = MakeTensor("Q_scale", true, false);
        auto * q_zp_t    = MakeTensor("Q_zp", true, false);
        auto * k_scale_t = MakeTensor("K_scale", true, false);
        auto * k_zp_t    = MakeTensor("K_zp", true, false);
        auto * v_scale_t = MakeTensor("V_scale", true, false);
        auto * v_zp_t    = MakeTensor("V_zp", true, false);
        auto * y_scale_t = MakeTensor("Y_scale", true, false);
        auto * y_zp_t    = MakeTensor("Y_zp", true, false);

        AddlInitializers(q_scale_t);
        AddlInitializers(q_zp_t);
        AddlInitializers(k_scale_t);
        AddlInitializers(k_zp_t);
        AddlInitializers(v_scale_t);
        AddlInitializers(v_zp_t);
        AddlInitializers(y_scale_t);
        AddlInitializers(y_zp_t);

        q_scale_name_ = q_scale_t->Name();
        q_zp_name_    = q_zp_t->Name();
        k_scale_name_ = k_scale_t->Name();
        k_zp_name_    = k_zp_t->Name();
        v_scale_name_ = v_scale_t->Name();
        v_zp_name_    = v_zp_t->Name();
        y_scale_name_ = y_scale_t->Name();
        y_zp_name_    = y_zp_t->Name();

        auto * q_dq = MakeNode("DequantizeLinear", "Q_DQ", { Q_t_, q_scale_t, q_zp_t }, 1);
        auto * k_dq = MakeNode("DequantizeLinear", "K_DQ", { K_t_, k_scale_t, k_zp_t }, 1);
        auto * v_dq = MakeNode("DequantizeLinear", "V_DQ", { V_t_, v_scale_t, v_zp_t }, 1);

        node_ = MakeNode("Attention", "AttentionNode", { &q_dq->Output(0), &k_dq->Output(0), &v_dq->Output(0) }, 1);
        SetNodeAttributes(node_);

        auto & attn_out = node_->Output(0);
        auto * y_q      = MakeNode("QuantizeLinear", "Y_Q", { &attn_out, y_scale_t, y_zp_t }, 1);
        Y_t_            = &(y_q->Output(0));
        AddOutputs(Y_t_);
        output_name_ = Y_t_->Name();

        CreateExecutor();
    }

    void GenerateRandomInputs() {
        constexpr int32_t kHalfRange = 48;
        const int32_t     q_min      = std::max(static_cast<int32_t>(std::numeric_limits<T>::min()),
                                                static_cast<int32_t>(q_zero_point_) - kHalfRange);
        const int32_t     q_max      = std::min(static_cast<int32_t>(std::numeric_limits<T>::max()),
                                                static_cast<int32_t>(q_zero_point_) + kHalfRange);
        const int32_t     k_min      = std::max(static_cast<int32_t>(std::numeric_limits<T>::min()),
                                                static_cast<int32_t>(k_zero_point_) - kHalfRange);
        const int32_t     k_max      = std::min(static_cast<int32_t>(std::numeric_limits<T>::max()),
                                                static_cast<int32_t>(k_zero_point_) + kHalfRange);
        const int32_t     v_min      = std::max(static_cast<int32_t>(std::numeric_limits<T>::min()),
                                                static_cast<int32_t>(v_zero_point_) - kHalfRange);
        const int32_t     v_max      = std::min(static_cast<int32_t>(std::numeric_limits<T>::max()),
                                                static_cast<int32_t>(v_zero_point_) + kHalfRange);

        GenerateRandom(Q_, qk_shape_, 1, q_scale_, q_zero_point_, q_min, q_max);
        GenerateRandom(K_, qk_shape_, 1, k_scale_, k_zero_point_, k_min, k_max);
        GenerateRandom(V_, v_shape_, 1, v_scale_, v_zero_point_, v_min, v_max);
    }

    void ComputeRef() {
        const int64_t B = B_, H = H_, S = S_, D = D_;
        const float   scale          = (scale_ > 0.0f) ? scale_ : (1.0f / std::sqrt((float) D));
        const int64_t qk_head_stride = S * D;
        const int64_t v_head_stride  = D * S;
        const int64_t numel          = ShapeSize(qk_shape_);

        if (!Y_ref_.data_) {
            Y_ref_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, numel));
        }
        Y_ref_.shape_ = qk_shape_;

        std::vector<float> logits((size_t) S);

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                const int64_t qk_base = (b * H + h) * qk_head_stride;
                const int64_t v_base  = (b * H + h) * v_head_stride;

                for (int64_t i = 0; i < S; ++i) {
                    for (int64_t j = 0; j < S; ++j) {
                        float         acc = 0.0f;
                        const int64_t qi  = qk_base + i * D;
                        const int64_t kj  = qk_base + j * D;
                        for (int64_t d = 0; d < D; ++d) {
                            const float qv = DequantizeValue(Q_.data_.get()[qi + d], q_scale_, q_zero_point_);
                            const float kv = DequantizeValue(K_.data_.get()[kj + d], k_scale_, k_zero_point_);
                            acc += qv * kv;
                        }
                        logits[(size_t) j] = QuantizeDequantizeValue(acc * scale, internal_qk_scale_, internal_qk_zp_);
                    }

                    SoftmaxRef(logits);
                    for (float & p : logits) {
                        p = QuantizeDequantizeValue(p, internal_prob_scale_, internal_prob_zp_);
                    }

                    const int64_t yi = qk_base + i * D;
                    for (int64_t d = 0; d < D; ++d) {
                        float out = 0.0f;
                        for (int64_t j = 0; j < S; ++j) {
                            const int64_t v_idx = v_base + d * S + j;
                            const float   vv    = DequantizeValue(V_.data_.get()[v_idx], v_scale_, v_zero_point_);
                            out += logits[(size_t) j] * vv;
                        }
                        Y_ref_.data_.get()[yi + d] = QuantizeValue(out, y_scale_, y_zero_point_);
                    }
                }
            }
        }
    }

    void RunOnce() {
        GenerateRandomInputs();
        ComputeRef();

        const auto q_dtype = GetQuantDType<T>();

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data["Q"] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, qk_shape_), Q_.data_.get());
        input_data["K"] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, qk_shape_), K_.data_.get());
        input_data["V"] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, v_shape_), V_.data_.get());

        input_data[q_scale_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &q_scale_);
        input_data[q_zp_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, { 1 }), &q_zero_point_);
        input_data[k_scale_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &k_scale_);
        input_data[k_zp_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, { 1 }), &k_zero_point_);
        input_data[v_scale_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &v_scale_);
        input_data[v_zp_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, { 1 }), &v_zero_point_);
        input_data[y_scale_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &y_scale_);
        input_data[y_zp_name_] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(q_dtype, { 1 }), &y_zero_point_);

        Execute(input_data, output_data);

        auto it = output_data.find(output_name_);
        ASSERT_TRUE(it != output_data.end()) << "Output not found: " << output_name_;

        auto & out = it->second;
        CheckOutput<T>(out.GetBuffer<T>(), Y_ref_.data_.get(), out.tensor_info.ElementCount(), ShapeSize(Y_ref_.shape_),
                       1, 0);
    }

  private:
    void SetNodeAttributes(::spacemit::framework::SpineNode * node) {
        auto & attrs = node->Attributes();
        attrs["is_causal"].set_i(0);
        attrs["kv_num_heads"].set_i(kv_num_heads_);
        attrs["q_num_heads"].set_i(q_num_heads_);
        attrs["qk_matmul_output_mode"].set_i(0);
        attrs["scale"].set_f(scale_);
        attrs["softcap"].set_f(0.0f);
        attrs["has_internal_qk_qdq"].set_i(1);
        attrs["internal_qk_scale"].set_f(internal_qk_scale_);
        attrs["internal_qk_zero_point"].set_i(static_cast<int64_t>(internal_qk_zp_));
        attrs["internal_qk_dtype"].set_i(GetOnnxQuantDType<T>());
        attrs["has_internal_prob_qdq"].set_i(1);
        attrs["internal_prob_scale"].set_f(internal_prob_scale_);
        attrs["internal_prob_zero_point"].set_i(static_cast<int64_t>(internal_prob_zp_));
        attrs["internal_prob_dtype"].set_i(GetOnnxQuantDType<T>());
    }

  private:
    ::spacemit::framework::SpineTensor * Q_t_{ nullptr };
    ::spacemit::framework::SpineTensor * K_t_{ nullptr };
    ::spacemit::framework::SpineTensor * V_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Y_t_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
    std::string                          output_name_;

    std::string q_scale_name_;
    std::string q_zp_name_;
    std::string k_scale_name_;
    std::string k_zp_name_;
    std::string v_scale_name_;
    std::string v_zp_name_;
    std::string y_scale_name_;
    std::string y_zp_name_;

    int64_t   B_{ 1 }, H_{ 1 }, S_{ 1 }, D_{ 8 };
    SpineDims qk_shape_;
    SpineDims v_shape_;

    int64_t kv_num_heads_{ 1 };
    int64_t q_num_heads_{ 1 };
    float   scale_{ 0.0f };

    float q_scale_{ 1.0f / 32.0f };
    float k_scale_{ 1.0f / 32.0f };
    float v_scale_{ 1.0f / 32.0f };
    float y_scale_{ 1.0f / 32.0f };
    T     q_zero_point_{ DefaultActivationZeroPoint<T>() };
    T     k_zero_point_{ DefaultActivationZeroPoint<T>() };
    T     v_zero_point_{ DefaultActivationZeroPoint<T>() };
    T     y_zero_point_{ DefaultActivationZeroPoint<T>() };

    float internal_qk_scale_{ 1.0f / 32.0f };
    float internal_prob_scale_{ 1.0f / 255.0f };
    T     internal_qk_zp_{ DefaultActivationZeroPoint<T>() };
    T     internal_prob_zp_{ DefaultProbabilityZeroPoint<T>() };

    QuantizedTensor<T> Q_;
    QuantizedTensor<T> K_;
    QuantizedTensor<T> V_;
    QuantizedTensor<T> Y_ref_;
};

// (B, H, S, D, T, scale_mode)
using AttentionParam = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int>;

static std::vector<AttentionParam> GenerateAttentionTestCases() {
    std::vector<AttentionParam> cases;

    const std::vector<int64_t> B_RANGE = { 1, 2, 3 };
    const std::vector<int64_t> H_RANGE = { 1, 2, 4, 8 };
    const std::vector<int64_t> S_RANGE = { 1, 4, 8, 16, 32 };
    const std::vector<int64_t> D_RANGE = { 8, 16, 32, 64 };
    const std::vector<int64_t> T_RANGE = { 1, 4 };

    for (auto B : B_RANGE) {
        for (auto H : H_RANGE) {
            for (auto S : S_RANGE) {
                for (auto D : D_RANGE) {
                    for (auto T : T_RANGE) {
                        for (int scale_mode : { 0, 1 }) {
                            cases.emplace_back(B, H, S, D, T, scale_mode);
                        }
                    }
                }
            }
        }
    }
    return cases;
}

static std::string GenerateAttentionTestCasesName(const ::testing::TestParamInfo<AttentionParam> & info) {
    auto B  = std::get<0>(info.param);
    auto H  = std::get<1>(info.param);
    auto S  = std::get<2>(info.param);
    auto D  = std::get<3>(info.param);
    auto T  = std::get<4>(info.param);
    auto sm = std::get<5>(info.param);

    return "B" + std::to_string(B) + "_H" + std::to_string(H) + "_S" + std::to_string(S) + "_D" + std::to_string(D) +
           "_T" + std::to_string(T) + "_SM" + std::to_string(sm);
}

using QuantAttentionParam = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int>;

static std::vector<QuantAttentionParam> GenerateQuantizedAttentionTestCases() {
    return {
        { 1, 1, 1,  8,  1, 0 },
        { 1, 1, 4,  8,  1, 0 },
        { 1, 2, 8,  8,  1, 1 },
        { 1, 2, 8,  16, 4, 0 },
        { 2, 2, 4,  8,  4, 0 },
        { 2, 4, 8,  16, 4, 1 },
        { 2, 1, 16, 16, 1, 0 },
        { 1, 3, 7,  24, 4, 1 },
        { 1, 1, 32, 8,  1, 1 },
        { 1, 4, 16, 8,  4, 0 },
        { 1, 2, 16, 32, 4, 1 },
        { 2, 2, 8,  32, 1, 0 },
        { 3, 1, 4,  16, 4, 1 },
        { 3, 2, 8,  24, 4, 0 },
        { 1, 8, 4,  8,  4, 0 },
        { 2, 3, 7,  32, 1, 1 },
    };
}

static std::string GenerateQuantizedAttentionTestCasesName(const ::testing::TestParamInfo<QuantAttentionParam> & info) {
    auto B = std::get<0>(info.param);
    auto H = std::get<1>(info.param);
    auto S = std::get<2>(info.param);
    auto D = std::get<3>(info.param);
    auto T = std::get<4>(info.param);
    auto M = std::get<5>(info.param);

    return "B" + std::to_string(B) + "_H" + std::to_string(H) + "_S" + std::to_string(S) + "_D" + std::to_string(D) +
           "_T" + std::to_string(T) + "_SM" + std::to_string(M);
}

template <typename T> class AttentionTestSuite : public ::testing::TestWithParam<AttentionParam> {
  protected:
    void SetUp() override {
        int64_t B, H, S, D, Tn;
        int     scale_mode;
        std::tie(B, H, S, D, Tn, scale_mode) = GetParam();

        SpineAttentionOpTester<T> test((int) Tn);

        const float scale = (scale_mode == 0) ? 0.0f : 0.125f;

        test.SetCase(B, H, S, D, scale, /*qk_matmul_output_mode*/ 0);
        test.BuildGraph();

        for (int i = 0; i < 2; ++i) {
            if constexpr (std::is_same_v<T, float>) {
                test.RunOnce(/*atol*/ 1e-4, /*rtol*/ 1e-3);
            } else {
                test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
            }
        }
    }
};

using FLOAT_F32 = AttentionTestSuite<float>;
using FLOAT_F16 = AttentionTestSuite<_spe_fp16_>;

TEST_P(FLOAT_F32, _) {}

TEST_P(FLOAT_F16, _) {}

INSTANTIATE_TEST_SUITE_P(AttentionTest,
                         FLOAT_F32,
                         ::testing::ValuesIn(GenerateAttentionTestCases()),
                         GenerateAttentionTestCasesName);

INSTANTIATE_TEST_SUITE_P(AttentionTest,
                         FLOAT_F16,
                         ::testing::ValuesIn(GenerateAttentionTestCases()),
                         GenerateAttentionTestCasesName);

using Packed3DAttentionParam = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int>;

static std::vector<Packed3DAttentionParam> GeneratePacked3DAttentionTestCases() {
    return {
        { 1, 4, 8,  16, 1, 0 },
        { 1, 4, 16, 32, 4, 1 },
        { 2, 4, 8,  64, 1, 0 },
        { 2, 4, 16, 64, 4, 1 },
    };
}

static std::string GeneratePacked3DAttentionTestCasesName(
    const ::testing::TestParamInfo<Packed3DAttentionParam> & info) {
    auto B  = std::get<0>(info.param);
    auto H  = std::get<1>(info.param);
    auto S  = std::get<2>(info.param);
    auto D  = std::get<3>(info.param);
    auto T  = std::get<4>(info.param);
    auto sm = std::get<5>(info.param);

    return "B" + std::to_string(B) + "_H" + std::to_string(H) + "_S" + std::to_string(S) + "_D" + std::to_string(D) +
           "_T" + std::to_string(T) + "_SM" + std::to_string(sm);
}

template <typename T> class Packed3DAttentionTestSuite : public ::testing::TestWithParam<Packed3DAttentionParam> {
  protected:
    void SetUp() override {
        int64_t B, H, S, D, Tn;
        int     scale_mode;
        std::tie(B, H, S, D, Tn, scale_mode) = GetParam();

        SpineAttentionPacked3DOpTester<T> test((int) Tn);
        const float                       scale = (scale_mode == 0) ? 0.0f : 0.125f;
        test.SetCase(B, H, S, D, scale);
        test.BuildGraph();

        for (int i = 0; i < 2; ++i) {
            if constexpr (std::is_same_v<T, float>) {
                test.RunOnce(/*atol*/ 1e-4, /*rtol*/ 1e-3);
            } else {
                test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
            }
        }
    }
};

using PACKED3D_F32 = Packed3DAttentionTestSuite<float>;
using PACKED3D_F16 = Packed3DAttentionTestSuite<_spe_fp16_>;

TEST_P(PACKED3D_F32, _) {}

TEST_P(PACKED3D_F16, _) {}

INSTANTIATE_TEST_SUITE_P(AttentionPacked3DTest,
                         PACKED3D_F32,
                         ::testing::ValuesIn(GeneratePacked3DAttentionTestCases()),
                         GeneratePacked3DAttentionTestCasesName);

INSTANTIATE_TEST_SUITE_P(AttentionPacked3DTest,
                         PACKED3D_F16,
                         ::testing::ValuesIn(GeneratePacked3DAttentionTestCases()),
                         GeneratePacked3DAttentionTestCasesName);

template <typename T> void RunAttentionPacked3DModelSpecCase() {
    SpineAttentionPacked3DOpTester<T> test(/*threads*/ 1);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 512, /*D*/ 64, /*scale*/ 0.0f);
    test.BuildGraph();

    for (int i = 0; i < 2; ++i) {
        if constexpr (std::is_same_v<T, float>) {
            test.RunOnce(/*atol*/ 1e-4, /*rtol*/ 1e-3);
        } else {
            test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
        }
    }
}

TEST(AttentionPacked3DModelSpecTest, F32_B2_H4_S512_D64) {
    RunAttentionPacked3DModelSpecCase<float>();
}

TEST(AttentionPacked3DModelSpecTest, F16_B2_H4_S512_D64) {
    RunAttentionPacked3DModelSpecCase<_spe_fp16_>();
}

void RunAttentionPacked3DHeadParallelCase(int               threads,
                                          int64_t           batch,
                                          int64_t           heads,
                                          const SpineDims & batch_index_map      = {},
                                          bool              packed_rank4_layout  = false,
                                          float             scale                = 0.125f,
                                          bool              expect_head_parallel = true) {
    SpineAttentionPacked3DOpTester<_spe_fp16_> test(threads);
    // S=128 keeps the automatic tiling and dispatch test substantially shorter
    // than the S=512 end-to-end model workload.
    test.SetCase(batch, heads, /*S*/ 128, /*D*/ 64, scale);
    if (packed_rank4_layout) {
        test.UsePackedRank4Layout();
    }
    test.SetBatchIndexMap(batch_index_map);
    test.ExpectHeadParallelDispatch(expect_head_parallel);
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

void RunAttentionGeneralizedHeadParallelCase(int               threads,
                                             int64_t           q_batch,
                                             int64_t           kv_batch,
                                             int64_t           q_heads,
                                             int64_t           kv_heads,
                                             int64_t           q_sequence,
                                             int64_t           kv_sequence,
                                             int64_t           qk_head_size,
                                             int64_t           value_head_size,
                                             const SpineDims & batch_index_map     = {},
                                             bool              packed_rank4_layout = true,
                                             float             scale               = 1.0f) {
    SpineAttentionPacked3DOpTester<_spe_fp16_> test(threads);
    test.SetCase(q_batch, kv_batch, q_heads, kv_heads, q_sequence, kv_sequence, qk_head_size, value_head_size, scale);
    if (packed_rank4_layout) {
        test.UsePackedRank4Layout();
    }
    test.SetBatchIndexMap(batch_index_map);
    test.ExpectHeadParallelDispatch();
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionPacked3DHeadParallelSelfTest, F16_B2_H4_S128_D64_T1) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 1, /*batch*/ 2, /*heads*/ 4);
}

TEST(AttentionPacked3DHeadParallelSelfTest, F16_B2_H4_S128_D64_T2) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 2, /*batch*/ 2, /*heads*/ 4);
}

TEST(AttentionPacked3DHeadParallelSelfTest, F16_B2_H4_S128_D64_T4) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 4, /*batch*/ 2, /*heads*/ 4);
}

TEST(AttentionPacked3DHeadParallelSelfTest, F16_B2_H4_S128_D64_T8) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 2, /*heads*/ 4);
}

TEST(AttentionPacked3DHeadParallelAutomaticDispatchTest, F16_B2_H4_S128_D64_T8) {
    SpineAttentionPacked3DOpTester<_spe_fp16_> test(/*threads*/ 8);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 128, /*D*/ 64, /*scale*/ 0.125f);
    test.ExpectHeadParallelDispatch();
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionAutomaticDispatchFallbackTest, F32_B2_H4_S128_D64_T8) {
    SpineAttentionPacked3DOpTester<float> test(/*threads*/ 8);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 128, /*D*/ 64, /*scale*/ 0.125f);
    test.ExpectHeadParallelDispatch(false);
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionPacked3DHeadParallelCrossTest, F16_B2_H4_S128_D64_T1_Map10) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 1, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ { 1, 0 });
}

TEST(AttentionPacked3DHeadParallelCrossTest, F16_B2_H4_S128_D64_T2_Map10) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 2, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ { 1, 0 });
}

TEST(AttentionPacked3DHeadParallelCrossTest, F16_B2_H4_S128_D64_T4_Map10) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 4, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ { 1, 0 });
}

TEST(AttentionPacked3DHeadParallelCrossTest, F16_B2_H4_S128_D64_T8_Map10) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ { 1, 0 });
}

TEST(AttentionPackedRank4HeadParallelSelfTest, F16_B2_S128_H4_D64_T8) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ {},
                                         /*packed_rank4_layout*/ true, /*scale*/ 1.0f);
}

TEST(AttentionPackedRank4HeadParallelCrossTest, F16_B2_S128_H4_D64_T8_Map10) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 2, /*heads*/ 4, /*batch_index_map*/ { 1, 0 },
                                         /*packed_rank4_layout*/ true, /*scale*/ 1.0f);
}

TEST(AttentionRank4BHDSHeadParallelTest, F16_B2_H4_S65_D70_T8) {
    SpineAttentionOpTester<_spe_fp16_> test(/*threads*/ 8);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 65, /*D*/ 70, /*scale*/ 1.0f);
    test.ExpectHeadParallelDispatch();
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionRank4BHSDHeadParallelTest, F16_B2_H4_S65_D70_T8) {
    SpineAttentionOpTester<_spe_fp16_> test(/*threads*/ 8);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 65, /*D*/ 70, /*scale*/ 1.0f);
    test.UseNonTransposedValueLayout();
    test.ExpectHeadParallelDispatch();
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionRank4BHSDHeadParallelTest, F16_B2_H4_S64_D64_T8_ExplicitLayout) {
    SpineAttentionOpTester<_spe_fp16_> test(/*threads*/ 8);
    test.SetCase(/*B*/ 2, /*H*/ 4, /*S*/ 64, /*D*/ 64, /*scale*/ 1.0f);
    test.UseNonTransposedValueLayout();
    test.ExpectHeadParallelDispatch();
    test.BuildGraph();
    test.RunOnce(/*atol*/ 5e-2, /*rtol*/ 5e-2);
}

TEST(AttentionPacked3DHeadParallelGQATest, F16_B1_Hq8_Hkv2_S64_D64_T1) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 1, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 2, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ false);
}

TEST(AttentionPacked3DHeadParallelGQATest, F16_B1_Hq8_Hkv2_S64_D64_T4) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 4, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 2, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ false);
}

TEST(AttentionPacked3DHeadParallelGQATest, F16_B1_Hq8_Hkv2_S64_D64_T8) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 2, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ false);
}

TEST(AttentionPackedRank4HeadParallelMQATest, F16_B1_Hq8_Hkv1_S64_D64_T1) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 1, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 1, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64);
}

TEST(AttentionPackedRank4HeadParallelMQATest, F16_B1_Hq8_Hkv1_S64_D64_T4) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 4, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 1, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64);
}

TEST(AttentionPackedRank4HeadParallelMQATest, F16_B1_Hq8_Hkv1_S64_D64_T8) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 1, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64);
}

TEST(AttentionPackedRank4HeadParallelBatchShareTest, F16_Bq8_Bkv1_Hq1_Hkv1_S64_Dq32_Dv48_T8) {
    // Empty map with Bkv=1 is the standard implicit KV-batch broadcast.
    // Eight independent Q batches intentionally replicate the same packed K/V
    // across workers and must still fill all eight threads.
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 8, /*kv_batch*/ 1, /*q_heads*/ 1,
                                            /*kv_heads*/ 1, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 32, /*value_head_size*/ 48);
}

TEST(AttentionPackedRank4HeadParallelBatchMapTest, F16_Bq3_Bkv2_Hq4_Hkv2_S64_Dq32_Dv48_T8_Map101) {
    // Covers a non-identity Q-batch -> KV-batch mapping, including reuse of
    // KV batch 1 by two different Q batches.
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 3, /*kv_batch*/ 2, /*q_heads*/ 4,
                                            /*kv_heads*/ 2, /*q_sequence*/ 64, /*kv_sequence*/ 64,
                                            /*qk_head_size*/ 32, /*value_head_size*/ 48,
                                            /*batch_index_map*/ { 1, 0, 1 });
}

TEST(AttentionPackedRank4HeadParallelRouteCompositionTest, F16_Bq3_Bkv2_Hq6_Hkv2_Sq129_Skv73_T4_Map101) {
    // Combines batch routing, grouped Q heads, unequal Q/KV sequence lengths,
    // independent tails, and remainder row splitting in one route-driven case.
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 4, /*q_batch*/ 3, /*kv_batch*/ 2, /*q_heads*/ 6,
                                            /*kv_heads*/ 2, /*q_sequence*/ 129, /*kv_sequence*/ 73,
                                            /*qk_head_size*/ 70, /*value_head_size*/ 46,
                                            /*batch_index_map*/ { 1, 0, 1 }, /*packed_rank4_layout*/ true,
                                            /*scale*/ 1.0f);
}

TEST(AttentionPackedRank4HeadParallelCrossSequenceTest, F16_B2_Hq4_Hkv2_Sq33_Skv65_Dq32_Dv48_T8_Map10) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 2, /*kv_batch*/ 2, /*q_heads*/ 4,
                                            /*kv_heads*/ 2, /*q_sequence*/ 33, /*kv_sequence*/ 65,
                                            /*qk_head_size*/ 32, /*value_head_size*/ 48,
                                            /*batch_index_map*/ { 1, 0 });
}

TEST(AttentionPackedRank4HeadParallelTailTest, F16_B1_Hq8_Hkv2_Sq65_Skv73_Dq70_Dv46_T8) {
    // Exercises every relevant tail independently: Q rows/m_tile/mb (65),
    // QK N/nb and PV K/kb (73), QK K/kb (70), and PV N/nb (46).
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 8,
                                            /*kv_heads*/ 2, /*q_sequence*/ 65, /*kv_sequence*/ 73,
                                            /*qk_head_size*/ 70, /*value_head_size*/ 46);
}

TEST(AttentionPacked3DHeadParallelAutomaticRowSplitTest, F16_B1_H4_S128_D64_T8_UsesAllWorkers) {
    const ::spacemit::operators::HeadParallelAttentionProblem problem{
        /*q_batch*/ 1,
        /*kv_batch*/ 1,
        /*q_heads*/ 4,
        /*kv_heads*/ 4,
        /*q_sequence*/ 128,
        /*kv_sequence*/ 128,
        /*qk_head_size*/ 64,
        /*value_head_size*/ 64,
        /*q_hidden_size*/ 256,
        /*k_hidden_size*/ 256,
        /*v_hidden_size*/ 256,
        /*output_hidden_size*/ 256,
        /*thread_count*/ 8,
        /*max_tensor_element_bytes*/ 2,
    };
    ASSERT_TRUE(::spacemit::operators::CanRunHeadParallelAttentionProblem(problem));
    ::spacemit::operators::AttentionKVRoute route;
    ASSERT_TRUE(::spacemit::operators::TryBuildStandardAttentionKVRoute(problem.q_batch, problem.kv_batch,
                                                                        problem.q_heads, problem.kv_heads, {}, route));
    ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelAttention(problem, route));
    ::spacemit::operators::HeadParallelAttentionKernelConfig config;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ::spacemit::operators::HeadParallelAttentionScratchPlan plan;
    ASSERT_TRUE(::spacemit::operators::TrySelectHeadParallelAttentionTilingPlan(config, problem,
                                                                                /*capacity_bytes*/ 384 * 1024, plan));
    EXPECT_EQ(plan.m_tile, 64);
    ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelQRowSplit(problem, plan.m_tile));
    EXPECT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, plan.m_tile),
              problem.thread_count);

    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 1, /*heads*/ 4);
}

TEST(AttentionPacked3DHeadParallelAutomaticRowSplitTest, F16_B1_H2_S128_D64_T8_UsesAllWorkers) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 1, /*heads*/ 2);
}

TEST(AttentionPackedRank4HeadParallelRowSplitTest, F16_B1_Hq4_Hkv1_Sq129_Skv129_D64_T8) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 4,
                                            /*kv_heads*/ 1, /*q_sequence*/ 129, /*kv_sequence*/ 129,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ true, /*scale*/ 1.0f);
}

TEST(AttentionPacked3DHeadParallelHybridRowSplitTest, F16_B1_H10_S128_D64_T8) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 1, /*heads*/ 10, /*batch_index_map*/ {},
                                         /*packed_rank4_layout*/ false, /*scale*/ 1.0f,
                                         /*expect_head_parallel*/ true);
}

TEST(AttentionPackedRank4HeadParallelHybridRowSplitTest, F16_B1_Hq12_Hkv3_Sq129_Skv129_D64_T8) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 12,
                                            /*kv_heads*/ 3, /*q_sequence*/ 129, /*kv_sequence*/ 129,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ true, /*scale*/ 1.0f);
}

TEST(AttentionPackedRank4HeadParallelHybridRowSplitTest, F16_B1_Hq10_Hkv1_Sq129_Skv129_D64_T8) {
    RunAttentionGeneralizedHeadParallelCase(/*threads*/ 8, /*q_batch*/ 1, /*kv_batch*/ 1, /*q_heads*/ 10,
                                            /*kv_heads*/ 1, /*q_sequence*/ 129, /*kv_sequence*/ 129,
                                            /*qk_head_size*/ 64, /*value_head_size*/ 64,
                                            /*batch_index_map*/ {}, /*packed_rank4_layout*/ true, /*scale*/ 1.0f);
}

TEST(AttentionPacked3DHeadParallelRowSplitDivisibleFallbackTest, F16_B1_H16_S128_D64_T8) {
    RunAttentionPacked3DHeadParallelCase(/*threads*/ 8, /*batch*/ 1, /*heads*/ 16, /*batch_index_map*/ {},
                                         /*packed_rank4_layout*/ false, /*scale*/ 1.0f,
                                         /*expect_head_parallel*/ true);
}

TEST(AttentionHeadParallelPolicyTest, ResolvesQuotientAndRemainderQRowWork) {
    ::spacemit::operators::HeadParallelAttentionProblem problem{
        /*q_batch*/ 1,
        /*kv_batch*/ 1,
        /*q_heads*/ 4,
        /*kv_heads*/ 4,
        /*q_sequence*/ 128,
        /*kv_sequence*/ 128,
        /*qk_head_size*/ 64,
        /*value_head_size*/ 64,
        /*q_hidden_size*/ 256,
        /*k_hidden_size*/ 256,
        /*v_hidden_size*/ 256,
        /*output_hidden_size*/ 256,
        /*thread_count*/ 8,
        /*max_tensor_element_bytes*/ 2,
    };

    const auto verify_work_partition = [](const ::spacemit::operators::HeadParallelAttentionProblem & value,
                                          int64_t expected_whole_q_tasks, int64_t expected_remainder_q_tasks) {
        constexpr int64_t m_tile = 64;
        ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelQRowSplit(value, m_tile));

        const int64_t        q_task_count      = ::spacemit::operators::GetHeadParallelQTaskCount(value);
        const int64_t        tiles_per_q_task  = ::spacemit::operators::GetHeadParallelQRowTileCount(value, m_tile);
        const int64_t        remainder_q_begin = expected_whole_q_tasks * value.thread_count;
        std::vector<int64_t> whole_q_visits(static_cast<size_t>(q_task_count), 0);
        std::vector<int64_t> remainder_tile_visits(static_cast<size_t>(expected_remainder_q_tasks * tiles_per_q_task),
                                                   0);

        for (int64_t tid = 0; tid < value.thread_count; ++tid) {
            ::spacemit::operators::HeadParallelQRowSplitWork work;
            ASSERT_TRUE(::spacemit::operators::TryResolveHeadParallelQRowSplitWork(value, m_tile, tid, work));
            EXPECT_EQ(work.whole_q_tasks.end - work.whole_q_tasks.begin, expected_whole_q_tasks);
            EXPECT_EQ(work.remainder_q_task_begin, remainder_q_begin);
            EXPECT_EQ(work.tiles_per_q_task, tiles_per_q_task);

            for (int64_t q_task = work.whole_q_tasks.begin; q_task < work.whole_q_tasks.end; ++q_task) {
                ++whole_q_visits[static_cast<size_t>(q_task)];
            }
            for (int64_t tile = work.remainder_tiles.begin; tile < work.remainder_tiles.end; ++tile) {
                ++remainder_tile_visits[static_cast<size_t>(tile)];
            }
        }

        for (int64_t q_task = 0; q_task < q_task_count; ++q_task) {
            EXPECT_EQ(whole_q_visits[static_cast<size_t>(q_task)], q_task < remainder_q_begin ? 1 : 0);
        }
        for (int64_t visits : remainder_tile_visits) {
            EXPECT_EQ(visits, 1);
        }
    };

    ASSERT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, /*m_tile*/ 64), 8);
    verify_work_partition(problem, /*expected_whole_q_tasks*/ 0, /*expected_remainder_q_tasks*/ 4);

    problem.q_sequence = 64;
    EXPECT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, /*m_tile*/ 64), 4);
    EXPECT_FALSE(::spacemit::operators::CanUseHeadParallelQRowSplit(problem, /*m_tile*/ 64));
    for (int64_t tid = 0; tid < problem.thread_count; ++tid) {
        ::spacemit::operators::HeadParallelQRowSplitWork work;
        EXPECT_FALSE(::spacemit::operators::TryResolveHeadParallelQRowSplitWork(problem, /*m_tile*/ 64, tid, work));
    }

    problem.q_heads            = 3;
    problem.kv_heads           = 3;
    problem.q_sequence         = 192;
    problem.kv_sequence        = 192;
    problem.q_hidden_size      = 192;
    problem.k_hidden_size      = 192;
    problem.v_hidden_size      = 192;
    problem.output_hidden_size = 192;
    ASSERT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, /*m_tile*/ 64), 8);
    verify_work_partition(problem, /*expected_whole_q_tasks*/ 0, /*expected_remainder_q_tasks*/ 3);

    problem.q_heads            = 10;
    problem.kv_heads           = 10;
    problem.q_sequence         = 129;
    problem.kv_sequence        = 129;
    problem.q_hidden_size      = 640;
    problem.k_hidden_size      = 640;
    problem.v_hidden_size      = 640;
    problem.output_hidden_size = 640;
    ASSERT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, /*m_tile*/ 64), 8);
    verify_work_partition(problem, /*expected_whole_q_tasks*/ 1, /*expected_remainder_q_tasks*/ 2);

    problem.q_heads            = 17;
    problem.kv_heads           = 17;
    problem.q_hidden_size      = 1088;
    problem.k_hidden_size      = 1088;
    problem.v_hidden_size      = 1088;
    problem.output_hidden_size = 1088;
    ASSERT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, /*m_tile*/ 64), 8);
    verify_work_partition(problem, /*expected_whole_q_tasks*/ 2, /*expected_remainder_q_tasks*/ 1);

    problem.q_heads            = 15;
    problem.kv_heads           = 15;
    problem.q_sequence         = 128;
    problem.kv_sequence        = 128;
    problem.q_hidden_size      = 960;
    problem.k_hidden_size      = 960;
    problem.v_hidden_size      = 960;
    problem.output_hidden_size = 960;
    EXPECT_FALSE(::spacemit::operators::CanUseHeadParallelQRowSplit(problem, /*m_tile*/ 64));

    problem.q_sequence  = 512;
    problem.kv_sequence = 512;
    verify_work_partition(problem, /*expected_whole_q_tasks*/ 1, /*expected_remainder_q_tasks*/ 7);
}

TEST(AttentionKVRouteTest, NormalizesBatchAndHeadMappings) {
    ::spacemit::operators::AttentionKVRoute route;

    ASSERT_TRUE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 2, /*Bkv*/ 2, /*Hq*/ 4, /*Hkv*/ 4, {}, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 0, 1, 2, 3, 4, 5, 6, 7 }));
    EXPECT_TRUE(::spacemit::operators::IsIdentityAttentionKVRoute(route));

    ASSERT_TRUE(::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 2, /*Bkv*/ 2, /*Hq*/ 4, /*Hkv*/ 4,
                                                                        { 1, 0 }, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 4, 5, 6, 7, 0, 1, 2, 3 }));
    EXPECT_FALSE(::spacemit::operators::IsIdentityAttentionKVRoute(route));

    ASSERT_TRUE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 1, /*Bkv*/ 1, /*Hq*/ 8, /*Hkv*/ 2, {}, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 0, 0, 0, 0, 1, 1, 1, 1 }));

    ASSERT_TRUE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 1, /*Bkv*/ 1, /*Hq*/ 8, /*Hkv*/ 1, {}, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 0, 0, 0, 0, 0, 0, 0, 0 }));

    ASSERT_TRUE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 3, /*Bkv*/ 1, /*Hq*/ 1, /*Hkv*/ 1, {}, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 0, 0, 0 }));

    ASSERT_TRUE(::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 3, /*Bkv*/ 2, /*Hq*/ 4, /*Hkv*/ 2,
                                                                        { 1, 0, 1 }, route));
    EXPECT_EQ(route.kv_key_by_q_task, (std::vector<int64_t>{ 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3 }));

    EXPECT_FALSE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 1, /*Bkv*/ 1, /*Hq*/ 3, /*Hkv*/ 2, {}, route));
    EXPECT_FALSE(
        ::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 2, /*Bkv*/ 3, /*Hq*/ 4, /*Hkv*/ 4, {}, route));
    EXPECT_FALSE(::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 2, /*Bkv*/ 2, /*Hq*/ 4, /*Hkv*/ 4,
                                                                         { 1 }, route));
    EXPECT_FALSE(::spacemit::operators::TryBuildStandardAttentionKVRoute(/*Bq*/ 2, /*Bkv*/ 2, /*Hq*/ 4, /*Hkv*/ 4,
                                                                         { 1, 2 }, route));
}

TEST(AttentionHeadParallelPolicyTest, RejectsInvalidQTaskRangeArguments) {
    ::spacemit::operators::HeadParallelAttentionProblem problem;
    problem.q_batch      = 1;
    problem.q_heads      = 4;
    problem.thread_count = 2;

    const auto negative_thread = ::spacemit::operators::GetHeadParallelQTaskRange(problem, /*thread_id*/ -1);
    EXPECT_EQ(negative_thread.begin, 0);
    EXPECT_EQ(negative_thread.end, 0);

    const auto out_of_range_thread = ::spacemit::operators::GetHeadParallelQTaskRange(problem, /*thread_id*/ 2);
    EXPECT_EQ(out_of_range_thread.begin, 0);
    EXPECT_EQ(out_of_range_thread.end, 0);

    problem.thread_count       = 0;
    const auto invalid_problem = ::spacemit::operators::GetHeadParallelQTaskRange(problem, /*thread_id*/ 0);
    EXPECT_EQ(invalid_problem.begin, 0);
    EXPECT_EQ(invalid_problem.end, 0);
}

TEST(AttentionHeadParallelPolicyTest, SchedulesOnlyFromNormalizedKVRoute) {
    const ::spacemit::operators::HeadParallelAttentionProblem mapped{
        /*q_batch*/ 3,
        /*kv_batch*/ 2,
        /*q_heads*/ 4,
        /*kv_heads*/ 2,
        /*q_sequence*/ 64,
        /*kv_sequence*/ 64,
        /*qk_head_size*/ 64,
        /*value_head_size*/ 48,
        /*q_hidden_size*/ 256,
        /*k_hidden_size*/ 128,
        /*v_hidden_size*/ 96,
        /*output_hidden_size*/ 192,
        /*thread_count*/ 8,
        /*max_tensor_element_bytes*/ 2,
    };
    ::spacemit::operators::AttentionKVRoute route;
    ASSERT_TRUE(::spacemit::operators::TryBuildStandardAttentionKVRoute(mapped.q_batch, mapped.kv_batch, mapped.q_heads,
                                                                        mapped.kv_heads, { 1, 0, 1 }, route));
    ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelAttention(mapped, route));

    auto q_task_order = ::spacemit::operators::BuildHeadParallelKVGroupedQTaskOrder(route);
    EXPECT_EQ(q_task_order, (std::vector<int64_t>{ 4, 5, 6, 7, 0, 1, 8, 9, 2, 3, 10, 11 }));

    int64_t covered_tasks = 0;
    for (int64_t tid = 0; tid < mapped.thread_count; ++tid) {
        const auto range = ::spacemit::operators::GetHeadParallelQTaskRange(mapped, tid);
        EXPECT_EQ(range.begin, covered_tasks);
        EXPECT_GT(range.end, range.begin);
        covered_tasks = range.end;
    }
    EXPECT_EQ(covered_tasks, ::spacemit::operators::GetHeadParallelQTaskCount(mapped));

    auto arbitrary_route_problem               = mapped;
    arbitrary_route_problem.q_batch            = 1;
    arbitrary_route_problem.kv_batch           = 1;
    arbitrary_route_problem.q_heads            = 3;
    arbitrary_route_problem.kv_heads           = 2;
    arbitrary_route_problem.q_hidden_size      = 192;
    arbitrary_route_problem.k_hidden_size      = 128;
    arbitrary_route_problem.v_hidden_size      = 96;
    arbitrary_route_problem.output_hidden_size = 144;
    const ::spacemit::operators::AttentionKVRoute arbitrary_route{
        { 0, 1, 0 }
    };
    ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelAttention(arbitrary_route_problem, arbitrary_route));
    q_task_order = ::spacemit::operators::BuildHeadParallelKVGroupedQTaskOrder(arbitrary_route);
    EXPECT_EQ(q_task_order, (std::vector<int64_t>{ 0, 2, 1 }));

    auto injective_route_problem     = arbitrary_route_problem;
    injective_route_problem.kv_batch = 2;
    const ::spacemit::operators::AttentionKVRoute injective_route{
        { 2, 0, 1 }
    };
    ASSERT_TRUE(::spacemit::operators::CanUseHeadParallelAttention(injective_route_problem, injective_route));
    EXPECT_TRUE(::spacemit::operators::BuildHeadParallelKVGroupedQTaskOrder(injective_route).empty());
}

TEST(AttentionHeadParallelPlanTest, MinimumTcmCapacityBoundary) {
    ::spacemit::operators::HeadParallelAttentionKernelConfig config;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(/*kv_sequence*/ 128, config));

    ::spacemit::operators::HeadParallelAttentionScratchPlan minimum_plan;
    ASSERT_TRUE(::spacemit::operators::TryPlanHeadParallelAttentionScratch(config,
                                                                           /*q_sequence*/ 128,
                                                                           /*kv_sequence*/ 128,
                                                                           /*qk_head_size*/ 64,
                                                                           /*value_head_size*/ 64,
                                                                           /*m_tile*/ config.m_block, minimum_plan));
    ASSERT_GT(minimum_plan.scratch_bytes, 0);

    const ::spacemit::operators::HeadParallelAttentionPlanRequest below_minimum{
        /*q_sequence*/ 128,
        /*kv_sequence*/ 128,
        /*qk_head_size*/ 64,
        /*value_head_size*/ 64,
        /*max_m_tile*/ 64,
        /*capacity_bytes*/ minimum_plan.scratch_bytes - 1,
    };
    ::spacemit::operators::HeadParallelAttentionScratchPlan selected_plan;
    EXPECT_FALSE(
        ::spacemit::operators::TrySelectHeadParallelAttentionScratchPlan(config, below_minimum, selected_plan));

    auto exact_minimum           = below_minimum;
    exact_minimum.capacity_bytes = minimum_plan.scratch_bytes;
    ASSERT_TRUE(::spacemit::operators::TrySelectHeadParallelAttentionScratchPlan(config, exact_minimum, selected_plan));
    EXPECT_EQ(selected_plan.m_tile, config.m_block);
    EXPECT_EQ(selected_plan.scratch_bytes, minimum_plan.scratch_bytes);
}

TEST(AttentionHeadParallelPlanTest, ComputesExactScratchLayout) {
    ::spacemit::operators::HeadParallelAttentionKernelConfig config;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(/*kv_sequence*/ 512, config));

    ::spacemit::operators::HeadParallelAttentionScratchPlan plan;
    ASSERT_TRUE(::spacemit::operators::TryPlanHeadParallelAttentionScratch(config,
                                                                           /*q_sequence*/ 512,
                                                                           /*kv_sequence*/ 512,
                                                                           /*qk_head_size*/ 64,
                                                                           /*value_head_size*/ 64,
                                                                           /*m_tile*/ 64, plan));
    EXPECT_EQ(plan.packed_k_offset, 0);
    EXPECT_EQ(plan.packed_v_offset, 65536);
    EXPECT_EQ(plan.score_offset, 131072);
    EXPECT_EQ(plan.reuse_offset, 196608);
    EXPECT_EQ(plan.softmax_cache_bytes, 2112);
    EXPECT_EQ(plan.scratch_bytes, 262144);

    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(/*kv_sequence*/ 65, config));
    ASSERT_TRUE(::spacemit::operators::TryPlanHeadParallelAttentionScratch(config,
                                                                           /*q_sequence*/ 33,
                                                                           /*kv_sequence*/ 65,
                                                                           /*qk_head_size*/ 32,
                                                                           /*value_head_size*/ 48,
                                                                           /*m_tile*/ 48, plan));
    EXPECT_EQ(plan.packed_k_offset, 0);
    EXPECT_EQ(plan.packed_v_offset, 6144);
    EXPECT_EQ(plan.score_offset, 15360);
    EXPECT_EQ(plan.reuse_offset, 21632);
    EXPECT_EQ(plan.softmax_cache_bytes, 320);
    EXPECT_EQ(plan.scratch_bytes, 28544);
}

TEST(AttentionHeadParallelPlanTest, SelectsTileFromTcmAndScheduleCost) {
    constexpr int64_t kA100PerThreadTcmBytes = 384 * 1024;

    ::spacemit::operators::HeadParallelAttentionProblem problem{
        /*q_batch*/ 2,
        /*kv_batch*/ 2,
        /*q_heads*/ 4,
        /*kv_heads*/ 4,
        /*q_sequence*/ 512,
        /*kv_sequence*/ 512,
        /*qk_head_size*/ 64,
        /*value_head_size*/ 64,
        /*q_hidden_size*/ 256,
        /*k_hidden_size*/ 256,
        /*v_hidden_size*/ 256,
        /*output_hidden_size*/ 256,
        /*thread_count*/ 8,
        /*max_tensor_element_bytes*/ 2,
    };

    ::spacemit::operators::HeadParallelAttentionKernelConfig config;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));

    ::spacemit::operators::AttentionKVRoute route;
    const auto                              select_plan = [&](int64_t                                                   capacity_bytes,
                                 ::spacemit::operators::HeadParallelAttentionScratchPlan & selected_plan) {
        return ::spacemit::operators::TryBuildStandardAttentionKVRoute(problem.q_batch, problem.kv_batch,
                                                                                                    problem.q_heads, problem.kv_heads, {}, route) &&
               ::spacemit::operators::TrySelectHeadParallelAttentionTilingPlan(config, problem, capacity_bytes,
                                                                                                            selected_plan);
    };

    ::spacemit::operators::HeadParallelAttentionScratchPlan plan;
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);
    EXPECT_EQ(plan.scratch_bytes, 256 * 1024);
    ASSERT_TRUE(select_plan(256 * 1024 - 1, plan));
    EXPECT_EQ(plan.m_tile, 48);

    problem.kv_sequence = 128;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 128);

    problem.kv_sequence = 1024;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 32);

    problem.kv_sequence = 1280;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    EXPECT_FALSE(select_plan(kA100PerThreadTcmBytes, plan));

    problem.q_batch       = 1;
    problem.kv_batch      = 1;
    problem.q_heads       = 1;
    problem.kv_heads      = 1;
    problem.kv_sequence   = 128;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 64;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);
    EXPECT_EQ(::spacemit::operators::GetHeadParallelQRowSplitActiveThreadCount(problem, plan.m_tile),
              problem.thread_count);

    problem.q_batch       = 2;
    problem.kv_batch      = 2;
    problem.q_heads       = 4;
    problem.kv_heads      = 4;
    problem.q_sequence    = 33;
    problem.kv_sequence   = 65;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 256;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 48);

    problem.q_batch       = 1;
    problem.kv_batch      = 1;
    problem.q_heads       = 9;
    problem.kv_heads      = 9;
    problem.q_sequence    = 512;
    problem.kv_sequence   = 512;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 9 * 64;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);

    problem.q_heads       = 10;
    problem.kv_heads      = 10;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 10 * 64;
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);

    problem.q_heads       = 15;
    problem.kv_heads      = 15;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 15 * 64;
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);

    problem.q_heads       = 4;
    problem.kv_heads      = 4;
    problem.q_sequence    = 128;
    problem.kv_sequence   = 128;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 4 * 64;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 64);

    problem.q_sequence  = 129;
    problem.kv_sequence = 129;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 80);

    problem.q_heads       = 2;
    problem.kv_heads      = 2;
    problem.q_sequence    = 128;
    problem.kv_sequence   = 128;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 2 * 64;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 32);

    problem.q_batch       = 2;
    problem.kv_batch      = 2;
    problem.q_heads       = 4;
    problem.kv_heads      = 4;
    problem.q_sequence    = 256;
    problem.kv_sequence   = 256;
    problem.q_hidden_size = problem.k_hidden_size = problem.v_hidden_size = problem.output_hidden_size = 4 * 64;
    ASSERT_TRUE(::spacemit::operators::TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, config));
    ASSERT_TRUE(select_plan(kA100PerThreadTcmBytes, plan));
    EXPECT_EQ(plan.m_tile, 128);
}

template <typename T> class QuantizedAttentionTestSuite : public ::testing::TestWithParam<QuantAttentionParam> {
  protected:
    void SetUp() override {
        int64_t B, H, S, D, Tn;
        int     scale_mode;
        std::tie(B, H, S, D, Tn, scale_mode) = GetParam();

        SpineQuantizedAttentionOpTester<T> test((int) Tn);
        const float                        scale = (scale_mode == 0) ? 0.0f : 0.125f;
        test.SetCase(B, H, S, D, scale);
        test.BuildGraph();

        for (int i = 0; i < 2; ++i) {
            test.RunOnce();
        }
    }
};

using QDQ_S8 = QuantizedAttentionTestSuite<int8_t>;

TEST_P(QDQ_S8, _) {}

INSTANTIATE_TEST_SUITE_P(AttentionQDQTestS8,
                         QDQ_S8,
                         ::testing::ValuesIn(GenerateQuantizedAttentionTestCases()),
                         GenerateQuantizedAttentionTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
