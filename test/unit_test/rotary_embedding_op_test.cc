// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"

#include "gtest/gtest.h"

#include <cmath>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

template <typename T> inline float ToFloat(T value) {
    return static_cast<float>(value);
}

template <typename T> inline T FromFloat(float value) {
    return static_cast<T>(value);
}

template <typename T> DLDataType GetDataType();

template <> inline DLDataType GetDataType<float>() {
    return ::spacemit::core::dtype::kFloat32;
}

template <> inline DLDataType GetDataType<_spe_fp16_>() {
    return ::spacemit::core::dtype::kFloat16;
}

template <typename T> class SpineRotaryEmbeddingOpTester : public SpineOptester {
  public:
    explicit SpineRotaryEmbeddingOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetInputShape(const SpineDims & shape) { input_shape_ = shape; }

    void GenerateRandomInputF(const SpineDims & shape, float range_min = -0.5f, float range_max = 0.5f) {
        FloatTensor<T> input_tensor;
        GenerateRandom(input_tensor, shape, range_min, range_max);

        input_shape_ = shape;
        input_data_.resize(static_cast<size_t>(ShapeSize(shape)));
        std::copy_n(input_tensor.data_.get(), input_data_.size(), input_data_.begin());
    }

    void GenerateCosSinCache(const SpineDims & shape, float range_min = -1.0f, float range_max = 1.0f) {
        cache_shape_ = shape;

        FloatTensor<T> phase_tensor;
        GenerateRandom(phase_tensor, shape, range_min, range_max);

        cos_data_.resize(static_cast<size_t>(ShapeSize(shape)));
        sin_data_.resize(static_cast<size_t>(ShapeSize(shape)));

        for (size_t index = 0; index < cos_data_.size(); ++index) {
            const float angle = ToFloat(phase_tensor.data_.get()[index]);
            cos_data_[index]  = FromFloat<T>(std::cos(angle));
            sin_data_[index]  = FromFloat<T>(std::sin(angle));
        }
    }

    void SetPositionShape(const SpineDims & shape) {
        position_shape_      = shape;
        has_position_ids_    = !shape.empty();
        // A single-element (or empty) position_ids means format 0: the cache row
        // is `position_ids[0] + s`. Anything longer is a per-(batch, sequence)
        // row index (format 1).
        position_ids_format_ = (shape.empty() || ShapeSize(shape) == 1) ? 0 : 1;
    }

    void SetPositionIds(const SpineDims & shape, const std::vector<int64_t> & values) {
        SetPositionShape(shape);
        SPINE_EXPECT(ShapeSize(shape) == static_cast<int64_t>(values.size()),
                     "RotaryEmbedding position_ids shape/value mismatch");
        position_ids_ = values;
    }

    void SetPositionIdsOrder(bool position_ids_first) { position_ids_first_ = position_ids_first; }

    void GenerateRandomPositionIds(const SpineDims & shape) {
        SetPositionShape(shape);

        const int64_t max_position = cache_shape_.empty() ? 0 : cache_shape_.front();
        SPINE_EXPECT(max_position > 0, "RotaryEmbedding random position_ids require non-empty cache_shape");

        FloatTensor<int64_t> position_tensor;
        GenerateRandom(position_tensor, shape, 0.0f, static_cast<float>(max_position - 1));

        position_ids_.resize(static_cast<size_t>(ShapeSize(shape)));
        std::copy_n(position_tensor.data_.get(), position_ids_.size(), position_ids_.begin());
    }

    void SetAttributes(int64_t num_heads, int64_t rotary_embedding_dim, bool interleaved) {
        num_heads_            = num_heads;
        rotary_embedding_dim_ = rotary_embedding_dim;
        interleaved_          = interleaved;
    }

    void SetInputData(const std::vector<float> & values) {
        input_data_.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            input_data_[i] = FromFloat<T>(values[i]);
        }
    }

    void BuildGraph() {
        SetName("RotaryEmbedding_UT");

        x_tensor_   = MakeTensor("x", true, false);
        cos_tensor_ = MakeTensor("cos_cache", true, false);
        sin_tensor_ = MakeTensor("sin_cache", true, false);
        if (has_position_ids_) {
            position_tensor_ = MakeTensor("position_ids", true, false);
        }

        // The two domains that register RotaryEmbedding wire the 4 inputs in
        // different orders, so both are exercised:
        //   com.microsoft : (X, position_ids, cos_cache, sin_cache)
        //   ai.onnx >= 23 : (X, cos_cache, sin_cache, position_ids)
        std::vector<::spacemit::framework::SpineTensor *> inputs;
        if (has_position_ids_ && position_ids_first_) {
            inputs = { x_tensor_, position_tensor_, cos_tensor_, sin_tensor_ };
        } else {
            inputs = { x_tensor_, cos_tensor_, sin_tensor_ };
            if (has_position_ids_) {
                inputs.push_back(position_tensor_);
            }
        }

        node_ = MakeNode("RotaryEmbedding", "RotaryEmbeddingNode", inputs, 1);
        node_->SetSinceVersion(position_ids_first_ && has_position_ids_ ? 1 : 23);
        node_->AddAttribute("num_heads", static_cast<int>(num_heads_));
        node_->AddAttribute("rotary_embedding_dim", static_cast<int>(rotary_embedding_dim_));
        node_->AddAttribute("interleaved", static_cast<int>(interleaved_ ? 1 : 0));

        y_tensor_ = &node_->Output(0);
        AddOutputs(y_tensor_);

        CreateExecutor();
    }

    void Run() {
        if (!IsExecutorCreated()) {
            BuildGraph();
        }

        ComputeReference();

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data.emplace(x_tensor_->Name(), ::spacemit::framework::OnnxTensorData(
                                                  ::spacemit::framework::OnnxTensorInfo(GetDataType<T>(), input_shape_),
                                                  input_data_.data()));
        input_data.emplace(
            cos_tensor_->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(GetDataType<T>(), cache_shape_),
                                                  cos_data_.data()));
        input_data.emplace(
            sin_tensor_->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(GetDataType<T>(), cache_shape_),
                                                  sin_data_.data()));
        if (has_position_ids_) {
            input_data.emplace(position_tensor_->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kInt64, position_shape_),
                                                             position_ids_.data()));
        }
        Execute(input_data, output_data);

        auto it = output_data.find(y_tensor_->Name());
        ASSERT_TRUE(it != output_data.end()) << "output not found: " << y_tensor_->Name();

        auto &       output = it->second;
        // fp16 has ~3 decimal digits; a rotary row is two multiplies and an
        // add/sub accumulation on top of that, so the default f32-oriented
        // tolerance is far too tight. Allow a per-element error proportional to
        // the largest reference magnitude.
        const double atol   = std::is_same<T, float>::value ? 1e-5 : 4e-3;
        const double rtol   = std::is_same<T, float>::value ? 1e-3 : 4e-3;
        CheckOutput<T>(output.GetBuffer<T>(), expected_output_.data(), output.tensor_info.ElementCount(),
                       static_cast<int64_t>(expected_output_.size()), atol, rtol);
    }

  private:
    void ComputeReference() {
        expected_output_.assign(input_data_.size(), T{});

        const bool    transposed   = input_shape_.size() == 4;
        const int64_t batch_size   = input_shape_[0];
        const int64_t num_heads    = transposed ? input_shape_[1] : num_heads_;
        const int64_t sequence_len = transposed ? input_shape_[2] : input_shape_[1];
        const int64_t head_size    = transposed ? input_shape_[3] : input_shape_[2] / num_heads_;
        const int64_t rotary_dim   = rotary_embedding_dim_ > 0 ? rotary_embedding_dim_ : head_size;
        const int64_t half_rotary  = rotary_dim / 2;

        const int64_t head_stride  = transposed ? sequence_len * head_size : head_size;
        const int64_t seq_stride   = transposed ? head_size : num_heads * head_size;
        const int64_t batch_stride = transposed ? num_heads * head_stride : sequence_len * seq_stride;

        for (int64_t b = 0; b < batch_size; ++b) {
            for (int64_t s = 0; s < sequence_len; ++s) {
                int64_t cache_position = 0;
                if (has_position_ids_) {
                    // format 0 folds the scalar seed into the sequence index,
                    // format 1 indexes position_ids per (batch, sequence).
                    cache_position =
                        position_ids_format_ == 0 ? position_ids_[0] + s : position_ids_[b * sequence_len + s];
                }

                for (int64_t n = 0; n < num_heads; ++n) {
                    const int64_t base = b * batch_stride + s * seq_stride + n * head_stride;
                    const int64_t cache_base =
                        has_position_ids_ ? cache_position * half_rotary : (b * sequence_len + s) * half_rotary;

                    if (interleaved_) {
                        for (int64_t i = 0; i < half_rotary; ++i) {
                            const int64_t even_index = base + i * 2;
                            const int64_t odd_index  = even_index + 1;
                            const float   real       = ToFloat(input_data_[even_index]);
                            const float   imag       = ToFloat(input_data_[odd_index]);
                            const float   cos_value  = ToFloat(cos_data_[cache_base + i]);
                            const float   sin_value  = ToFloat(sin_data_[cache_base + i]);

                            expected_output_[even_index] = FromFloat<T>(real * cos_value - imag * sin_value);
                            expected_output_[odd_index]  = FromFloat<T>(real * sin_value + imag * cos_value);
                        }
                    } else {
                        for (int64_t i = 0; i < half_rotary; ++i) {
                            const int64_t real_index = base + i;
                            const int64_t imag_index = base + half_rotary + i;
                            const float   real       = ToFloat(input_data_[real_index]);
                            const float   imag       = ToFloat(input_data_[imag_index]);
                            const float   cos_value  = ToFloat(cos_data_[cache_base + i]);
                            const float   sin_value  = ToFloat(sin_data_[cache_base + i]);

                            expected_output_[real_index] = FromFloat<T>(real * cos_value - imag * sin_value);
                            expected_output_[imag_index] = FromFloat<T>(real * sin_value + imag * cos_value);
                        }
                    }

                    for (int64_t i = rotary_dim; i < head_size; ++i) {
                        expected_output_[base + i] = input_data_[base + i];
                    }
                }
            }
        }
    }

  private:
    SpineDims                            input_shape_;
    SpineDims                            cache_shape_;
    SpineDims                            position_shape_;
    std::vector<T>                       input_data_;
    std::vector<T>                       cos_data_;
    std::vector<T>                       sin_data_;
    std::vector<T>                       expected_output_;
    std::vector<int64_t>                 position_ids_;
    int64_t                              num_heads_{ 0 };
    int64_t                              rotary_embedding_dim_{ 0 };
    bool                                 interleaved_{ false };
    bool                                 position_ids_first_{ false };
    int64_t                              position_ids_format_{ 0 };
    bool                                 has_position_ids_{ false };
    ::spacemit::framework::SpineTensor * x_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * cos_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * sin_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * position_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * y_tensor_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
};

struct RotaryEmbeddingTestCase {
    std::string          name;
    SpineDims            input_shape;
    SpineDims            cache_shape;
    SpineDims            position_shape{};
    int64_t              num_heads{ 0 };
    int64_t              rotary_embedding_dim{ 0 };
    bool                 interleaved{ false };
    // com.microsoft order when true: (X, position_ids, cos, sin), since 1.
    // Otherwise ai.onnx order: (X, cos, sin, position_ids), since 23.
    bool                 position_ids_first{ false };
    std::vector<int64_t> position_values{};

    RotaryEmbeddingTestCase(std::string          case_name,
                            std::vector<int64_t> input,
                            std::vector<int64_t> cache,
                            int64_t              heads,
                            int64_t              rotary_dim,
                            bool                 is_interleaved,
                            std::vector<int64_t> position       = {},
                            bool                 position_first = false,
                            std::vector<int64_t> position_vals  = {}) :
        name(std::move(case_name)),
        input_shape(std::move(input)),
        cache_shape(std::move(cache)),
        position_shape(std::move(position)),
        num_heads(heads),
        rotary_embedding_dim(rotary_dim),
        interleaved(is_interleaved),
        position_ids_first(position_first),
        position_values(std::move(position_vals)) {}
};

template <typename T> void RunRotaryEmbeddingCase(const RotaryEmbeddingTestCase & test_case) {
    SpineRotaryEmbeddingOpTester<T> tester;
    tester.GenerateRandomInputF(test_case.input_shape);
    tester.GenerateCosSinCache(test_case.cache_shape);
    if (!test_case.position_shape.empty()) {
        if (test_case.position_values.empty()) {
            tester.GenerateRandomPositionIds(test_case.position_shape);
        } else {
            tester.SetPositionIds(test_case.position_shape, test_case.position_values);
        }
    }
    tester.SetPositionIdsOrder(test_case.position_ids_first);
    tester.SetAttributes(test_case.num_heads, test_case.rotary_embedding_dim, test_case.interleaved);
    tester.Run();
}

using RotaryEmbeddingTestParam = RotaryEmbeddingTestCase;

template <typename T> class RotaryEmbeddingTestSuite : public ::testing::TestWithParam<RotaryEmbeddingTestParam> {
  protected:
    void SetUp() override { RunRotaryEmbeddingCase<T>(this->GetParam()); }
};

using RotaryEmbeddingFloatTestSuite = RotaryEmbeddingTestSuite<float>;
using RotaryEmbeddingFp16TestSuite  = RotaryEmbeddingTestSuite<_spe_fp16_>;

std::vector<RotaryEmbeddingTestParam> GenerateRotaryEmbeddingFloatCases() {
    std::vector<RotaryEmbeddingTestParam> test_cases;

    const std::vector<int64_t> batch_sizes{ 1, 2, 4 };
    const std::vector<int64_t> sequence_lengths{ 512, 1024 };
    const std::vector<int64_t> hidden_sizes{ 256, 512 };
    const std::vector<int64_t> num_heads_list{ 4, 8 };
    const std::vector<int64_t> head_sizes{ 32, 64, 128 };
    const std::vector<bool>    interleaved_options{ false, true };

    for (int64_t batch_size : batch_sizes) {
        for (int64_t sequence_length : sequence_lengths) {
            for (int64_t hidden_size : hidden_sizes) {
                for (int64_t num_heads : num_heads_list) {
                    for (int64_t head_size : head_sizes) {
                        if (hidden_size != head_size * num_heads) {
                            continue;
                        }

                        const int64_t half_rotary = head_size / 2;
                        for (bool interleaved : interleaved_options) {
                            test_cases.push_back({
                                "Rank3_B" + std::to_string(batch_size) + "_S" + std::to_string(sequence_length) + "_H" +
                                    std::to_string(hidden_size) + "_N" + std::to_string(num_heads) + "_HS" +
                                    std::to_string(head_size) + (interleaved ? "_Interleaved" : "_NonInterleaved"),
                                { batch_size, sequence_length, hidden_size },
                                { batch_size, sequence_length, half_rotary },
                                num_heads,
                                0,
                                interleaved,
                            });

                            test_cases.push_back({
                                "Rank4_B" + std::to_string(batch_size) + "_N" + std::to_string(num_heads) + "_S" +
                                    std::to_string(sequence_length) + "_HS" + std::to_string(head_size) +
                                    (interleaved ? "_Interleaved" : "_NonInterleaved"),
                                { batch_size, num_heads, sequence_length, head_size },
                                { batch_size, sequence_length, half_rotary },
                                num_heads,
                                0,
                                interleaved,
                            });
                        }
                    }
                }
            }
        }
    }

    return test_cases;
}

// position_ids coverage. Every case below exercises a code path that the
// position_ids-less cases above cannot reach:
//   * com.microsoft input order  (X, position_ids, cos, sin) — how the real fp32
//     graph wires the node. Binding inputs by fixed index (the previous
//     behaviour) compared the int64 position_ids against the float input and
//     aborted with "dtypes to match".
//   * ai.onnx input order        (X, cos, sin, position_ids) — opset >= 23.
//   * both position_ids formats  — format 0 (1-element scalar seed) and
//     format 1 (per-(batch, sequence) row indices), the latter with a
//     non-monotonic gather so a broadcast-only implementation is caught.
std::vector<RotaryEmbeddingTestParam> GenerateRotaryEmbeddingPositionIdCases() {
    std::vector<RotaryEmbeddingTestParam> test_cases;

    const std::vector<int64_t> batch_sizes{ 1, 2 };
    const std::vector<int64_t> sequence_lengths{ 64, 128 };
    const std::vector<int64_t> head_sizes{ 64, 128 };
    const std::vector<int64_t> num_heads_list{ 4, 8 };
    const std::vector<bool>    interleaved_options{ false, true };

    for (int64_t batch_size : batch_sizes) {
        for (int64_t sequence_length : sequence_lengths) {
            for (int64_t head_size : head_sizes) {
                for (int64_t num_heads : num_heads_list) {
                    const int64_t hidden_size = head_size * num_heads;
                    const int64_t half_rotary = head_size / 2;
                    const int64_t max_seq     = sequence_length * 2;

                    for (bool interleaved : interleaved_options) {
                        for (bool position_ids_first : { false, true }) {
                            const std::string base = "_B" + std::to_string(batch_size) + "_S" +
                                                     std::to_string(sequence_length) + "_HS" +
                                                     std::to_string(head_size) + "_N" + std::to_string(num_heads) +
                                                     (interleaved ? "_Interleaved" : "_NonInterleaved") +
                                                     (position_ids_first ? "_MsOrder" : "_AiOnnxOrder");

                            // Rank-3 input, rank-2 cache, scalar seed: the layout the
                            // fp32 graph uses (its position_ids is the constant [0]).
                            test_cases.push_back({
                                "PosScalar" + base,
                                { batch_size, sequence_length, hidden_size },
                                { max_seq, half_rotary },
                                num_heads,
                                0,
                                interleaved,
                                { 1 },
                                position_ids_first,
                                { 0 },
                            });

                            // Rank-2 per-(batch, sequence) rows. Values already step by
                            // one so the tile broadcast is valid, and the sequence
                            // continues from a non-zero seed.
                            std::vector<int64_t> ramp;
                            ramp.reserve(static_cast<size_t>(batch_size * sequence_length));
                            for (int64_t b = 0; b < batch_size; ++b) {
                                for (int64_t s = 0; s < sequence_length; ++s) {
                                    ramp.push_back(b * 8 + s);
                                }
                            }
                            test_cases.push_back({
                                "PosMatrix" + base,
                                { batch_size, sequence_length, hidden_size },
                                { max_seq, half_rotary },
                                num_heads,
                                0,
                                interleaved,
                                { batch_size, sequence_length },
                                position_ids_first,
                                ramp,
                            });

                            // Non-monotonic 2-D rows: consecutive sequences do NOT map
                            // to consecutive cache rows, so a single broadcast row is
                            // wrong and the gather path must be taken.
                            std::vector<int64_t> scattered;
                            scattered.reserve(static_cast<size_t>(batch_size * sequence_length));
                            for (int64_t b = 0; b < batch_size; ++b) {
                                for (int64_t s = 0; s < sequence_length; ++s) {
                                    scattered.push_back((s * 7 + b * 3) % max_seq);
                                }
                            }
                            test_cases.push_back({
                                "PosGather" + base,
                                { batch_size, sequence_length, hidden_size },
                                { max_seq, half_rotary },
                                num_heads,
                                0,
                                interleaved,
                                { batch_size, sequence_length },
                                position_ids_first,
                                scattered,
                            });
                        }
                    }
                }
            }
        }
    }

    return test_cases;
}

std::string RotaryEmbeddingCaseName(const ::testing::TestParamInfo<RotaryEmbeddingTestParam> & info) {
    return info.param.name;
}

}  // namespace

TEST_P(RotaryEmbeddingFloatTestSuite, _) {}

TEST_P(RotaryEmbeddingFp16TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(RotaryEmbedding,
                         RotaryEmbeddingFloatTestSuite,
                         ::testing::ValuesIn(GenerateRotaryEmbeddingFloatCases()),
                         RotaryEmbeddingCaseName);

INSTANTIATE_TEST_SUITE_P(RotaryEmbedding,
                         RotaryEmbeddingFp16TestSuite,
                         ::testing::ValuesIn(GenerateRotaryEmbeddingFloatCases()),
                         RotaryEmbeddingCaseName);

INSTANTIATE_TEST_SUITE_P(RotaryEmbeddingPositionIds,
                         RotaryEmbeddingFloatTestSuite,
                         ::testing::ValuesIn(GenerateRotaryEmbeddingPositionIdCases()),
                         RotaryEmbeddingCaseName);

INSTANTIATE_TEST_SUITE_P(RotaryEmbeddingPositionIds,
                         RotaryEmbeddingFp16TestSuite,
                         ::testing::ValuesIn(GenerateRotaryEmbeddingPositionIdCases()),
                         RotaryEmbeddingCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
