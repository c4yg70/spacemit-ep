// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/spine_unary.h"
#include "spe_kernel_cxx.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineTransposeOpTester : public SpineOptester {
  public:
    SpineTransposeOpTester(bool is_quantize = false, int64_t threads = 1) : SpineOptester(threads) {
        is_quantized_ = is_quantize;
    }

    void SetPerm(const std::vector<int> & perm) { perm_ = perm; }

    void GenerateRandomInput(const SpineDims & shape, ActType range_min, ActType range_max) {
        GenerateRandom(X_, shape, range_min, range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * X_in_tensor = MakeTensor("X", true, false);
            input_tensors.push_back(X_in_tensor);

            auto * transpose_node = MakeNode("Transpose", "transpose_node", { X_in_tensor }, 1);
            transpose_node->AddAttribute("perm", perm_);
            auto & Y_out_tensor = transpose_node->Output(0);
            output_tensors.push_back(&Y_out_tensor);
            AddOutputs(&Y_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, X_.shape_),
                                   X_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, X_.shape_),
                                   X_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            input_data.emplace(
                input_tensors[0]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, X_.shape_), X_.data_.get()));
        }

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);
        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;

        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());

        CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
    }

  private:
    bool is_quantized_{ false };

    FloatTensor<ActType>         X_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    std::vector<int> perm_;

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        auto in_rank = X_.shape_.size();
        ;
        Y_shape.resize(in_rank);

        for (size_t i = 0; i < in_rank; ++i) {
            Y_shape[i] = X_.shape_[perm_[i]];
        }

        const int64_t output_shape_numel = ShapeSize(Y_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        const ActType * in_data = X_.data_.get();
        ActType *       Ydata   = Y_Ref_.get();

        std::vector<int64_t> in_stride(in_rank);
        std::vector<int64_t> out_stride(in_rank);
        for (int64_t i = 0; i < in_rank; i++) {
            in_stride[i] =
                std::accumulate(X_.shape_.begin() + i + 1, X_.shape_.end(), int64_t{ 1 }, std::multiplies<int64_t>());
            out_stride[i] =
                std::accumulate(Y_shape.begin() + i + 1, Y_shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
        }

        for (int64_t i = 0; i < output_shape_numel; i++) {
            int64_t shape_index   = i;
            int64_t fetch_x_index = 0;
            for (int64_t j = 0; j < in_rank; j++) {
                int64_t y_index = (shape_index / out_stride[j]);
                fetch_x_index += y_index * in_stride[perm_[j]];
                shape_index = shape_index - y_index * out_stride[j];
            }
            Ydata[i] = in_data[fetch_x_index];
        }
    }
};

struct TransposeCase {
    std::string      name;
    int64_t          threads;
    std::vector<int> perm;
    SpineDims        shape;
};

static std::string GenerateTransposeCaseName(const ::testing::TestParamInfo<TransposeCase> & info) {
    return info.param.name;
}

template <typename ActType> struct TransposeTypeConfig;

template <> struct TransposeTypeConfig<float> {
    static constexpr double kRangeMin = -5.0;
    static constexpr double kRangeMax = 5.0;
    static constexpr int    kIters    = 1;
};

template <> struct TransposeTypeConfig<_spe_fp16_> {
    static constexpr double kRangeMin = -5.0;
    static constexpr double kRangeMax = 5.0;
    static constexpr int    kIters    = 1;
};

template <> struct TransposeTypeConfig<int8_t> {
    static constexpr double kRangeMin = -100.0;
    static constexpr double kRangeMax = 100.0;
    static constexpr int    kIters    = 1;
};

// 受控“笛卡尔积”生成：组合范围按原用例覆盖来，不膨胀用例数量
static std::vector<TransposeCase> GenerateTransposeCases() {
    std::vector<TransposeCase> cases;

    auto add = [&](std::string name, int64_t threads, std::vector<int> perm, SpineDims shape) {
        cases.push_back(TransposeCase{ std::move(name), threads, std::move(perm), std::move(shape) });
    };

    // 1) Transpose_F32_T1
    add("CASE_T1", 1, { 0, 2, 3, 1 }, { 1, 32, 32, 32 });

    // 2) CASE0/CASE1 x threads{2,4}（笛卡尔积 2*2=4，等价于原来的 T2/T4_CASE0/1）
    const std::vector<std::pair<int, std::vector<int64_t>>> hw_cases = {
        { 0, { 1, 3, 320, 320 } },
        { 1, { 1, 3, 111, 132 } },
    };
    const std::vector<int64_t> t24 = { 2, 4 };
    for (const auto & [case_id, shape] : hw_cases) {
        for (auto t : t24) {
            add("T" + std::to_string(t) + "_CASE" + std::to_string(case_id), t, { 0, 2, 3, 1 }, shape);
        }
    }

    // 3) rank3：CASE0..5（threads 固定 4，等价于原来 6 个 TEST）
    const std::vector<std::vector<int64_t>> rank3_shapes = {
        { 1, 65536, 1     },
        { 1, 128,   8192  },
        { 1, 8192,  128   },
        { 1, 64,    16384 },
        { 1, 16384, 64    },
        { 1, 128,   192   },
    };
    for (size_t i = 0; i < rank3_shapes.size(); ++i) {
        add("RANK3_CASE" + std::to_string(i) + "_T4", 4, { 0, 2, 1 }, rank3_shapes[i]);
    }

    // 4) rank4：CASE0 threads{1,4}（笛卡尔积 1*2=2）
    {
        const SpineDims        shape = { 1, 2, 96, 128 };
        const std::vector<int> perm  = { 0, 1, 3, 2 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE0_T" + std::to_string(t), t, perm, shape);
        }
    }

    // 5) rank4：CASE1 threads{1,4}
    {
        const SpineDims        shape = { 4, 32, 32, 32 };
        const std::vector<int> perm  = { 1, 0, 2, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE1_T" + std::to_string(t), t, perm, shape);
        }
    }

    // 6) rank4：CASE2 threads{1,4}
    {
        const SpineDims        shape = { 1, 32, 32, 32 };
        const std::vector<int> perm  = { 0, 2, 1, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE2_T" + std::to_string(t), t, perm, shape);
        }
    }

    // 7) rank4：CASE3 threads{1,4}
    {
        const SpineDims        shape = { 2, 512, 4, 64 };
        const std::vector<int> perm  = { 0, 2, 1, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE3_T" + std::to_string(t), t, perm, shape);
        }
    }

    // 8) moving a size-1 batch axis must preserve contiguous order.
    {
        const std::vector<std::pair<std::string, std::vector<int64_t>>> shapes = {
            { "SMALL", { 1, 5, 4, 20 }    },
            { "DET",   { 1, 125, 80, 20 } },
        };
        const std::vector<int> perm = { 1, 2, 0, 3 };
        for (const auto & [name, shape] : shapes) {
            for (auto t : std::vector<int64_t>{ 1, 4 }) {
                add("RANK4_MOVE_SIZE1_AXIS_" + name + "_T" + std::to_string(t), t, perm, shape);
            }
        }
    }

    // 8) rank6：CASE0 threads{1,4}
    {
        const SpineDims        shape = { 1, 32, 32, 32, 32, 32 };
        const std::vector<int> perm  = { 0, 1, 3, 2, 4, 5 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK6_CASE0_T" + std::to_string(t), t, perm, shape);
        }
    }

    // 9) Regression: single-axis moves whose middle run has more than one axis
    // (m_axes > 1). These take the general branch, whose per-axis output strides
    // used to be derived from a single `output_n_stride`; that is only correct
    // when m_axes == 1, so every case below silently produced a wrong layout
    // before the fix. Every preceding case in this file has m_axes == 1 and
    // therefore never exercised the broken path.
    {
        // from < to, m_axes > 1 — this is the shape/perm the attention Q
        // Transpose of EmbeddingGemma actually feeds to the kernel.
        const SpineDims        shape = { 1, 24, 4, 2, 128 };
        const std::vector<int> perm  = { 0, 2, 3, 1, 4 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK5_MOVE_OUT_MA1_T" + std::to_string(t), t, perm, shape);
        }
    }
    {
        // from > to, m_axes > 1 (axes 2..3 move in front of axis 1).
        const SpineDims        shape = { 1, 2, 3, 4, 5 };
        const std::vector<int> perm  = { 0, 3, 1, 2, 4 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK5_MOVE_IN_MA1_T" + std::to_string(t), t, perm, shape);
        }
    }
    {
        // from < to with n_size == 1 but m_axes > 1: the old `n_size * n_axes == 1`
        // copy-only predicate over-claimed a flat copy here and skipped the permute.
        const SpineDims        shape = { 1, 2, 3, 1, 1 };
        const std::vector<int> perm  = { 0, 2, 3, 1, 4 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK5_COPY_OVERCLAIM_MA1_T" + std::to_string(t), t, perm, shape);
        }
    }

    return cases;
}

template <typename ActType> void RunTransposeCase(const TransposeCase & c) {
    SpineTransposeOpTester<ActType> test(false, c.threads);
    test.SetPerm(c.perm);

    for (int i = 0; i < TransposeTypeConfig<ActType>::kIters; i++) {
        test.GenerateRandomInput(c.shape, static_cast<ActType>(TransposeTypeConfig<ActType>::kRangeMin),
                                 static_cast<ActType>(TransposeTypeConfig<ActType>::kRangeMax));
        test.Run();
    }
}

template <typename ActType> class TransposeTestSuite : public ::testing::TestWithParam<TransposeCase> {};

using TransposeF32TestSuite = TransposeTestSuite<float>;
using TransposeF16TestSuite = TransposeTestSuite<_spe_fp16_>;
using TransposeS8TestSuite  = TransposeTestSuite<int8_t>;

TEST_P(TransposeF32TestSuite, Run) {
    RunTransposeCase<float>(GetParam());
}

TEST_P(TransposeF16TestSuite, Run) {
    RunTransposeCase<_spe_fp16_>(GetParam());
}

TEST_P(TransposeS8TestSuite, Run) {
    RunTransposeCase<int8_t>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TransposeTest,
                         TransposeF32TestSuite,
                         ::testing::ValuesIn(GenerateTransposeCases()),
                         GenerateTransposeCaseName);

INSTANTIATE_TEST_SUITE_P(TransposeTest,
                         TransposeF16TestSuite,
                         ::testing::ValuesIn(GenerateTransposeCases()),
                         GenerateTransposeCaseName);

INSTANTIATE_TEST_SUITE_P(TransposeTest,
                         TransposeS8TestSuite,
                         ::testing::ValuesIn(GenerateTransposeCases()),
                         GenerateTransposeCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
