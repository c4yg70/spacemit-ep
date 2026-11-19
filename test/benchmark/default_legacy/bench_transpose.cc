// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "backend/default_legacy/spine_transpose.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> transpose_bench_arg_names = { "Case", "Threads", "Rank", "Numel" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

struct TransposeBenchCase {
    std::string      name;
    int64_t          threads;
    std::vector<int> perm;
    SpineDims        shape;
};

static std::vector<TransposeBenchCase> GenerateTransposeBenchCases() {
    std::vector<TransposeBenchCase> cases;

    auto add = [&](std::string name, int64_t threads, std::vector<int> perm, SpineDims shape) {
        cases.push_back(TransposeBenchCase{ std::move(name), threads, std::move(perm), std::move(shape) });
    };

    add("CASE_T1", 1, { 0, 2, 3, 1 }, { 1, 32, 32, 32 });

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

    {
        const SpineDims        shape = { 1, 2, 96, 128 };
        const std::vector<int> perm  = { 0, 1, 3, 2 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE0_T" + std::to_string(t), t, perm, shape);
        }
    }

    {
        const SpineDims        shape = { 4, 32, 32, 32 };
        const std::vector<int> perm  = { 1, 0, 2, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE1_T" + std::to_string(t), t, perm, shape);
        }
    }

    {
        const SpineDims        shape = { 1, 32, 32, 32 };
        const std::vector<int> perm  = { 0, 2, 1, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE2_T" + std::to_string(t), t, perm, shape);
        }
    }

    {
        const SpineDims        shape = { 2, 512, 4, 64 };
        const std::vector<int> perm  = { 0, 2, 1, 3 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK4_CASE3_T" + std::to_string(t), t, perm, shape);
        }
    }

    {
        const SpineDims        shape = { 1, 32, 32, 32, 32, 32 };
        const std::vector<int> perm  = { 0, 1, 3, 2, 4, 5 };
        for (auto t : std::vector<int64_t>{ 1, 4 }) {
            add("RANK6_CASE0_T" + std::to_string(t), t, perm, shape);
        }
    }

    return cases;
}

template <typename ActType> class SpineTransposeOpBench : public SpineOptester {
  public:
    explicit SpineTransposeOpBench(const TransposeBenchCase & bench_case) : SpineOptester(bench_case.threads) {
        perm_ = bench_case.perm;
        GenerateRandom(X_, bench_case.shape, static_cast<ActType>(RangeMin()), static_cast<ActType>(RangeMax()));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_in_tensor = MakeTensor("X", true, false);
            input_tensors_.push_back(x_in_tensor);

            auto * transpose_node = MakeNode("Transpose", "transpose_node", { x_in_tensor }, 1);
            transpose_node->AddAttribute("perm", perm_);
            auto & y_out_tensor = transpose_node->Output(0);
            AddOutputs(&y_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(input_tensors_[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(GetDataType(), X_.shape_), X_.data_.get()));

        Execute(input_data, output_data);
    }

  private:
    static constexpr double RangeMin() {
        if constexpr (std::is_same_v<ActType, int8_t>) {
            return -100.0;
        }
        return -5.0;
    }

    static constexpr double RangeMax() {
        if constexpr (std::is_same_v<ActType, int8_t>) {
            return 100.0;
        }
        return 5.0;
    }

    static constexpr DLDataType GetDataType() {
        if constexpr (std::is_same_v<ActType, float>) {
            return ::spacemit::core::dtype::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return ::spacemit::core::dtype::kFloat16;
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            return ::spacemit::core::dtype::kInt8;
        } else {
            static_assert(sizeof(ActType) == 0, "Unsupported ActType for GetDataType()");
        }
    }

    FloatTensor<ActType> X_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<int>                                  perm_;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

template <typename ActType> static void TransposeBench(benchmark::State & state) {
    const auto   cases      = onnxruntime::spacemit::test::GenerateTransposeBenchCases();
    const auto   case_index = static_cast<size_t>(state.range(0));
    const auto & c          = cases.at(case_index);

    onnxruntime::spacemit::test::SpineTransposeOpBench<ActType> test(c);
    test.Run();

    state.SetLabel(c.name);

    for (auto _ : state) {
        test.Run();
    }

    state.SetItemsProcessed(state.iterations() * onnxruntime::spacemit::test::SpineOptester::ShapeSize(c.shape));
}

static void TransposeBenchSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(transpose_bench_arg_names);

    const auto cases = onnxruntime::spacemit::test::GenerateTransposeBenchCases();
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & c = cases[i];
        b->Args({ static_cast<int64_t>(i), c.threads, static_cast<int64_t>(c.shape.size()),
                  onnxruntime::spacemit::test::SpineOptester::ShapeSize(c.shape) });
    }
}

void TransposeBench_F32(benchmark::State & state) {
    TransposeBench<float>(state);
}

void TransposeBench_F16(benchmark::State & state) {
    TransposeBench<_spe_fp16_>(state);
}

void TransposeBench_S8(benchmark::State & state) {
    TransposeBench<int8_t>(state);
}

BENCHMARK(TransposeBench_F32)->Apply(TransposeBenchSize)->UseRealTime();
BENCHMARK(TransposeBench_F16)->Apply(TransposeBenchSize)->UseRealTime();
BENCHMARK(TransposeBench_S8)->Apply(TransposeBenchSize)->UseRealTime();
