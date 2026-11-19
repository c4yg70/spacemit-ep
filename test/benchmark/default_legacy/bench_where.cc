// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "../bench_util.h"
#include "backend/default_legacy/spine_where.h"
#include "unit_test/test_ops.h"
static const std::vector<std::string> Where_arg_names = { "N", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineWhereOpBench : public SpineOptester {
  public:
    SpineWhereOpBench(const SpineDims & shape,  //
                      int64_t           num_threads) :
        SpineOptester(num_threads) {
        GenerateBoolTensor(Condition_, { shape[0] });
        GenerateRandom(X_, { shape[0] }, static_cast<ActType>(-10), static_cast<ActType>(10));
        GenerateRandom(Y_, { shape[0] }, static_cast<ActType>(-10), static_cast<ActType>(10));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            // 准备输入tensor
            auto * condition_in_tensor = MakeTensor("condition", true, false);
            auto * x_in_tensor         = MakeTensor("x", true, false);
            auto * y_in_tensor         = MakeTensor("y", true, false);
            input_tensors.push_back(condition_in_tensor);
            input_tensors.push_back(x_in_tensor);
            input_tensors.push_back(y_in_tensor);

            // 创建计算节点，三个输入一个输出
            auto * where_node = MakeNode("Where", "where_node", { condition_in_tensor, x_in_tensor, y_in_tensor }, 1);

            // 拿到输出tensor
            auto & output_tensor = where_node->Output(0);
            output_tensors.push_back(&output_tensor);
            AddOutputs(&output_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        // 把tensor数据放入map中
        input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                         ::spacemit::framework::OnnxTensorInfo(
                                                             ::spacemit::core::dtype::kUInt8, Condition_.shape_),
                                                         Condition_.data_.get()));
        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(input_tensors[1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, X_.shape_),
                                   X_.data_.get()));
            input_data.emplace(input_tensors[2]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, Y_.shape_),
                                   Y_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kInt8, Condition_.shape_),
                                                             Condition_.data_.get()));
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, X_.shape_), X_.data_.get()));
            input_data.emplace(
                input_tensors[2]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, Y_.shape_), Y_.data_.get()));
        }

        // 推理
        Execute(input_data, output_data);
    }

    void GenerateBoolTensor(FloatTensor<bool> & tensor, const SpineDims & shape) {
        int64_t shape_size = ShapeSize(shape);

        if (tensor.data_ == nullptr) {
            tensor.data_ = std::move(TestAllocator::MakeUniquePtr<bool>(allocator_, shape_size));
        }

        tensor.shape_      = shape;
        auto * tensor_data = tensor.data_.get();
        for (size_t n = 0; n < shape_size; n++) {
            tensor_data[n] = static_cast<bool>(n % 2);
        }
    }

  private:
    std::string op_type_;

    FloatTensor<bool>    Condition_;
    FloatTensor<ActType> X_;
    FloatTensor<ActType> Y_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

static void WhereSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(Where_arg_names);
    // Args for  "N", "Threads"

    b->Args({ 32, 1 });
    b->Args({ 32, 2 });
    b->Args({ 32, 4 });

    b->Args({ 64, 1 });
    b->Args({ 64, 2 });
    b->Args({ 64, 4 });

    b->Args({ 128, 1 });
    b->Args({ 128, 2 });
    b->Args({ 128, 4 });

    b->Args({ 256, 1 });
    b->Args({ 256, 2 });
    b->Args({ 256, 4 });

    b->Args({ 512, 1 });
    b->Args({ 512, 2 });
    b->Args({ 512, 4 });

    b->Args({ 1024, 1 });
    b->Args({ 1024, 2 });
    b->Args({ 1024, 4 });

    b->Args({ 2048, 1 });
    b->Args({ 2048, 2 });
    b->Args({ 2048, 4 });
}

void WhereBench_F32(benchmark::State & state) {
    // N是shape size
    const int64_t                                         N       = static_cast<int64_t>(state.range(0));
    const int                                             threads = static_cast<int>(state.range(1));
    onnxruntime::spacemit::test::SpineWhereOpBench<float> test({ N }, threads);
    test.Run();

    for (auto _ : state) {
        test.Run();
    }
}

void WhereBench_S8(benchmark::State & state) {
    // N是shape size
    const int64_t                                          N       = static_cast<int64_t>(state.range(0));
    const int                                              threads = static_cast<int>(state.range(1));
    onnxruntime::spacemit::test::SpineWhereOpBench<int8_t> test({ N }, threads);
    test.Run();

    for (auto _ : state) {
        test.Run();
    }
}

BENCHMARK(WhereBench_F32)->Apply(WhereSize)->UseRealTime();
BENCHMARK(WhereBench_S8)->Apply(WhereSize)->UseRealTime();
