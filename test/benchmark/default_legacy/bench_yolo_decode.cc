// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// DefaultImpl benchmark for the YoloDecode operator: the five-input schema the
// EP dispatches through `SpineYoloDecoderImpl`, not the tile compiler's
// six-input `pd_op.yolo_decode` (that one is benchmarked by
// `test/benchmark/contrib_ops`).
//
// The fixture is the one `test/unit_test/yolo_decoder_op_test.cc` validates, so
// these numbers describe the operator that test covers. Preparation (graph,
// executor, workspace) happens once per benchmark function; the timed loop is
// `Predict` alone, which is what a model pays per inference.
//
// Shapes: yolov8n/s/m all emit `[1, 4 * 16 + 80, 8400]`; the batched row
// exercises the batch axis the operator partitions over. `bbox_only` drops the
// class channels (num_class = 0), which removes every sigmoid call and leaves
// the DFL and box stages -- a diagnostic row for attributing cost between the
// two halves of the operator.

#include <benchmark/benchmark.h>

#include "unit_test/test_ops.h"

namespace onnxruntime {
namespace spacemit {

namespace test {
namespace {

const std::vector<std::string> yolo_decode_arg_names = { "Batch", "NumClass", "RegMax", "Width", "Threads" };

template <typename ActType> class SpineYoloDecoderBench : public SpineOptester {
  public:
    explicit SpineYoloDecoderBench(int64_t threads) : SpineOptester(threads) {}

    void SetShape(int64_t batch, int64_t num_class, int64_t reg_max, int64_t width) {
        batch_     = batch;
        num_class_ = num_class;
        reg_max_   = reg_max;
        width_     = width;
    }

    // Everything that is not the operator itself: tensors, the graph, the
    // executor and the prepared workspace.
    void Prepare() {
        GenerateRandom(class_bbox_raw_, { batch_, num_class_ + 4 * reg_max_, width_ }, static_cast<ActType>(-2.0f),
                       static_cast<ActType>(2.0f));
        GenerateRandom(dfl_decode_weight_, { reg_max_ }, static_cast<ActType>(0.0f),
                       static_cast<ActType>(reg_max_ - 1));
        GenerateRandom(left_top_offset_, { 1, 2, width_ }, static_cast<ActType>(0.0f), static_cast<ActType>(32.0f));
        GenerateRandom(right_bottom_offset_, { 1, 2, width_ }, static_cast<ActType>(0.0f), static_cast<ActType>(32.0f));
        GenerateRandom(grid_restore_scale_, { 1, width_ }, static_cast<ActType>(0.5f), static_cast<ActType>(4.0f));

        auto * class_bbox_raw_tensor      = MakeTensor("class_bbox_raw", true, false);
        auto * dfl_decode_weight_tensor   = MakeTensor("dfl_decode_weight", true, false);
        auto * left_top_offset_tensor     = MakeTensor("left_top_offset", true, false);
        auto * right_bottom_offset_tensor = MakeTensor("right_bottom_offset", true, false);
        auto * grid_restore_scale_tensor  = MakeTensor("grid_restore_scale", true, false);

        auto * node = MakeNode("YoloDecode", "YoloDecoderNode",
                               { class_bbox_raw_tensor, dfl_decode_weight_tensor, left_top_offset_tensor,
                                 right_bottom_offset_tensor, grid_restore_scale_tensor },
                               1);
        node->AddAttribute("num_class", static_cast<int>(num_class_));
        node->AddAttribute("reg_max", static_cast<int>(reg_max_));

        auto & output_tensor = node->Output(0);
        AddOutputs(&output_tensor);

        CreateExecutor();

        const auto dtype =
            std::is_same_v<ActType, float> ? ::spacemit::core::dtype::kFloat32 : ::spacemit::core::dtype::kFloat16;
        inputs_.emplace(
            class_bbox_raw_tensor->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, class_bbox_raw_.shape_),
                                                  class_bbox_raw_.data_.get()));
        inputs_.emplace(dfl_decode_weight_tensor->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(dtype, dfl_decode_weight_.shape_),
                            dfl_decode_weight_.data_.get()));
        inputs_.emplace(
            left_top_offset_tensor->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, left_top_offset_.shape_),
                                                  left_top_offset_.data_.get()));
        inputs_.emplace(right_bottom_offset_tensor->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(dtype, right_bottom_offset_.shape_),
                            right_bottom_offset_.data_.get()));
        inputs_.emplace(grid_restore_scale_tensor->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(dtype, grid_restore_scale_.shape_),
                            grid_restore_scale_.data_.get()));
        PrepareForPredict(inputs_, outputs_);
    }

    void RunOnce() { RunPredictOnly(inputs_); }

  private:
    int64_t batch_{ 1 };
    int64_t num_class_{ 80 };
    int64_t reg_max_{ 16 };
    int64_t width_{ 8400 };

    FloatTensor<ActType> class_bbox_raw_;
    FloatTensor<ActType> dfl_decode_weight_;
    FloatTensor<ActType> left_top_offset_;
    FloatTensor<ActType> right_bottom_offset_;
    FloatTensor<ActType> grid_restore_scale_;

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> outputs_;
};

template <typename ActType> void RunYoloDecode(benchmark::State & state) {
    SpineYoloDecoderBench<ActType> bench(state.range(4));
    bench.SetShape(state.range(0), state.range(1), state.range(2), state.range(3));
    bench.Prepare();

    for (auto _ : state) {
        bench.RunOnce();
    }
}

void YoloDecodeF32(benchmark::State & state) {
    RunYoloDecode<float>(state);
}

void YoloDecodeF16(benchmark::State & state) {
    RunYoloDecode<_spe_fp16_>(state);
}

void YoloDecodeSizes(benchmark::internal::Benchmark * b) {
    b->ArgNames(yolo_decode_arg_names);
    b->Args({ 1, 80, 16, 8400, 1 });
    b->Args({ 1, 80, 16, 8400, 4 });
    b->Args({ 1, 80, 16, 8400, 8 });
    b->Args({ 4, 80, 16, 8400, 8 });
    // Diagnostic rows. `NumClass:0` drops every sigmoid call and leaves the DFL
    // and box stages, which attributes cost between the two halves of the
    // operator. `Width:8` keeps the graph and the executor identical but removes
    // 99.9% of the work, so it measures what `Predict` costs on its own -- the
    // number to subtract before comparing against a bare operator call.
    b->Args({ 1, 0, 16, 8400, 8 });
    b->Args({ 1, 80, 16, 8, 8 });
}

}  // namespace
}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

BENCHMARK(onnxruntime::spacemit::test::YoloDecodeF32)
    ->Apply(onnxruntime::spacemit::test::YoloDecodeSizes)
    ->UseRealTime();
BENCHMARK(onnxruntime::spacemit::test::YoloDecodeF16)
    ->Apply(onnxruntime::spacemit::test::YoloDecodeSizes)
    ->UseRealTime();
