// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_cast.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <string>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

namespace {

// SAM prompt encoder does Equal(label) -> Cast(to=fp16) so 0/1 masks can
// multiply fp16 embeddings. BOOL is stored as u8 in this EP.
class SpineCastOpTester : public SpineOptester {
  public:
    explicit SpineCastOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(const SpineDims & shape, const std::vector<uint8_t> & values) {
        shape_  = shape;
        values_ = values;
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * input_tensor = MakeTensor("cast_in", true, false);
            auto * cast_node    = MakeNode("Cast", "cast_node", { input_tensor }, 1);
            cast_node->AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
            auto & output_tensor = cast_node->Output(0);
            output_tensors_.push_back(&output_tensor);
            AddOutputs(&output_tensor);
            CreateExecutor();
        }

        const int64_t numel = ShapeSize(shape_);
        ASSERT_EQ(static_cast<int64_t>(values_.size()), numel);

        input_storage_ = TestAllocator::MakeUniquePtr<uint8_t>(allocator_, numel);
        for (int64_t i = 0; i < numel; ++i) {
            input_storage_.get()[i] = values_[i];
        }

        std::vector<_spe_fp16_> expected(static_cast<size_t>(numel));
        for (int64_t i = 0; i < numel; ++i) {
            expected[i] = static_cast<_spe_fp16_>(values_[i]);
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(
            "cast_in", ::spacemit::framework::OnnxTensorData(
                           ::spacemit::framework::OnnxTensorInfo(SpineDType::kUInt8, shape_), input_storage_.get()));

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        EXPECT_EQ(output_tensor.tensor_info.shape, shape_);
        EXPECT_EQ(output_tensor.tensor_info.data_type, SpineDType::kFloat16);

        auto * output_ptr = reinterpret_cast<_spe_fp16_ *>(output_tensor.GetBufferRaw());
        CheckOutput<_spe_fp16_>(output_ptr, expected.data(), numel, numel);
    }

  private:
    SpineDims                                         shape_;
    std::vector<uint8_t>                              values_;
    IAllocatorUniquePtr<uint8_t>                      input_storage_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

struct CastU8F16Case {
    std::string          name;
    int64_t              threads;
    SpineDims            shape;
    std::vector<uint8_t> values;
};

}  // namespace

static void PrintTo(const CastU8F16Case & cast_case, std::ostream * os) {
    *os << "CastU8F16Case{name=" << cast_case.name << ", threads=" << cast_case.threads
        << ", shape=" << ::testing::PrintToString(cast_case.shape) << "}";
}

class CastU8ToF16Test : public ::testing::TestWithParam<CastU8F16Case> {};

TEST_P(CastU8ToF16Test, Run) {
    const auto &      c = GetParam();
    SpineCastOpTester tester(static_cast<int>(c.threads));
    tester.SetCase(c.shape, c.values);
    tester.Run();
}

static std::vector<CastU8F16Case> GetCastU8F16Cases() {
    std::vector<uint8_t> sam_mask(1 * 1 * 256);
    for (size_t i = 0; i < sam_mask.size(); ++i) {
        sam_mask[i] = static_cast<uint8_t>(i % 2);
    }
    std::vector<uint8_t> full_u8(256);
    for (int i = 0; i < 256; ++i) {
        full_u8[i] = static_cast<uint8_t>(i);
    }
    return {
        { "BoolMask_SAMExpand_T1", 1, { 1, 1, 256 }, sam_mask },
        { "BoolMask_SAMExpand_T8", 8, { 1, 1, 256 }, sam_mask },
        { "FullU8Range_T1",        1, { 256 },       full_u8  },
        { "ScalarLike_T1",         1, { 1 },         { 1 }    },
    };
}

static std::string CastU8F16CaseName(const ::testing::TestParamInfo<CastU8F16Case> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Cast, CastU8ToF16Test, ::testing::ValuesIn(GetCastU8F16Cases()), CastU8F16CaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
