// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_einsum.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <string>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

template <typename T> DLDataType GetDType() {
    if constexpr (std::is_same_v<T, float>) {
        return ::spacemit::core::dtype::kFloat32;
    }
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    }
    return ::spacemit::core::dtype::kUndefined;
}

}  // namespace

struct EinsumCase {
    const char * name;
    int          threads;
    std::string  equation;
    SpineDims    lhs_shape;
    SpineDims    rhs_shape;
};

// DA3 RoPE Einsum is a 1-D outer product pulled into EP subgraphs.
template <typename ActType> class SpineEinsumOpTester : public SpineOptester {
  public:
    explicit SpineEinsumOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetCase(const EinsumCase & c) {
        equation_  = c.equation;
        lhs_shape_ = c.lhs_shape;
        rhs_shape_ = c.rhs_shape;
    }

    void GenerateSequentialInput() {
        const int64_t lhs_n = ShapeSize(lhs_shape_);
        const int64_t rhs_n = ShapeSize(rhs_shape_);
        lhs_data_           = TestAllocator::MakeUniquePtr<ActType>(allocator_, lhs_n);
        rhs_data_           = TestAllocator::MakeUniquePtr<ActType>(allocator_, rhs_n);
        for (int64_t i = 0; i < lhs_n; ++i) {
            lhs_data_.get()[i] = static_cast<ActType>((i % 7) + 1);
        }
        for (int64_t i = 0; i < rhs_n; ++i) {
            rhs_data_.get()[i] = static_cast<ActType>((i % 5) - 2);
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * lhs_tensor = MakeTensor("A", true, false);
            auto * rhs_tensor = MakeTensor("B", true, false);

            auto * node = MakeNode("Einsum", "einsum_node", { lhs_tensor, rhs_tensor }, 1);
            node->AddAttribute("equation", equation_);
            auto & y_tensor = node->Output(0);
            AddOutputs(&y_tensor);
            output_name_ = y_tensor.Name();
            lhs_name_    = lhs_tensor->Name();
            rhs_name_    = rhs_tensor->Name();
            CreateExecutor();
        }

        const int64_t lhs_n = ShapeSize(lhs_shape_);
        const int64_t rhs_n = ShapeSize(rhs_shape_);
        SpineDims     out_shape{ lhs_n, rhs_n };
        expected_.resize(static_cast<size_t>(lhs_n * rhs_n));
        for (int64_t i = 0; i < lhs_n; ++i) {
            for (int64_t j = 0; j < rhs_n; ++j) {
                expected_[static_cast<size_t>(i * rhs_n + j)] = static_cast<ActType>(
                    static_cast<float>(lhs_data_.get()[i]) * static_cast<float>(rhs_data_.get()[j]));
            }
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(
            lhs_name_, ::spacemit::framework::OnnxTensorData(
                           ::spacemit::framework::OnnxTensorInfo(GetDType<ActType>(), lhs_shape_), lhs_data_.get()));
        input_data.emplace(
            rhs_name_, ::spacemit::framework::OnnxTensorData(
                           ::spacemit::framework::OnnxTensorInfo(GetDType<ActType>(), rhs_shape_), rhs_data_.get()));

        Execute(input_data, output_data);

        ASSERT_TRUE(output_data.find(output_name_) != output_data.end());
        auto & output_tensor = output_data.find(output_name_)->second;
        EXPECT_EQ(output_tensor.tensor_info.shape, out_shape);
        CheckOutput<ActType>(reinterpret_cast<ActType *>(output_tensor.GetBufferRaw()), expected_.data(),
                             ShapeSize(out_shape), ShapeSize(out_shape), 1e-5, 1e-3);
    }

  private:
    std::string                  equation_;
    SpineDims                    lhs_shape_;
    SpineDims                    rhs_shape_;
    std::string                  output_name_;
    std::string                  lhs_name_;
    std::string                  rhs_name_;
    IAllocatorUniquePtr<ActType> lhs_data_;
    IAllocatorUniquePtr<ActType> rhs_data_;
    std::vector<ActType>         expected_;
};

template <typename ActType> class EinsumTestSuite : public ::testing::TestWithParam<EinsumCase> {};

using EinsumF32Test = EinsumTestSuite<float>;
using EinsumF16Test = EinsumTestSuite<_spe_fp16_>;

template <typename ActType> void RunEinsumCase(const EinsumCase & c) {
    SpineEinsumOpTester<ActType> tester(c.threads);
    tester.SetCase(c);
    tester.GenerateSequentialInput();
    tester.Run();
}

TEST_P(EinsumF32Test, OuterProduct) {
    RunEinsumCase<float>(GetParam());
}

TEST_P(EinsumF16Test, OuterProduct) {
    RunEinsumCase<_spe_fp16_>(GetParam());
}

static std::vector<EinsumCase> GetEinsumCases() {
    return {
        { "RopeIJ_T1", 1, "i,j->ij", { 37 }, { 8 }  },
        { "RopeIJ_T4", 4, "i,j->ij", { 37 }, { 8 }  },
        { "HeadMD_T1", 1, "m,d->md", { 16 }, { 32 } },
        { "HeadMD_T2", 2, "m,d->md", { 1 },  { 4 }  },
    };
}

static std::string EinsumCaseName(const ::testing::TestParamInfo<EinsumCase> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Einsum, EinsumF32Test, ::testing::ValuesIn(GetEinsumCases()), EinsumCaseName);
INSTANTIATE_TEST_SUITE_P(Einsum, EinsumF16Test, ::testing::ValuesIn(GetEinsumCases()), EinsumCaseName);

TEST(EinsumEquation, OuterProductIsClaimed) {
    EXPECT_TRUE(::spacemit::operators::IsEinsumOuterProductEquation("i,j->ij"));
    EXPECT_TRUE(::spacemit::operators::IsEinsumOuterProductEquation("m,d->md"));
    EXPECT_TRUE(::spacemit::operators::IsEinsumOuterProductEquation(" i , j -> ij "));
}

TEST(EinsumEquation, NonOuterProductStaysOnCpu) {
    // Equations from stgcn / yolov8s-worldv2 / yoloe-v8s-seg must not be claimed.
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("nkctv,kvw->nctw"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("bmchw,bnmc->bmhwn"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("bchw,bkc->bkhw"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation(""));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i,j"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i,i->ii"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("ij,k->ijk"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i,j->ji"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i,...->i..."));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i->i"));
    EXPECT_FALSE(::spacemit::operators::IsEinsumOuterProductEquation("i,j,k->ijk"));
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
