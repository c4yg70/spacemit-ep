// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_compare.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

// 比较操作的参考实现
template <typename T> inline uint8_t EqualRef(T a, T b) {
    return (a == b) ? 1 : 0;
}

template <typename T> inline uint8_t GreaterRef(T a, T b) {
    return (a > b) ? 1 : 0;
}

template <typename T> inline uint8_t GreaterOrEqualRef(T a, T b) {
    return (a >= b) ? 1 : 0;
}

template <typename T> inline uint8_t LessRef(T a, T b) {
    return (a < b) ? 1 : 0;
}

template <typename T> inline uint8_t LessOrEqualRef(T a, T b) {
    return (a <= b) ? 1 : 0;
}

template <typename T> using CompareFn = uint8_t (*)(T, T);

template <typename T> inline CompareFn<T> GetCompareFunc(const std::string & op) {
    if (op == "Equal") {
        return EqualRef<T>;
    }
    if (op == "Greater") {
        return GreaterRef<T>;
    }
    if (op == "GreaterOrEqual") {
        return GreaterOrEqualRef<T>;
    }
    if (op == "Less") {
        return LessRef<T>;
    }
    if (op == "LessOrEqual") {
        return LessOrEqualRef<T>;
    }
    return nullptr;
}

template <typename T> inline DLDataType GetDType() {
    if constexpr (std::is_same_v<T, float>) {
        return ::spacemit::core::dtype::kFloat32;
    }
    if constexpr (std::is_same_v<T, int8_t>) {
        return ::spacemit::core::dtype::kInt8;
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        return ::spacemit::core::dtype::kUInt8;
    }
    return ::spacemit::core::dtype::kUndefined;
}

// 计算广播后的输出形状
inline SpineDims BroadcastShape(const std::vector<int64_t> & a, const std::vector<int64_t> & b) {
    size_t               max_rank = std::max(a.size(), b.size());
    std::vector<int64_t> result(max_rank);

    for (size_t i = 0; i < max_rank; ++i) {
        int64_t dim_a            = (i < a.size()) ? a[a.size() - 1 - i] : 1;
        int64_t dim_b            = (i < b.size()) ? b[b.size() - 1 - i] : 1;
        result[max_rank - 1 - i] = std::max(dim_a, dim_b);
    }
    return result;
}

// 计算广播索引
inline int64_t BroadcastIndex(int64_t out_idx, const SpineDims & out_shape, const SpineDims & in_shape) {
    size_t out_rank = out_shape.size();
    size_t in_rank  = in_shape.size();

    std::vector<int64_t> out_coords(out_rank);
    int64_t              tmp = out_idx;
    for (int i = (int) out_rank - 1; i >= 0; --i) {
        out_coords[i] = tmp % out_shape[i];
        tmp /= out_shape[i];
    }

    int64_t in_idx = 0;
    int64_t stride = 1;
    for (int i = (int) in_rank - 1; i >= 0; --i) {
        int64_t out_dim_idx = i + (int) (out_rank - in_rank);
        int64_t coord       = (out_dim_idx >= 0) ? out_coords[out_dim_idx] : 0;
        if (in_shape[i] == 1) {
            coord = 0;
        }
        in_idx += coord * stride;
        stride *= in_shape[i];
    }
    return in_idx;
}

}  // namespace

template <typename T> class SpineCompareOpTester : public SpineOptester {
  public:
    explicit SpineCompareOpTester(int64_t threads = 1) : SpineOptester(threads) {}

    void SetCase(const std::string & op_type, const SpineDims & x_shape, const SpineDims & y_shape) {
        op_type_   = op_type;
        x_shape_   = x_shape;
        y_shape_   = y_shape;
        out_shape_ = BroadcastShape(x_shape, y_shape);
    }

    void BuildGraph() {
        SetName("Compare_UT");

        X_t_ = MakeTensor("X", true, false);
        Y_t_ = MakeTensor("Y", true, false);
        AddInputs(X_t_);
        AddInputs(Y_t_);

        node_  = MakeNode(op_type_, op_type_ + "_node", { X_t_, Y_t_ }, 1);
        Out_t_ = &(node_->Output(0));
        AddOutputs(Out_t_);
        output_name_ = Out_t_->Name();

        CreateExecutor();
    }

    void GenerateRandomInputs() {
        if constexpr (std::is_same_v<T, float>) {
            GenerateRandom(X_, x_shape_, -10.0f, 10.0f);
            GenerateRandom(Y_, y_shape_, -10.0f, 10.0f);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            GenerateRandom(X_, x_shape_, (int8_t) -128, (int8_t) 127);
            GenerateRandom(Y_, y_shape_, (int8_t) -128, (int8_t) 127);
        } else {
            GenerateRandom(X_, x_shape_, (uint8_t) 0, (uint8_t) 255);
            GenerateRandom(Y_, y_shape_, (uint8_t) 0, (uint8_t) 255);
        }
    }

    void GenerateSpecialInputs(int mode) {
        int64_t x_numel = ShapeSize(x_shape_);
        int64_t y_numel = ShapeSize(y_shape_);

        if (!X_.data_) {
            X_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, x_numel));
        }
        if (!Y_.data_) {
            Y_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, y_numel));
        }
        X_.shape_ = x_shape_;
        Y_.shape_ = y_shape_;

        T * x_ptr = X_.data_.get();
        T * y_ptr = Y_.data_.get();

        switch (mode) {
            case 0:  // 全相等
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i % 10);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(i % 10);
                }
                break;
            case 1:  // X全大于Y
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(50);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(10);
                }
                break;
            case 2:  // X全小于Y
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(10);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(50);
                }
                break;
            case 3:  // 交替模式
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>((i % 2 == 0) ? i : i + 1);
                }
                break;
            case 4:  // 边界值 (仅对整数类型有意义)
                if constexpr (std::is_same_v<T, int8_t>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = (i % 3 == 0) ? -128 : ((i % 3 == 1) ? 0 : 127);
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = (i % 3 == 0) ? -128 : ((i % 3 == 1) ? 0 : 127);
                    }
                } else if constexpr (std::is_same_v<T, uint8_t>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = (i % 2 == 0) ? 0 : 255;
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = (i % 2 == 0) ? 0 : 255;
                    }
                } else {
                    // float: 使用特殊值
                    for (int64_t i = 0; i < x_numel; ++i) {
                        if (i % 4 == 0) {
                            x_ptr[i] = 0.0f;
                        } else if (i % 4 == 1) {
                            x_ptr[i] = -0.0f;
                        } else if (i % 4 == 2) {
                            x_ptr[i] = std::numeric_limits<float>::max();
                        } else {
                            x_ptr[i] = std::numeric_limits<float>::lowest();
                        }
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        if (i % 4 == 0) {
                            y_ptr[i] = 0.0f;
                        } else if (i % 4 == 1) {
                            y_ptr[i] = -0.0f;
                        } else if (i % 4 == 2) {
                            y_ptr[i] = std::numeric_limits<float>::max();
                        } else {
                            y_ptr[i] = std::numeric_limits<float>::lowest();
                        }
                    }
                }
                break;
            case 5:  // 负数 (仅对有符号类型)
                if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, float>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = static_cast<T>(-50 + (i % 100));
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = static_cast<T>(-50 + ((i + 1) % 100));
                    }
                } else {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = static_cast<T>(i % 256);
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = static_cast<T>((i + 1) % 256);
                    }
                }
                break;
            default:
                GenerateRandomInputs();
                break;
        }
    }

    void ComputeRef() {
        int64_t out_numel = ShapeSize(out_shape_);
        if (!Out_ref_.data_) {
            Out_ref_.data_ = std::move(TestAllocator::MakeUniquePtr<uint8_t>(allocator_, out_numel));
        }
        Out_ref_.shape_ = out_shape_;

        const T * x_ptr   = X_.data_.get();
        const T * y_ptr   = Y_.data_.get();
        uint8_t * out_ptr = Out_ref_.data_.get();

        auto cmp_fn = GetCompareFunc<T>(op_type_);
        ASSERT_NE(cmp_fn, nullptr) << "Unknown op: " << op_type_;

        for (int64_t i = 0; i < out_numel; ++i) {
            int64_t x_idx = BroadcastIndex(i, out_shape_, x_shape_);
            int64_t y_idx = BroadcastIndex(i, out_shape_, y_shape_);
            out_ptr[i]    = cmp_fn(x_ptr[x_idx], y_ptr[y_idx]);
        }
    }

    void RunOnce(bool use_random, int special_mode = 0) {
        if (use_random) {
            GenerateRandomInputs();
        } else {
            GenerateSpecialInputs(special_mode);
        }
        ComputeRef();

        const auto    dtype   = GetDType<T>();
        const int64_t x_numel = ShapeSize(x_shape_);
        const int64_t y_numel = ShapeSize(y_shape_);
        const size_t  x_bytes = (size_t) x_numel * ::spacemit::core::DTypeBytes(dtype);
        const size_t  y_bytes = (size_t) y_numel * ::spacemit::core::DTypeBytes(dtype);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data["X"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, x_shape_), nullptr);
        input_data["X"].SetBufferRaw((void *) X_.data_.get(), x_bytes);

        input_data["Y"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, y_shape_), nullptr);
        input_data["Y"].SetBufferRaw((void *) Y_.data_.get(), y_bytes);

        Execute(input_data, output_data);

        auto it = output_data.find(output_name_);
        ASSERT_TRUE(it != output_data.end()) << "Output not found: " << output_name_;

        auto &          out     = it->second;
        const uint8_t * out_ptr = out.GetBuffer<uint8_t>();
        const uint8_t * ref_ptr = Out_ref_.data_.get();

        const int64_t out_size = out.tensor_info.ElementCount();
        const int64_t ref_size = ShapeSize(Out_ref_.shape_);

        CheckOutput<uint8_t>(out_ptr, ref_ptr, out_size, ref_size, 0, 0);
    }

  private:
    std::string op_type_;
    SpineDims   x_shape_;
    SpineDims   y_shape_;
    SpineDims   out_shape_;

    ::spacemit::framework::SpineTensor * X_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Y_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Out_t_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
    std::string                          output_name_;

    FloatTensor<T>       X_;
    FloatTensor<T>       Y_;
    FloatTensor<uint8_t> Out_ref_;
};

// 测试参数: (op_idx, x_shape_idx, y_shape_idx, threads, input_mode)
// op_idx: 0=Equal, 1=Greater, 2=GreaterOrEqual, 3=Less, 4=LessOrEqual
// input_mode: 0=random, 1-6=special modes
using CompareParam = std::tuple<int, int, int, int64_t, int>;

static const std::vector<std::string> & GetOpNames() {
    static const std::vector<std::string> ops = { "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual" };
    return ops;
}

// 形状配置：覆盖各种广播场景
static const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> & GetShapeConfigs() {
    static const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> configs = {
        // 基本形状 - 相同shape
        { { 1 },                { 1 }                }, // 0: 标量
        { { 4 },                { 4 }                }, // 1: 1D小
        { { 17 },               { 17 }               }, // 2: 1D非对齐
        { { 128 },              { 128 }              }, // 3: 1D大(SIMD)
        { { 256 },              { 256 }              }, // 4: 1D更大
        { { 2, 3 },             { 2, 3 }             }, // 5: 2D
        { { 2, 2, 2 },          { 2, 2, 2 }          }, // 6: 3D
        { { 2, 2, 2, 2 },       { 2, 2, 2, 2 }       }, // 7: 4D
        { { 2, 2, 2, 2, 2 },    { 2, 2, 2, 2, 2 }    }, // 8: 5D
        { { 2, 2, 2, 2, 2, 2 }, { 2, 2, 2, 2, 2, 2 } }, // 9: 6D

                                                         // 标量广播
        { { 4 },                { 1 }                }, // 10: 标量广播到1D
        { { 1 },                { 4 }                }, // 11: 反向
        { { 2, 3, 4 },          { 1 }                }, // 12: 标量广播到3D
        { { 1 },                { 2, 3, 4 }          }, // 13: 反向

                                 // 最后一维广播
        { { 2, 3, 4 },          { 2, 3, 1 }          }, // 14: 最后维=1
        { { 2, 3, 1 },          { 2, 3, 4 }          }, // 15: 反向

                                       // 第一维广播
        { { 1, 3, 4 },          { 2, 3, 4 }          }, // 16: 第一维=1
        { { 2, 3, 4 },          { 1, 3, 4 }          }, // 17: 反向

                                       // 中间维广播
        { { 2, 1, 4 },          { 2, 3, 4 }          }, // 18: 中间维=1
        { { 2, 3, 4 },          { 2, 1, 4 }          }, // 19: 反向

                                       // 多维同时广播
        { { 1, 1, 4 },          { 2, 3, 4 }          }, // 20: 多个1维
        { { 2, 3, 4 },          { 1, 1, 4 }          }, // 21: 反向
        { { 1, 3, 1 },          { 2, 3, 4 }          }, // 22: 间隔1维

                                       // 不同rank广播
        { { 4 },                { 2, 3, 4 }          }, // 23: 1D到3D
        { { 2, 3, 4 },          { 4 }                }, // 24: 反向
        { { 3, 4 },             { 2, 3, 4 }          }, // 25: 2D到3D
        { { 2, 3, 4 },          { 3, 4 }             }, // 26: 反向
        { { 2, 3 },             { 2, 2, 3 }          }, // 27: 2D到3D(前面加维度)

                                    // 行/列广播
        { { 2, 1 },             { 2, 4 }             }, // 28: 行向量广播
        { { 1, 4 },             { 2, 4 }             }, // 29: 列向量广播
        { { 2, 3 },             { 2, 1 }             }, // 30: 到行向量
        { { 2, 3 },             { 1, 3 }             }, // 31: 到列向量

                                 // 复杂广播
        { { 2, 1, 3, 1 },       { 2, 4, 3, 5 }       }, // 32: 复杂间隔
        { { 1, 4, 1, 5 },       { 2, 4, 3, 5 }       }, // 33: 复杂间隔2
        { { 3, 1, 5 },          { 3, 4, 5 }          }, // 34: 中间维扩展

                                             // 大尺寸测试
        { { 16, 16 },           { 16, 16 }           }, // 35: 中等2D
        { { 32, 32 },           { 32, 32 }           }, // 36: 较大2D
        { { 4, 8, 16 },         { 4, 8, 16 }         }, // 37: 较大3D
        { { 4, 8, 16 },         { 1 }                }, // 38: 大张量标量广播
        { { 4, 8, 16 },         { 16 }               }, // 39: 大张量最后维广播
        { { 4, 8, 16 },         { 1, 1, 16 }         }, // 40: 大张量多维广播

                                         // 边界尺寸
        { { 1, 1, 1, 1 },       { 1, 1, 1, 1 }       }, // 41: 全1形状
        { { 1, 1, 1, 1 },       { 2, 3, 4, 5 }       }, // 42: 全1广播
        { { 7 },                { 7 }                }, // 43: 素数
        { { 17, 19 },           { 17, 19 }           }, // 44: 素数2D
        { { 17, 19 },           { 1, 19 }            }, // 45: 素数广播
    };
    return configs;
}

static std::vector<CompareParam> GenerateCompareTestCases() {
    std::vector<CompareParam> cases;

    const auto &               ops           = GetOpNames();
    const auto &               shapes        = GetShapeConfigs();
    const std::vector<int64_t> threads_range = { 1, 2, 4 };
    const std::vector<int>     input_modes   = { 0, 1, 2, 3, 4, 5 };  // 0=random, 1-5=special

    for (int op_idx = 0; op_idx < (int) ops.size(); ++op_idx) {
        for (int shape_idx = 0; shape_idx < (int) shapes.size(); ++shape_idx) {
            for (auto threads : threads_range) {
                // 随机输入: 每个配置测试
                cases.emplace_back(op_idx, shape_idx, 0, threads, 0);

                // 特殊输入: 只对部分形状测试，避免用例爆炸
                if (shape_idx < 10 || shape_idx % 5 == 0) {
                    for (int mode = 1; mode <= 5; ++mode) {
                        if (threads == 1) {  // 特殊模式只用单线程
                            cases.emplace_back(op_idx, shape_idx, 0, threads, mode);
                        }
                    }
                }
            }
        }
    }
    return cases;
}

static std::string GenerateCompareTestCaseName(const ::testing::TestParamInfo<CompareParam> & info) {
    auto op_idx    = std::get<0>(info.param);
    auto shape_idx = std::get<1>(info.param);
    auto threads   = std::get<3>(info.param);
    auto mode      = std::get<4>(info.param);

    const auto & ops    = GetOpNames();
    const auto & shapes = GetShapeConfigs();

    auto shape_to_str = [](const std::vector<int64_t> & s) {
        std::string r;
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0) {
                r += "x";
            }
            r += std::to_string(s[i]);
        }
        return r;
    };

    return ops[op_idx] + "_X" + shape_to_str(shapes[shape_idx].first) + "_Y" + shape_to_str(shapes[shape_idx].second) +
           "_T" + std::to_string(threads) + "_M" + std::to_string(mode);
}

template <typename T> class CompareTestSuite : public ::testing::TestWithParam<CompareParam> {
  protected:
    void SetUp() override {
        int     op_idx, shape_idx, unused;
        int64_t threads;
        int     input_mode;
        std::tie(op_idx, shape_idx, unused, threads, input_mode) = GetParam();

        const auto & ops    = GetOpNames();
        const auto & shapes = GetShapeConfigs();

        SpineCompareOpTester<T> tester(threads);
        tester.SetCase(ops[op_idx], shapes[shape_idx].first, shapes[shape_idx].second);
        tester.BuildGraph();

        // 运行多次以增加覆盖
        int num_runs = (input_mode == 0) ? 3 : 1;
        for (int i = 0; i < num_runs; ++i) {
            tester.RunOnce(input_mode == 0, input_mode);
        }
    }
};

using CompareF32Test = CompareTestSuite<float>;
using CompareS8Test  = CompareTestSuite<int8_t>;
using CompareU8Test  = CompareTestSuite<uint8_t>;

TEST_P(CompareF32Test, _) {}

TEST_P(CompareS8Test, _) {}

TEST_P(CompareU8Test, _) {}

INSTANTIATE_TEST_SUITE_P(CompareTest,
                         CompareF32Test,
                         ::testing::ValuesIn(GenerateCompareTestCases()),
                         GenerateCompareTestCaseName);

INSTANTIATE_TEST_SUITE_P(CompareTest,
                         CompareS8Test,
                         ::testing::ValuesIn(GenerateCompareTestCases()),
                         GenerateCompareTestCaseName);

INSTANTIATE_TEST_SUITE_P(CompareTest,
                         CompareU8Test,
                         ::testing::ValuesIn(GenerateCompareTestCases()),
                         GenerateCompareTestCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
