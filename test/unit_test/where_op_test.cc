// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/spine_where.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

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
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return ::spacemit::core::dtype::kFloat16;
    }
    return ::spacemit::core::dtype::kUndefined;
}

// 计算多个shape广播后的输出形状
inline SpineDims BroadcastShape(const std::vector<int64_t> & a,
                                const std::vector<int64_t> & b,
                                const std::vector<int64_t> & c) {
    size_t               max_rank = std::max({ a.size(), b.size(), c.size() });
    std::vector<int64_t> result(max_rank);

    for (size_t i = 0; i < max_rank; ++i) {
        int64_t dim_a            = (i < a.size()) ? a[a.size() - 1 - i] : 1;
        int64_t dim_b            = (i < b.size()) ? b[b.size() - 1 - i] : 1;
        int64_t dim_c            = (i < c.size()) ? c[c.size() - 1 - i] : 1;
        result[max_rank - 1 - i] = std::max({ dim_a, dim_b, dim_c });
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

// Where参考实现: output[i] = condition[i] ? x[i] : y[i]
template <typename T> inline T WhereRef(bool cond, T x, T y) {
    return cond ? x : y;
}

}  // namespace

template <typename T> class SpineWhereOpTester : public SpineOptester {
  public:
    explicit SpineWhereOpTester(int64_t threads = 1) : SpineOptester(threads) {}

    void SetCase(const SpineDims & cond_shape, const SpineDims & x_shape, const SpineDims & y_shape) {
        cond_shape_ = cond_shape;
        x_shape_    = x_shape;
        y_shape_    = y_shape;
        out_shape_  = BroadcastShape(cond_shape, x_shape, y_shape);
    }

    void BuildGraph() {
        SetName("Where_UT");

        Cond_t_ = MakeTensor("condition", true, false);
        X_t_    = MakeTensor("x", true, false);
        Y_t_    = MakeTensor("y", true, false);
        AddInputs(Cond_t_);
        AddInputs(X_t_);
        AddInputs(Y_t_);

        node_  = MakeNode("Where", "where_node", { Cond_t_, X_t_, Y_t_ }, 1);
        Out_t_ = &(node_->Output(0));
        AddOutputs(Out_t_);
        output_name_ = Out_t_->Name();

        CreateExecutor();
    }

    void GenerateRandomInputs() {
        int64_t cond_numel = ShapeSize(cond_shape_);
        if (!Cond_.data_) {
            Cond_.data_ = std::move(TestAllocator::MakeUniquePtr<bool>(allocator_, cond_numel));
        }
        Cond_.shape_    = cond_shape_;
        bool * cond_ptr = Cond_.data_.get();
        for (int64_t i = 0; i < cond_numel; ++i) {
            cond_ptr[i] = (rand() % 2) != 0;
        }

        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>) {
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
        int64_t cond_numel = ShapeSize(cond_shape_);
        int64_t x_numel    = ShapeSize(x_shape_);
        int64_t y_numel    = ShapeSize(y_shape_);

        if (!Cond_.data_) {
            Cond_.data_ = std::move(TestAllocator::MakeUniquePtr<bool>(allocator_, cond_numel));
        }
        if (!X_.data_) {
            X_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, x_numel));
        }
        if (!Y_.data_) {
            Y_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, y_numel));
        }
        Cond_.shape_ = cond_shape_;
        X_.shape_    = x_shape_;
        Y_.shape_    = y_shape_;

        bool * cond_ptr = Cond_.data_.get();
        T *    x_ptr    = X_.data_.get();
        T *    y_ptr    = Y_.data_.get();

        switch (mode) {
            case 0:  // 全True
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = true;
                }
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i + 1);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(100 + i);
                }
                break;
            case 1:  // 全False
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = false;
                }
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i + 1);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(100 + i);
                }
                break;
            case 2:  // 交替True/False
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = (i % 2 == 0);
                }
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(i + 50);
                }
                break;
            case 3:  // 块状True/False (每4个一组)
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = ((i / 4) % 2 == 0);
                }
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(i % 10);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(90 + (i % 10));
                }
                break;
            case 4:  // 边界值
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = (i % 3 != 0);
                }
                if constexpr (std::is_same_v<T, int8_t>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = (i % 3 == 0) ? -128 : ((i % 3 == 1) ? 0 : 127);
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = (i % 3 == 0) ? 127 : ((i % 3 == 1) ? 0 : -128);
                    }
                } else if constexpr (std::is_same_v<T, uint8_t>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = (i % 2 == 0) ? 0 : 255;
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = (i % 2 == 0) ? 255 : 0;
                    }
                } else {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        if (i % 4 == 0) {
                            x_ptr[i] = static_cast<T>(0.0f);
                        } else if (i % 4 == 1) {
                            x_ptr[i] = static_cast<T>(-0.0f);
                        } else if (i % 4 == 2) {
                            x_ptr[i] = static_cast<T>(std::numeric_limits<float>::max());
                        } else {
                            x_ptr[i] = static_cast<T>(std::numeric_limits<float>::lowest());
                        }
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        if (i % 4 == 0) {
                            y_ptr[i] = static_cast<T>(std::numeric_limits<float>::lowest());
                        } else if (i % 4 == 1) {
                            y_ptr[i] = static_cast<T>(std::numeric_limits<float>::max());
                        } else if (i % 4 == 2) {
                            y_ptr[i] = static_cast<T>(-0.0f);
                        } else {
                            y_ptr[i] = static_cast<T>(0.0f);
                        }
                    }
                }
                break;
            case 5:  // X和Y相同值
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = (i % 2 == 0);
                }
                for (int64_t i = 0; i < x_numel; ++i) {
                    x_ptr[i] = static_cast<T>(42);
                }
                for (int64_t i = 0; i < y_numel; ++i) {
                    y_ptr[i] = static_cast<T>(42);
                }
                break;
            case 6:  // 负数 (有符号类型)
                for (int64_t i = 0; i < cond_numel; ++i) {
                    cond_ptr[i] = (i % 3 == 0);
                }
                if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>) {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = static_cast<T>(-50 + (i % 100));
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = static_cast<T>(50 - (i % 100));
                    }
                } else {
                    for (int64_t i = 0; i < x_numel; ++i) {
                        x_ptr[i] = static_cast<T>(i % 128);
                    }
                    for (int64_t i = 0; i < y_numel; ++i) {
                        y_ptr[i] = static_cast<T>(128 + (i % 128));
                    }
                }
                break;
            default:
                GenerateRandomInputs();
                return;
        }
    }

    void ComputeRef() {
        int64_t out_numel = ShapeSize(out_shape_);
        if (!Out_ref_.data_) {
            Out_ref_.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, out_numel));
        }
        Out_ref_.shape_ = out_shape_;

        const bool * cond_ptr = Cond_.data_.get();
        const T *    x_ptr    = X_.data_.get();
        const T *    y_ptr    = Y_.data_.get();
        T *          out_ptr  = Out_ref_.data_.get();

        for (int64_t i = 0; i < out_numel; ++i) {
            int64_t cond_idx = BroadcastIndex(i, out_shape_, cond_shape_);
            int64_t x_idx    = BroadcastIndex(i, out_shape_, x_shape_);
            int64_t y_idx    = BroadcastIndex(i, out_shape_, y_shape_);
            out_ptr[i]       = WhereRef<T>(cond_ptr[cond_idx], x_ptr[x_idx], y_ptr[y_idx]);
        }
    }

    void RunOnce(bool use_random, int special_mode = 0) {
        if (use_random) {
            GenerateRandomInputs();
        } else {
            GenerateSpecialInputs(special_mode);
        }
        ComputeRef();

        const auto    dtype      = GetDType<T>();
        const int64_t cond_numel = ShapeSize(cond_shape_);
        const int64_t x_numel    = ShapeSize(x_shape_);
        const int64_t y_numel    = ShapeSize(y_shape_);
        const size_t  cond_bytes = (size_t) cond_numel * sizeof(bool);
        const size_t  x_bytes    = (size_t) x_numel * ::spacemit::core::DTypeBytes(dtype);
        const size_t  y_bytes    = (size_t) y_numel * ::spacemit::core::DTypeBytes(dtype);

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        input_data["condition"] = ::spacemit::framework::OnnxTensorData(
            ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, cond_shape_), nullptr);
        input_data["condition"].SetBufferRaw((void *) Cond_.data_.get(), cond_bytes);

        input_data["x"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, x_shape_), nullptr);
        input_data["x"].SetBufferRaw((void *) X_.data_.get(), x_bytes);

        input_data["y"] =
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, y_shape_), nullptr);
        input_data["y"].SetBufferRaw((void *) Y_.data_.get(), y_bytes);

        Execute(input_data, output_data);

        auto it = output_data.find(output_name_);
        ASSERT_TRUE(it != output_data.end()) << "Output not found: " << output_name_;

        auto &    out     = it->second;
        const T * out_ptr = out.GetBuffer<T>();
        const T * ref_ptr = Out_ref_.data_.get();

        const int64_t out_size = out.tensor_info.ElementCount();
        const int64_t ref_size = ShapeSize(Out_ref_.shape_);

        CheckOutput<T>(out_ptr, ref_ptr, out_size, ref_size, 0, 0);
    }

  private:
    SpineDims cond_shape_;
    SpineDims x_shape_;
    SpineDims y_shape_;
    SpineDims out_shape_;

    ::spacemit::framework::SpineTensor * Cond_t_{ nullptr };
    ::spacemit::framework::SpineTensor * X_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Y_t_{ nullptr };
    ::spacemit::framework::SpineTensor * Out_t_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
    std::string                          output_name_;

    FloatTensor<bool> Cond_;
    FloatTensor<T>    X_;
    FloatTensor<T>    Y_;
    FloatTensor<T>    Out_ref_;
};

// 形状配置结构: (cond_shape, x_shape, y_shape)
struct ShapeConfig {
    std::vector<int64_t> cond;
    std::vector<int64_t> x;
    std::vector<int64_t> y;
};

// 测试参数: (shape_idx, threads, input_mode)
using WhereParam = std::tuple<int, int64_t, int>;

// 形状配置表：覆盖各种广播场景
static const std::vector<ShapeConfig> & GetShapeConfigs() {
    static const std::vector<ShapeConfig> configs = {
        // ===== 基本形状 - 三者相同 =====
        { { 1 },                { 1 },                { 1 }                }, // 0: 标量
        { { 4 },                { 4 },                { 4 }                }, // 1: 1D小
        { { 17 },               { 17 },               { 17 }               }, // 2: 1D非对齐
        { { 128 },              { 128 },              { 128 }              }, // 3: 1D大(SIMD)
        { { 256 },              { 256 },              { 256 }              }, // 4: 1D更大
        { { 2, 3 },             { 2, 3 },             { 2, 3 }             }, // 5: 2D
        { { 2, 2, 2 },          { 2, 2, 2 },          { 2, 2, 2 }          }, // 6: 3D
        { { 2, 2, 2, 2 },       { 2, 2, 2, 2 },       { 2, 2, 2, 2 }       }, // 7: 4D
        { { 2, 2, 2, 2, 2 },    { 2, 2, 2, 2, 2 },    { 2, 2, 2, 2, 2 }    }, // 8: 5D

                                                                      // ===== Condition为标量广播 =====
        { { 1 },                { 4 },                { 4 }                }, // 9: cond标量
        { { 1 },                { 2, 3 },             { 2, 3 }             }, // 10: cond标量到2D
        { { 1 },                { 2, 3, 4 },          { 2, 3, 4 }          }, // 11: cond标量到3D
        { { 1 },                { 2, 2, 2, 2 },       { 2, 2, 2, 2 }       }, // 12: cond标量到4D

                                                    // ===== X为标量广播 =====
        { { 4 },                { 1 },                { 4 }                }, // 13: x标量
        { { 2, 3 },             { 1 },                { 2, 3 }             }, // 14: x标量到2D
        { { 2, 3, 4 },          { 1 },                { 2, 3, 4 }          }, // 15: x标量到3D

                                              // ===== Y为标量广播 =====
        { { 4 },                { 4 },                { 1 }                }, // 16: y标量
        { { 2, 3 },             { 2, 3 },             { 1 }                }, // 17: y标量到2D
        { { 2, 3, 4 },          { 2, 3, 4 },          { 1 }                }, // 18: y标量到3D

                                              // ===== X和Y都是标量 =====
        { { 4 },                { 1 },                { 1 }                }, // 19: xy都是标量1D
        { { 2, 3, 4 },          { 1 },                { 1 }                }, // 20: xy都是标量3D

                                        // ===== Condition最后一维广播 =====
        { { 2, 3, 1 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 21: cond最后维=1
        { { 2, 1 },             { 2, 4 },             { 2, 4 }             }, // 22: cond最后维=1, 2D

                                                    // ===== Condition第一维广播 =====
        { { 1, 3, 4 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 23: cond第一维=1
        { { 1, 4 },             { 2, 4 },             { 2, 4 }             }, // 24: cond第一维=1, 2D

                                                    // ===== Condition中间维广播 =====
        { { 2, 1, 4 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 25: cond中间维=1

                                                    // ===== X最后一维广播 =====
        { { 2, 3, 4 },          { 2, 3, 1 },          { 2, 3, 4 }          }, // 26: x最后维=1

                                                    // ===== Y最后一维广播 =====
        { { 2, 3, 4 },          { 2, 3, 4 },          { 2, 3, 1 }          }, // 27: y最后维=1

                                                    // ===== X和Y都需要广播 =====
        { { 2, 3, 4 },          { 2, 3, 1 },          { 2, 1, 4 }          }, // 28: xy不同维广播
        { { 2, 3, 4 },          { 1, 3, 4 },          { 2, 3, 1 }          }, // 29: xy不同维广播2

                                                    // ===== 不同rank广播 (低rank在最后对齐) =====
        { { 4 },                { 2, 3, 4 },          { 2, 3, 4 }          }, // 30: cond 1D到3D (最后维对齐)
        { { 3, 4 },             { 2, 3, 4 },          { 2, 3, 4 }          }, // 31: cond 2D到3D
        { { 2, 3, 4 },          { 4 },                { 2, 3, 4 }          }, // 32: x 1D到3D
        { { 2, 3, 4 },          { 2, 3, 4 },          { 4 }                }, // 33: y 1D到3D
        { { 4 },                { 4 },                { 2, 3, 4 }          }, // 34: cond&x 1D, y 3D
        { { 4 },                { 2, 3, 4 },          { 4 }                }, // 35: cond&y 1D, x 3D
        { { 2, 3, 4 },          { 4 },                { 4 }                }, // 36: cond 3D, xy 1D

                                                 // ===== 三者rank都不同 =====
        { { 4 },                { 3, 4 },             { 2, 3, 4 }          }, // 37: 1D, 2D, 3D
        { { 3, 4 },             { 4 },                { 2, 3, 4 }          }, // 38: 2D, 1D, 3D
        { { 2, 3, 4 },          { 3, 4 },             { 4 }                }, // 39: 3D, 2D, 1D

                                           // ===== 行/列广播 =====
        { { 2, 1 },             { 2, 3 },             { 2, 3 }             }, // 40: cond行广播
        { { 1, 3 },             { 2, 3 },             { 2, 3 }             }, // 41: cond列广播
        { { 2, 3 },             { 2, 1 },             { 2, 3 }             }, // 42: x行广播
        { { 2, 3 },             { 1, 3 },             { 2, 3 }             }, // 43: x列广播
        { { 2, 3 },             { 2, 3 },             { 2, 1 }             }, // 44: y行广播
        { { 2, 3 },             { 2, 3 },             { 1, 3 }             }, // 45: y列广播

                                           // ===== 复杂多维广播 =====
        { { 1, 1, 4 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 46: cond多个1维
        { { 2, 3, 4 },          { 1, 1, 4 },          { 2, 3, 4 }          }, // 47: x多个1维
        { { 2, 3, 4 },          { 2, 3, 4 },          { 1, 1, 4 }          }, // 48: y多个1维
        { { 1, 3, 1 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 49: cond间隔1维
        { { 2, 1, 4 },          { 1, 3, 4 },          { 2, 3, 1 }          }, // 50: 三者都有1维

                                                    // ===== 大尺寸测试 =====
        { { 16, 16 },           { 16, 16 },           { 16, 16 }           }, // 51: 中等2D
        { { 32, 32 },           { 32, 32 },           { 32, 32 }           }, // 52: 较大2D
        { { 4, 8, 16 },         { 4, 8, 16 },         { 4, 8, 16 }         }, // 53: 较大3D
        { { 1 },                { 4, 8, 16 },         { 4, 8, 16 }         }, // 54: 标量cond大张量
        { { 4, 8, 16 },         { 1 },                { 4, 8, 16 }         }, // 55: 标量x大张量
        { { 4, 8, 16 },         { 4, 8, 16 },         { 1 }                }, // 56: 标量y大张量
        { { 16 },               { 4, 8, 16 },         { 4, 8, 16 }         }, // 57: cond最后维广播大
        { { 4, 8, 16 },         { 16 },               { 16 }               }, // 58: xy最后维大

                                                       // ===== 边界尺寸 =====
        { { 1, 1, 1, 1 },       { 1, 1, 1, 1 },       { 1, 1, 1, 1 }       }, // 59: 全1形状4D
        { { 1, 1, 1, 1 },       { 2, 3, 4, 5 },       { 2, 3, 4, 5 }       }, // 60: 全1广播4D
        { { 2, 3, 4, 5 },       { 1, 1, 1, 1 },       { 1, 1, 1, 1 }       }, // 61: 全1 xy 4D
        { { 7 },                { 7 },                { 7 }                }, // 62: 素数1D
        { { 17, 19 },           { 17, 19 },           { 17, 19 }           }, // 63: 素数2D
        { { 1, 19 },            { 17, 19 },           { 17, 1 }            }, // 64: 素数广播 (修正)

                                                             // ===== 连续1维度 =====
        { { 1, 1, 4 },          { 1, 3, 4 },          { 2, 3, 4 }          }, // 65: 连续1维
        { { 2, 1, 1 },          { 2, 3, 1 },          { 2, 1, 4 }          }, // 66: 连续1维2

                                                    // ===== 高维 =====
        { { 2, 2, 2, 2, 2, 2 }, { 2, 2, 2, 2, 2, 2 }, { 2, 2, 2, 2, 2, 2 } }, // 67: 6D相同
        { { 1 },                { 2, 2, 2, 2, 2, 2 }, { 2, 2, 2, 2, 2, 2 } }, // 68: 标量到6D

        // ===== 低rank张量广播 (正确的对齐方式) =====
        { { 1, 1, 4 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 69: cond补1后广播 (修正)
        { { 1, 1, 1 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 70: cond全1广播 (修正)
        { { 1, 3, 4 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 71: cond第一维1 (修正)

                                                    // ===== Condition shape大于X/Y =====
        { { 2, 3, 4 },          { 4 },                { 4 }                }, // 72: cond>xy
        { { 2, 3, 4 },          { 3, 4 },             { 4 }                }, // 73: cond>x>y
        { { 2, 3, 4 },          { 1 },                { 3, 4 }             }, // 74: 混合广播

                                           // ===== 更多边界测试 =====
        { { 5 },                { 5 },                { 5 }                }, // 75: 非2幂1D
        { { 3, 5, 7 },          { 3, 5, 7 },          { 3, 5, 7 }          }, // 76: 非2幂3D
        { { 1, 5, 1 },          { 3, 5, 7 },          { 3, 1, 7 }          }, // 77: 非2幂广播

                                                    // ===== 额外的合法广播场景 =====
        { { 2, 1, 1 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 78: cond后两维为1
        { { 1, 3, 1 },          { 2, 3, 4 },          { 2, 3, 4 }          }, // 79: cond首尾维为1
        { { 2, 3, 1 },          { 2, 3, 1 },          { 2, 3, 4 }          }, // 80: cond和x相同，y不同
        { { 1, 1, 4 },          { 1, 1, 4 },          { 2, 3, 4 }          }, // 81: cond和x相同，y不同2
    };
    return configs;
}

static std::vector<WhereParam> GenerateWhereTestCases() {
    std::vector<WhereParam> cases;

    const auto &               shapes            = GetShapeConfigs();
    const std::vector<int64_t> threads_range     = { 1, 2, 4 };
    const int                  num_special_modes = 7;  // 0-6的特殊模式

    for (int shape_idx = 0; shape_idx < (int) shapes.size(); ++shape_idx) {
        for (auto threads : threads_range) {
            // 随机输入
            cases.emplace_back(shape_idx, threads, -1);  // -1表示随机

            // 特殊输入: 只对部分形状测试，避免用例爆炸
            if (shape_idx < 15 || shape_idx % 5 == 0) {
                for (int mode = 0; mode < num_special_modes; ++mode) {
                    if (threads == 1) {  // 特殊模式只用单线程
                        cases.emplace_back(shape_idx, threads, mode);
                    }
                }
            }
        }
    }
    return cases;
}

static std::string GenerateWhereTestCaseName(const ::testing::TestParamInfo<WhereParam> & info) {
    auto shape_idx = std::get<0>(info.param);
    auto threads   = std::get<1>(info.param);
    auto mode      = std::get<2>(info.param);

    const auto & shapes = GetShapeConfigs();
    const auto & cfg    = shapes[shape_idx];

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

    std::string mode_str = (mode < 0) ? "Rand" : ("M" + std::to_string(mode));

    // 添加shape_idx确保唯一性
    return "S" + std::to_string(shape_idx) + "_C" + shape_to_str(cfg.cond) + "_X" + shape_to_str(cfg.x) + "_Y" +
           shape_to_str(cfg.y) + "_T" + std::to_string(threads) + "_" + mode_str;
}

template <typename T> class WhereTestSuite : public ::testing::TestWithParam<WhereParam> {
  protected:
    void SetUp() override {
        int     shape_idx;
        int64_t threads;
        int     input_mode;
        std::tie(shape_idx, threads, input_mode) = GetParam();

        const auto & shapes = GetShapeConfigs();
        const auto & cfg    = shapes[shape_idx];

        SpineWhereOpTester<T> tester(threads);
        tester.SetCase(cfg.cond, cfg.x, cfg.y);
        tester.BuildGraph();

        // 运行多次以增加覆盖
        int num_runs = (input_mode < 0) ? 3 : 1;
        for (int i = 0; i < num_runs; ++i) {
            tester.RunOnce(input_mode < 0, input_mode);
        }
    }
};

using WhereF32Test = WhereTestSuite<float>;
using WhereS8Test  = WhereTestSuite<int8_t>;
using WhereU8Test  = WhereTestSuite<uint8_t>;

TEST_P(WhereF32Test, _) {}

TEST_P(WhereS8Test, _) {}

TEST_P(WhereU8Test, _) {}

INSTANTIATE_TEST_SUITE_P(WhereTest,
                         WhereF32Test,
                         ::testing::ValuesIn(GenerateWhereTestCases()),
                         GenerateWhereTestCaseName);

INSTANTIATE_TEST_SUITE_P(WhereTest,
                         WhereS8Test,
                         ::testing::ValuesIn(GenerateWhereTestCases()),
                         GenerateWhereTestCaseName);

INSTANTIATE_TEST_SUITE_P(WhereTest,
                         WhereU8Test,
                         ::testing::ValuesIn(GenerateWhereTestCases()),
                         GenerateWhereTestCaseName);

// RVV Where only implemented e8/e32. RF-DETR fp16 uses cond [1,576,1] over tokens
// [1,576,256]; missing e16 left the destination unwritten and broke encoder cosine.
TEST(WhereFp16Broadcast, RfdetrTokenMask) {
    SpineWhereOpTester<_spe_fp16_> tester(/*threads=*/8);
    tester.SetCase({ 1, 576, 1 }, { 1, 576, 256 }, { 1, 576, 256 });
    tester.BuildGraph();
    tester.RunOnce(false, 0);  // all true
    tester.RunOnce(false, 1);  // all false (RF-DETR mask)
    tester.RunOnce(false, 2);  // alternating
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
