# 一元与逐元素 Kernel

For general strided 2D pointwise calls, use the eight [extension 2D APIs](pointwise_2d.md). The public APIs below remain compatibility interfaces; legacy PReLU-only 2D forms have different signatures.

本页描述公共 `spekernel` 的逐元素 ABI。条目的稳定性只针对已经注册的
dtype、操作和架构组合；枚举中存在的操作不代表所有组合都可调用。

### `spe_unary`

- 状态（Status）：已注册的 scalar 和 RVV `float`/`_spe_fp16_` 组合为 `stable`
- Scope：`spekernel`
- 证据：公共声明、scalar/RVV 实现和注册信息已交叉核对

#### 架构（Arch）

按架构列出已保留的代表性特化如下；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_unary<float, float, spe_unary_op::Relu>(...);
  template void spe_unary<float, float, spe_unary_op::Clip>(...);
  template void spe_unary<float, float, spe_unary_op::HardSigmoid>(...);
  template void spe_unary<float, float, spe_unary_op::Swish>(...);
  template void spe_unary<float, float, spe_unary_op::HardSwish>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_unary<float, float, spe_unary_op::Relu>(...);
  template void spe_unary<float, float, spe_unary_op::Tanh>(...);
  template void spe_unary<float, float, spe_unary_op::Sigmoid>(...);
  template void spe_unary<float, float, spe_unary_op::Clip>(...);
  template void spe_unary<float, float, spe_unary_op::Exp>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>(...);
  template void spe_unary<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>(...);
  template void spe_unary<_spe_fp16_, float, spe_unary_op::Exp>(...);
  ```
scalar 是 fallback；RVV 只有在目标架构、dtype 和操作组合均匹配时才会被选择。
Celu 的已有 scalar 模板现已同时注册 `float → float` 和 `_spe_fp16_ → _spe_fp16_`；公共 getter 在没有对应 RVV artifact 时返回这两个 scalar 实例。注册与 host 执行已验证，不代表硬件性能验证。
#### 模板参数（Template）

```cpp
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),
               MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
               int64_t size,
               void *config);
```

- `in_type`、`out_type` 是输入和输出元素类型。常用稳定形式是同类型
  `float` 或 `_spe_fp16_`，跨类型形式必须按实际注册结果确认。
- `op` 是编译期 `spe_unary_op`，常用值为 `Relu`、`Sigmoid`、
  `Tanh`、`Exp`、`Clip`、`HardSigmoid`、`Swish`、`HardSwish`。
- `Clip` 使用 `spe_unary_config::parameters.Clip`；`Swish` 使用
  `parameters.Swish.alpha`；`HardSigmoid` 和 `HardSwish` 共用
  `parameters.HardSigmoid.alpha/beta`；其他操作可能不读取 `config`。

#### 接口（API）

展开后的签名为：

```cpp
void spe_unary(void *in, int64_t in_offset, int64_t in_stride_0,
               void *out, int64_t out_offset, int64_t out_stride_0,
               int64_t size, void *config);
```

`in_offset`、`out_offset` 单位是字节，`size` 是元素个数。RVV 实现要求 stride
等于对应元素大小；scalar 参考实现按 `ptr[i]` 访问，并不实现通用的跨步遍历。
因此调用应视为 **连续的一维元素区间**，非连续视图必须先复制或改用其他
接口。输入输出是否允许 alias 不是公共契约，默认使用不重叠缓冲区。

`Clip` 的最小值和最大值、`Swish` 的 alpha 必须写入正确的 union 成员；需要
读取配置的操作不能传空指针。

#### 参考语义（ref）

```text
for i in [0, size):
  x = input[i]
  output[i] = op(x, config)
```

`Relu` 为 `max(0, x)`；`Sigmoid` 为 `1/(1+exp(-x))`；`Swish` 为
`Sigmoid(alpha*x)*x`；`HardSigmoid` 为 `clamp(alpha*x+beta, 0, 1)`；
`HardSwish` 为 `x*clamp(alpha*x+beta, 0, 1)`；`Clip` 将结果限制在配置区间内。

RVV `Sigmoid`/`Swish` 的 f16/f32 实现使用近似指数和经过两次残差修正的
倒数估计；范围缩减的高、低项均使用同一个整数倍数。它们仍是公共
`spe_unary` 路径，不要求调用方选择另一个精度实现。

`Swish` 先以 f32 计算 `alpha*x`，再求近似 sigmoid；f16 输入先提升至
f32。`GeluErf` 的 QuickGelu 模式复用 `alpha=1.702f` 的这条路径。
测试中相对于已舍入 f32 乘积的误差，与相对于未舍入数学乘积的误差是
两个不同指标，不能互相替代，也不构成任意 alpha 下的统一 ULP 保证。
该实现保留已有非有限输入处理、f16 饱和及极小尾部行为；普通有限输入
在 RNE 下的验证不代表完整 IEEE 特殊值语义或任意动态舍入模式的保证。

#### 示例（example）

```cpp
spe_unary_config cfg{};
cfg.parameters.Clip.minimum = 0.0f;
cfg.parameters.Clip.maximum = 6.0f;

// 四个连续 float 元素；offset 和 stride 都是字节。
spe_unary<float, float, spe_unary_op::Clip>(
    input, 0, sizeof(float), output, 0, sizeof(float), 4, &cfg);
```

实际选择时同时匹配 dtype、操作和目标架构，不能只因为模板能够实例化就认为
特化可用。

#### 性能说明（Performance notes）

RVV 对连续区间使用向量化内层循环；scalar 是可移植参考路径。性能受数学操作、
数据类型和区间长度影响，本文不虚构吞吐量数字。

#### 已知陷阱（Known pitfalls）

- ABI 中有 stride 字段，不等于支持任意非连续输入。
- `Clip` 和 `Swish` 使用 union 配置，不能写错成员。
- `spe_unary_op` 中的枚举值不保证在每个 dtype/架构上都注册。

#### 证据

公共声明、操作枚举、scalar/RVV 实现和注册调度结果已完成交叉核对。

### `spe_binary`

- 状态（Status）：已注册的 scalar/RVV float 和 fp16 组合为 `stable`
- Scope：`spekernel`
- 证据：公共声明、scalar/RVV 实现和注册信息已交叉核对

#### 架构（Arch）

按架构列出代表性特化如下；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_binary<float, float, float, spe_binary_op::ADD, false>(...);
  template void spe_binary<float, float, float, spe_binary_op::ADD, true>(...);
  template void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL, false>(...);
  template void spe_binary<int32_t, int32_t, int32_t, spe_binary_op::ADD, false>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_binary<float, float, float, spe_binary_op::ADD, false>(...);
  template void spe_binary<float, float, float, spe_binary_op::ADD, true>(...);
  template void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL, false>(...);
  template void spe_binary<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU, true>(...);
  ```
scalar 是 fallback；`vector_scalar` 是模板参数，不是运行时开关。
#### 模板参数（Template）

```cpp
template <typename lhs_type, typename rhs_type, typename out_type,
          spe_binary_op op, bool vector_scalar>
void spe_binary(void *lhs, int64_t lhs_offset, int64_t lhs_stride_0,
                void *rhs, int64_t rhs_offset, int64_t rhs_stride_0,
                void *out, int64_t out_offset, int64_t out_stride_0,
                int64_t lhs_size, int64_t rhs_size, int64_t out_size);
```

常见 `op` 为 `ADD`、`SUB`、`MUL`、`DIV`；`MUL_ADD`、`POW`
和 `PReLU` 只在部分组合中注册。`vector_scalar=true` 时，长度为 1 的操作数会广播。

#### 接口（API）

offset 和 stride 单位都是字节。当前实现按 `ptr[i]` 读取，因此参与计算的
区间必须按元素连续，stride 应等于元素大小。`lhs_size`、`rhs_size` 必须覆盖
实际访问范围；只有 `vector_scalar=true` 时，长度 1 才表示标量广播。
`out_size` 控制写入元素数。这是 1D 接口，不接受任意 rank 的广播视图。

#### 参考语义（ref）

```text
for i in [0, out_size):
  lhs_i = vector_scalar && lhs_size == 1 ? lhs[0] : lhs[i]
  rhs_i = vector_scalar && rhs_size == 1 ? rhs[0] : rhs[i]
  out[i] = op(lhs_i, rhs_i)
```

#### 示例（example）

```cpp
float scale_value = 2.0f;
spe_binary<float, float, float, spe_binary_op::ADD, true>(
    x, 0, sizeof(float), scale_value, 0, sizeof(float), y, 0, sizeof(float),
    4, 1, 4);
```

#### 性能说明（Performance notes）

长的连续区间优先选择 RVV；scalar 提供语义参考和 fallback。

#### 已知陷阱（Known pitfalls）

- `vector_scalar` 为编译期选择，不能把标量操作数传给 `false` 特化。
- stride 字段不代表支持任意跨步广播。
- `PReLU` 将 RHS 解释为斜率，必须确认它是逐元素还是标量。

#### 证据

公共声明、操作枚举、scalar/RVV 实现和注册调度结果已完成交叉核对。

### `spe_cast`

- 状态（Status）：已注册的数据类型转换组合为 `stable`
- Scope：`spekernel`
- 证据：转换实现、RVV 形式和 dtype 配对信息已交叉核对

#### 架构（Arch）

按架构列出代表性类型转换特化如下；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_cast<float, _spe_fp16_>(...);
  template void spe_cast<_spe_fp16_, float>(...);
  template void spe_cast<int32_t, float>(...);
  template void spe_cast<int64_t, int32_t>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_cast<uint8_t, float>(...);
  template void spe_cast<int32_t, float>(...);
  template void spe_cast<int64_t, int32_t>(...);
  template void spe_cast<float, _spe_fp16_>(...);
  template void spe_cast<_spe_fp16_, float>(...);
  ```
输入和输出类型必须组成已登记的精确组合。

当前 scalar/RVV 注册矩阵为：

- `float` → `_spe_fp16_` / `int32_t` / `int64_t`
- `_spe_fp16_` → `float` / `int32_t` / `int64_t`
- `uint8_t` → `float` / `int32_t` / `int64_t`
- `int32_t` → `float` / `uint8_t` / `int64_t`
- `int64_t` → `float` / `_spe_fp16_` / `uint8_t` / `int32_t`

其中 RVV 未登记的组合回退到已保留的 scalar 实例。第三方 scalar 表当前将
`int32_t→_spe_fp16_` 的函数误绑定为 `int64_t` 实例。Default 的 INT32→FP16
转换使用独立登记的 [`spe_cast_2d` 实例](pointwise_2d.md#template-instances-and-selection)。
#### 模板参数（Template）

```cpp
template <typename in_type, typename out_type>
void spe_cast(void *in, int64_t in_offset, int64_t in_stride_0,
              void *out, int64_t out_offset, int64_t out_stride_0,
              int64_t size);
```

#### 接口（API）

offset 和 stride 单位都是字节。当前实现要求输入 stride 等于
`sizeof(in_type)`、输出 stride 等于 `sizeof(out_type)`，所以只支持连续区间。
每个元素采用 C++ `static_cast` 的转换语义；alias 不是公共保证。

#### 参考语义（ref）

```text
for i in [0, size):
  out[i] = static_cast<out_type>(in[i])
```

#### 示例（example）

```cpp
scalar::spe_cast<float, _spe_fp16_>(
    input, 0, sizeof(float), output, 0, sizeof(_spe_fp16_), count);
```

#### 性能说明（Performance notes）

RVV 对已注册的类型对提供向量化转换，scalar 作为 fallback。转换成本取决于
输入输出类型和尾部长度。

#### 已知陷阱（Known pitfalls）

- 必须核对精确的输入/输出 dtype 配对。
- 当前实现不支持非连续视图。
- 这是类型转换，不是量化；接口没有 scale 或 zero-point 参数。

#### 证据

转换实现、注册 dtype 配对和架构选择结果已完成交叉核对。

### `spe_binary_quantize`

- Scope: `spekernel`; Arch: scalar and RVV. The compiler selects registered
  i8 ADD/MUL for both `vector_scalar` template values.
- API: `spe_binary_quantize<L,R,O,op,vector_scalar>(lhs, lhs_offset,
  lhs_stride, rhs, rhs_offset, rhs_stride, out, out_offset, out_stride,
  lhs_size, rhs_size, out_size, lhs_scale, lhs_zp, rhs_scale, rhs_zp,
  out_scale, out_zp)`. Offsets and strides are bytes; scales are float and
  zero points are i32 scalar values.
- Contiguity: every i8 stride is 1. The vector/vector form requires all sizes
  equal; vector/scalar requires one size 1 and the other equal to output.
  A row-broadcast caller advances the scalar pointer offset for each row.
  Arbitrary strides and cyclic broadcast are not supported by this ABI's
  implementations. Exact vector input/output alias is supported by the
  current load-before-store loops, as used by max-pool re-encoding; shifted
  overlap and output aliasing a broadcast scalar are outside this contract.
- Arithmetic belongs to the public library shared with DefaultImpl. Scalar
  uses double intermediates and rounds after adding output zp. RVV uses
  fixed-point multiplier/shift fast paths and floating fallback; it does not
  promise the old extension's individually rounded f32 arithmetic or its
  explicit NaN policy. Halfway values, rounding state and backend differences
  require independent numerical validation.
- `SelectSpeBinaryQuantizeNs` returns public RVV when built and supported by
  the target, otherwise public scalar. SUB/DIV have no registered artifacts;
  the compiler keeps their float arithmetic and explicit Q/DQ boundaries.

### Public Q/DQ boundaries

- Scope: `spekernel`; Arch: scalar and RVV. The compiler retains public
  `spe_quantize<float,int8_t>`,
  `spe_quantize_with_scale_type<_spe_fp16_,float,int8_t>`, and
  `spe_dequantize<int8_t,float>` / `spe_dequantize<int32_t,float>`.
  These are registered library implementations; compiler/model validation is
  required after changing their callers.
- The runtime ABI has 14 arguments in this order:

```cpp
kernel(in, in_byte_offset, in_byte_strides_2d,
       scale, scale_byte_offset, scale_byte_stride_1d,
       zp, zp_byte_offset, zp_byte_stride_1d,
       out, out_byte_offset, out_byte_strides_2d, n, c);
```

Data strides are `const std::array<int64_t,2>&`; encoding strides are
`const std::array<int64_t,1>&`. Data must be contiguous across the n*c
segment: implementations advance rows by c times element width and do not
implement arbitrary outer strides. Scale/zp arrays provide n contiguous entries;
zero strides do not broadcast them. Null zp means zero. Calls use positive n/c;
empty windows emit no call. Input/output ranges must not overlap.

The compiler emits n=1 and c=one contiguous vector segment. Each call selects its
scale/zp pointer offset using the data axis's global coordinate, preserving
per-axis encoding without repeating a scalar array. Float scales use four-byte
strides. Zero-point storage matches integer storage: i8 uses one byte and
constant i32 DQ uses four bytes. Encoding pointers refer to existing persistent
storage; a scalar zp is not staged into TCM.

Half Q uses the existing three-template public form to retain f32 scale. Public
half-output DQ only accepts fp16 scale. INT8 per-tensor DQ instead uses the
extension `spe_dequantize_2d<int8_t,_spe_fp16_>` with FP32 scale and no separate
Cast. Other half-output forms still normalize to FP32 DQ plus an ordinary Cast;
that intermediate participates in preparation/schedule/lifetime rules.
The compiler admits i32 DQ only when raw data and encoding are constant and
hoists its complete closure into module_init; runtime activations remain i8.

Public Q multiplies by reciprocal scale and rounds an expression containing
output zp before saturation. It is not the former extension's round-before-zp
contract; odd-zp halfway values can differ. Public scalar/RVV arithmetic and
exceptional-value behavior also need independent checks; no NaN-to-encoded-zero
promise is made here. `SelectSpeQuantizeNs` uses public RVV when built and
available, otherwise public scalar. The initializer path uses its host-safe
architecture selection.

### QDQ elementwise unary

- Scope: `spekernel`; Arch: public scalar fallback and RVV.
- `spe_unary_quantize<int8_t,int8_t,op>` supports Sigmoid, Swish and HardSwish.
  The memref1 ABI takes byte offsets, contiguous unit strides, size, config,
  then input scale/zp and output scale/zp. Input/output may alias exactly.
- Swish uses `config.parameters.HardSigmoid.alpha`; HardSwish uses alpha and
  beta. Lower always supplies the explicit operation configuration.
- Public quantization rounds an expression containing output zp before i8
  saturation. Positive finite scales are required. This differs at odd-zp
  halfway values from the removed extension's round-before-zp contract.
- `SelectSpeUnaryQuantizeNs` and `SelectSpeUnaryNs` select public artifacts;
  no extension unary or unary-quantize implementation is maintained.

### Stable scalar Softplus

FP32/FP16 scalar Softplus evaluates `max(x,0) + log1p(exp(-abs(x)))` in double
precision before converting to the output dtype. This avoids exponential
overflow for large finite positive inputs and cancellation in negative tails.
The public and 2D extension paths share this formula and retain existing ABIs;
Softplus has no additional kernel configuration parameters.
