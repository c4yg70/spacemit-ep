# 一元与逐元素内核

通用的跨步二维逐元素调用请使用八个[二维扩展 API](pointwise_2d.md)。以下公共 API 保留用作兼容接口，旧版仅供 PReLU 使用的二维形式采用不同签名。

本页描述公共 `spekernel` 的逐元素 ABI。条目的稳定性只针对已经注册的
dtype、操作和架构组合；枚举中存在的操作不代表所有组合都可调用。

### `spe_unary`

- 状态（Status）：已注册的 scalar 和 RVV `float`/`_spe_fp16_` 组合为 `stable`
- 作用域（Scope）为 `spekernel`。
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
scalar 提供回退路径。仅当目标架构、dtype 和操作组合均匹配时才选择 RVV。
Celu 的已有 scalar 模板现已同时注册 `float → float` 和 `_spe_fp16_ → _spe_fp16_`。
缺少相应 RVV artifact 时，公共获取函数返回这两个 scalar 实例。已验证注册和主机执行，尚无硬件性能验证结论。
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

`in_offset`、`out_offset` 的单位是字节，`size` 是元素个数。RVV 实现要求步长等于对应元素大小。
scalar 参考实现按 `ptr[i]` 访问，未实现通用的跨步遍历。因此调用应视为**连续的一维元素区间**，非连续视图须先复制或改用其他接口。
公共约定未规定输入输出是否允许别名，默认使用不重叠缓冲区。

`Clip` 的最小值和最大值、`Swish` 的 alpha 必须写入正确的联合体成员。需要读取配置的操作不能传空指针。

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

#### 示例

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

#### 性能说明

RVV 对连续区间使用向量化内层循环；scalar 是可移植参考路径。性能受数学操作、
数据类型和区间长度影响，本文不虚构吞吐量数字。

#### 已知陷阱

- ABI 中有步长字段，不代表支持任意非连续输入。
- `Clip` 和 `Swish` 使用联合体配置，不能写错成员。
- `spe_unary_op` 中的枚举值不保证在每个 dtype/架构上都注册。

#### 证据

公共声明、操作枚举、scalar/RVV 实现和注册调度结果已完成交叉核对。

### `spe_binary`

- 状态（Status）：已注册的 scalar/RVV float 和 fp16 组合为 `stable`
- 作用域（Scope）为 `spekernel`。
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
scalar 提供回退路径。`vector_scalar` 是模板参数，不能在运行时切换。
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

偏移量和步长都以字节计。当前实现按 `ptr[i]` 读取，因此参与计算的区间必须按元素连续，步长应等于元素大小。
`lhs_size`、`rhs_size` 必须覆盖实际访问范围。只有 `vector_scalar=true` 时，长度 1 才表示标量广播。
`out_size` 控制写入元素数。该一维接口不接受任意秩的广播视图。

#### 参考语义（ref）

```text
for i in [0, out_size):
  lhs_i = vector_scalar && lhs_size == 1 ? lhs[0] : lhs[i]
  rhs_i = vector_scalar && rhs_size == 1 ? rhs[0] : rhs[i]
  out[i] = op(lhs_i, rhs_i)
```

#### 示例

```cpp
float scale_value = 2.0f;
spe_binary<float, float, float, spe_binary_op::ADD, true>(
    x, 0, sizeof(float), scale_value, 0, sizeof(float), y, 0, sizeof(float),
    4, 1, 4);
```

#### 性能说明

长的连续区间优先选择 RVV，scalar 提供语义参考和回退路径。

#### 已知陷阱

- `vector_scalar` 为编译期选择，不能把标量操作数传给 `false` 特化。
- 步长字段不代表支持任意跨步广播。
- `PReLU` 将 RHS 解释为斜率，必须确认它是逐元素还是标量。

#### 证据

公共声明、操作枚举、scalar/RVV 实现和注册调度结果已完成交叉核对。

### `spe_cast`

- 状态（Status）：已注册的数据类型转换组合为 `stable`
- 作用域（Scope）为 `spekernel`。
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

偏移量和步长都以字节计。当前实现要求输入步长等于 `sizeof(in_type)`、输出步长等于 `sizeof(out_type)`，因此只支持连续区间。
每个元素采用 C++ `static_cast` 的转换语义，公共接口不保证支持别名。

#### 参考语义（ref）

```text
for i in [0, size):
  out[i] = static_cast<out_type>(in[i])
```

#### 示例

```cpp
scalar::spe_cast<float, _spe_fp16_>(
    input, 0, sizeof(float), output, 0, sizeof(_spe_fp16_), count);
```

#### 性能说明

RVV 对已注册的类型对提供向量化转换，scalar 提供回退路径。转换成本取决于输入输出类型和尾部长度。

#### 已知陷阱

- 必须核对精确的输入/输出 dtype 配对。
- 当前实现不支持非连续视图。
- 此接口只做类型转换，不涉及量化，没有缩放系数或零点参数。

#### 证据

转换实现、注册 dtype 配对和架构选择结果已完成交叉核对。

### `spe_binary_quantize`

- 作用域为 `spekernel`，支持 scalar 和 RVV。对于 `vector_scalar` 的两种模板取值，编译器都选择已注册的 i8 ADD/MUL 实例。
- 接口为 `spe_binary_quantize<L,R,O,op,vector_scalar>(lhs, lhs_offset,
  lhs_stride, rhs, rhs_offset, rhs_stride, out, out_offset, out_stride,
  lhs_size, rhs_size, out_size, lhs_scale, lhs_zp, rhs_scale, rhs_zp,
  out_scale, out_zp)`。偏移量和步长均以字节计。缩放系数为 float，零点为 i32 标量。
- 每个 i8 步长都为 1。向量/向量形式要求所有长度相等。向量/标量形式要求一方长度为 1，另一方与输出等长。按行广播时，调用方逐行推进标量指针偏移量。
  该 ABI 的实现不支持任意步长和循环广播。当前循环先加载再存储，因此支持向量输入与输出完全重合，最大池化重新编码就使用了这种方式。
  不支持错位重叠，也不支持输出与广播标量共用存储。
- 运算由与 DefaultImpl 共用的公共库实现。scalar 使用双精度中间值，在加输出零点后舍入。RVV 的快速路径使用定点乘数和移位，也可回退到浮点运算。
  它不保证沿用旧扩展中逐次舍入的 f32 运算或显式 NaN 策略。等距值、舍入状态和后端差异需要独立的数值验证。
- 已编译 RVV 且目标支持时，`SelectSpeBinaryQuantizeNs` 返回公共 RVV 实现，否则返回公共 scalar 实现。
  SUB/DIV 未注册 artifact，编译器保留其浮点运算和显式 Q/DQ 边界。

<a id="public-qdq-boundaries"></a>

### 公共 Q/DQ 边界

- 作用域为 `spekernel`，支持 scalar 和 RVV。
  编译器保留公共 `spe_quantize<float,int8_t>`、`spe_quantize_with_scale_type<_spe_fp16_,float,int8_t>` 以及 `spe_dequantize<int8_t,float>` / `spe_dequantize<int32_t,float>`。
  这些均为已注册的库实现。修改调用方后，需要验证编译器和模型。
- 运行时 ABI 有 14 个参数，顺序如下。

```cpp
kernel(in, in_byte_offset, in_byte_strides_2d,
       scale, scale_byte_offset, scale_byte_stride_1d,
       zp, zp_byte_offset, zp_byte_stride_1d,
       out, out_byte_offset, out_byte_strides_2d, n, c);
```

数据步长类型为 `const std::array<int64_t,2>&`，编码步长类型为 `const std::array<int64_t,1>&`。
数据在 n*c 区段内必须连续。实现按 c 乘以元素宽度逐行推进，不支持任意外层步长。缩放系数和零点数组各提供 n 个连续值，步长为零不会触发广播。
零点指针为空表示零。调用时 n/c 必须为正，空窗口不生成调用。输入输出范围不得重叠。

编译器生成的调用中 n=1，c 等于一个连续向量段的长度。每次调用按数据轴的全局坐标选择缩放系数和零点的指针偏移量，保留逐轴编码，无需将标量重复展开为数组。
float 缩放系数的步长为四字节。零点的存储宽度与整数数据一致，i8 使用一个字节，常量 i32 反量化使用四个字节。
编码指针引用已有的持久存储，标量零点不暂存到 TCM。

半精度量化使用现有的三模板参数公共接口以保留 f32 缩放系数。公共半精度输出反量化只接受 fp16 缩放系数。
INT8 逐张量反量化使用带 FP32 缩放系数的扩展 `spe_dequantize_2d<int8_t,_spe_fp16_>`，无需单独的 Cast。
其他半精度输出形式仍统一为 FP32 反量化加普通 Cast，中间值也须纳入准备、调度和生命周期管理。
编译器仅在原始数据和编码均为常量时接收 i32 反量化，并将其完整依赖闭包提升到 module_init。运行时激活仍为 i8。

公共量化先乘缩放系数的倒数，在加入输出零点后对整个表达式舍入，最后饱和。旧扩展先舍入再加零点，两者对奇数零点下的等距值可能给出不同结果。
公共 scalar/RVV 运算和特殊值行为也需独立检查，这里不保证 NaN 会映射到零的编码。
`SelectSpeQuantizeNs` 在已编译 RVV 且可用时选择公共 RVV 实现，否则选择公共 scalar 实现。
初始化路径采用适合在主机上安全执行的架构选择规则。

<a id="qdq-elementwise-unary"></a>

### QDQ 逐元素一元运算

- 作用域为 `spekernel`，支持公共 scalar 回退实现和 RVV。
- `spe_unary_quantize<int8_t,int8_t,op>` 支持 Sigmoid、Swish 和 HardSwish。
  memref1 ABI 依次接收字节偏移量、连续的单位步长、大小、配置、输入缩放系数和零点、输出缩放系数和零点。输入输出可完全共用存储。
- Swish 使用 `config.parameters.HardSigmoid.alpha`，HardSwish 使用 alpha 和 beta。Lower 始终显式提供操作配置。
- 公共量化在饱和到 i8 前，对含输出零点的表达式舍入。缩放系数必须为有限正数。已移除的扩展约定先舍入再加零点，两者在零点为奇数且数值等距时结果不同。
- `SelectSpeUnaryQuantizeNs` 和 `SelectSpeUnaryNs` 选择公共 artifact，不维护扩展的一元或量化一元实现。

### 数值稳定的 scalar Softplus

FP32/FP16 的 scalar Softplus 先以双精度计算 `max(x,0) + log1p(exp(-abs(x)))`，再转换为输出类型。
这样可以避免较大的有限正输入引起指数溢出，以及负值尾部的相消。公共路径和二维扩展路径共用此公式，保留原有 ABI。Softplus 无额外内核配置参数。
