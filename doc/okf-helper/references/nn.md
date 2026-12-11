# 神经网络与扩展 Kernel

本页描述矩阵乘法以及卷积、池化等 `spekernel_ext` 计算 kernel。公共
`spekernel` memref 的 offset 和 stride 都是**字节**；扩展计算 kernel 的几何
stride 通常按元素计数，不能混用。

### `spe_mmt4d`

- 状态（Status）：注册的 block 与 epilogue 组合为 `stable`
- Scope：`spekernel`
- 证据：声明、scalar/IME2 实现、block 注册和 epilogue 组合已交叉核对

#### 架构（Arch）

按架构列出已注册的代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d<float, float, float, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_MULSCALAR>(...);
  ```
IME2 需要对应的目标扩展；不匹配时才考虑 scalar fallback.
#### 模板参数（Template）

```cpp
template <typename lhs_type, typename rhs_type, typename out_type,
          typename kernel_block, bool blockwise_output, size_t epilogue_type>
void spe_mmt4d(void *lhs, int64_t lhs_offset,
               const std::array<int64_t, 2> &lhs_stride,
               void *rhs, int64_t rhs_offset,
               const std::array<int64_t, 2> &rhs_stride,
               void *out, int64_t out_offset,
               const std::array<int64_t, 2> &out_stride,
               int64_t m, int64_t n, int64_t k,
               int64_t m_start, int64_t n_start,
               void *epilogue);
```

`kernel_block` 提供编译期 `mb`、`nb`、`kb`，例如
`spe_kernel_block_m16n32k8`。`blockwise_output` 控制输出分块模式。
`epilogue_type` 是 epilogue 位掩码，精确组合必须已注册。

#### 接口（API）

offset 和 stride 单位都是字节。输入必须按以下 packed 形状解释：

```text
lhs[mc, kc, mb, kb] @ rhs[nc, kc, nb, kb] = out[m, n]
```

其中 `mb`、`nb`、`kb` 来自 `kernel_block`，`mc`、`nc`、`kc` 分别是 M、N、K
方向的 block 数量；通常 `kc = ceil(k / kb)`。`mc` 和 `nc` 必须覆盖有效输出范围，
即 `m <= mc * mb`、`n <= nc * nb`。LHS/RHS 的前两维是 block 维，后两维是
tile 内维度；不要把 RHS 误读为 `[kc, nc, kb, nb]`。

当 LHS、RHS 和输出使用同一类型 `T` 时，LHS/RHS 的 stride 是 packed block
间距，约束为：

```text
lhs_stride[0] >= kc * mb * kb * sizeof(T)
lhs_stride[1] = mb * kb * sizeof(T)
rhs_stride[0] >= kc * nb * kb * sizeof(T)
rhs_stride[1] = nb * kb * sizeof(T)
```

第一维允许更大的字节间距，以容纳外层 padding；第二维必须正好跨过一个完整
packed tile。若模板使用混合类型，将每个 `sizeof(T)` 替换为对应的
`sizeof(lhs_type)`、`sizeof(rhs_type)` 或 `sizeof(out_type)`。输出是 dense、
行优先的 `[m, n]`，其 stride 约束为：

```text
row_bytes >= n * sizeof(T)
out_stride[0] = mb * row_bytes
out_stride[1] = row_bytes
```

这里第一项是相邻 M block 的字节跨度，第二项是 block 内相邻行的字节跨度；
列方向隐式连续。输出可以带行 padding，例如 Attention 合头直接写回
`[B,S,H*D]` 时使用 `row_bytes=H*D*sizeof(T)`。调用方仍需为所有 packed block
（包括 K 尾块）分配足够空间。

末尾的 `epilogue` 解释为
`spe_epilogue_params_t<float> *`，不是裸 bias 指针。bias 的 stride 也是
字节，并按 `n_start / nb` 选择对应 block。`m_start` 和 `n_start` 用于指示
当前输出 tile 在全局 M/N 范围内的起点，必须符合调用方的 tile 对齐约束。
以上描述 `blockwise_output=false` 的 dense 输出 ABI；不能把普通二维
`{row_bytes, sizeof(T)}` stride 直接传入。`blockwise_output=true` 的特化有独立的
分块输出布局，必须按对应实现核对；转置 RHS 使用另一个条目。

#### 参考语义（ref）

```text
for each M block mc_i in [0, mc):
  for each N block nc_i in [0, nc):
    accumulator[mb, nb] = 0
    for each K block kc_i in [0, kc):
      for mi in [0, mb), ni in [0, nb), ki in [0, kb):
        accumulator[mi, ni] +=
            lhs[mc_i, kc_i, mi, ki] * rhs[nc_i, kc_i, ni, ki]
    apply selected epilogue
    store only rows < m and columns < n into dense out[m, n]
```

#### 示例（example）

```cpp
using Block = spe_kernel_block_m16n32k8;
constexpr int64_t m = 16;
constexpr int64_t n = 32;
constexpr int64_t k = 24;
constexpr int64_t mc = (m + 16 - 1) / 16;
constexpr int64_t nc = (n + 32 - 1) / 32;
const int64_t kc = (k + 7) / 8;
std::array<int64_t, 2> lhs_stride{kc * 16 * 8 * sizeof(float),
                                  16 * 8 * sizeof(float)};
std::array<int64_t, 2> rhs_stride{kc * 32 * 8 * sizeof(float),
                                  32 * 8 * sizeof(float)};
std::array<int64_t, 2> out_stride{16 * n * sizeof(float), n * sizeof(float)};
spe_mmt4d<float, float, float, Block, false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    lhs, 0, lhs_stride, rhs, 0, rhs_stride, out, 0, out_stride,
    m, n, k, 0, 0, &epilogue_params);
```

此例中 `lhs` 的逻辑形状为 `[mc, kc, 16, 8]`，`rhs` 的逻辑形状为
`[nc, kc, 32, 8]`；若 `m` 或 `n` 小于一个完整 block，仍必须满足
`m <= mc * 16`、`n <= nc * 32`，并为尾部 block 提供完整存储。

#### 性能说明（Performance notes）

block 类型是性能契约的核心。应先按目标架构选择 block，再一次性 pack 操作数。
IME2 和其他目标的 block 组合不同，不能在 pack 之后随意复用。

#### 已知陷阱（Known pitfalls）

- 末尾指针是 epilogue 结构体，不是 bias。
- 字节 stride 错误会让 tile 地址整体偏移。
- 不得交换 LHS/RHS 的 block 维；LHS 必须是 `[mc, kc, mb, kb]`，RHS 必须是
  `[nc, kc, nb, kb]`。
- `lhs_stride[0]`、`rhs_stride[0]` 只能大于或等于各自的最小值；对应的
  `stride[1]` 和输出 `out_stride[1]` 必须分别等于完整 packed tile 大小和
  block 内相邻输出行的字节跨度；`out_stride[0]` 则跨过 `mb` 行。
- `m <= mc * mb`、`n <= nc * nb` 是有效范围约束；越界 lane 不属于输出结果，
  但尾部 packed tile 仍需分配完整空间。
- `m_start`、`n_start` 会影响 bias 选择。
- codegen 阶段应使用已经固化的几何属性，不能读取已经失效的 shape 对象。

#### 证据

声明、block 定义、epilogue 语义和注册调度结果已完成交叉核对。

### `spe_mmt4d_transb`

- 状态（Status）：注册的 scalar/RVV 组合为 `stable`
- Scope：`spekernel`
- 证据：转置 RHS 实现、block 组合和注册调度结果已交叉核对

#### 架构（Arch）

按架构列出已注册的显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m4n16k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_NONE>(...);
  ```
向量宽度必须与已登记的 block 组合一致.
#### 模板参数（Template）

模板参数和运行时签名与 `spe_mmt4d` 相同，函数名替换为
`spe_mmt4d_transb`，并按转置 RHS 契约准备输入。

#### 接口（API）

offset 和 stride 仍是字节。RHS 的 packed 布局为 `[nc,kc,kb,nb]`，
普通 `spe_mmt4d` 的 `[nc,kc,nb,kb]` 缓冲区不能直接复用。
`rvv` 的部分 transb 特化按固定步进跨 NC 块。例如 FP32 的 m8n32k8 要求
相邻 NC 块的字节距为 `ceil(k/kb)*kb*nb*sizeof(float)`。Default pack 提供这种紧凑 RHS。
`blockwise_output=false` 的输出仍使用 `{mb*row_bytes,row_bytes}`；
列方向连续，支持三维 Attention 合头输出的跨 head 行跨度。

#### 参考语义（ref）

```text
accumulate lhs[mc,kc] * rhs_transposed[nc,kc]
apply epilogue and store output tiles
```

#### 示例（example）

```cpp
spe_epilogue_params_t<float> neutral{};
spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8,
                 false, EPILOGUE_TYPE_NONE>(
    lhs, 0, lhs_stride, rhs_transposed, 0, rhs_stride,
    out, 0, out_stride, m, n, k, 0, 0, &neutral);
```

Some public RVV NONE implementations still read fields of the epilogue
structure. Always pass a valid neutral object; NONE does not imply nullptr is
safe for every registered matrix instance.

#### 性能说明（Performance notes）

当生产者已经生成转置 RHS 时，直接使用此变体可以避免额外转置；否则转置成本
可能抵消计算收益。

#### 已知陷阱（Known pitfalls）

- 普通 RHS 和转置 RHS 布局不可混用。
- epilogue 和字节 stride 规则与 `spe_mmt4d` 相同。

#### 证据

转置 RHS 语义、模板组合和目标调度结果已完成交叉核对。

### MMT4D v2

`spe_kernel_cxx_v2.h` 提供直接调用和工厂入口，`spe_kernel_func_types_v2.h` 集中定义函数签名。
`get_spe_mmt4d_function_v2<Lhs,Rhs,Out>(march, epilogue)` 从三个 `PackedPtr` 类型取得
元素类型、MB/NB/KB、RHS 块内顺序和输出布局。它按 RHS 类型选择普通矩阵或 transb。
量化矩阵使用独立的 `get_spe_mmt4d_quantize_function_v2`。
普通矩阵工厂返回 `spe_mmt4d_function_def`，量化工厂返回 `spe_mmt4d_quantize_function_def`。两者的 memref 签名相同，同一变量可以持有不同块的入口。
普通矩阵使用 scalar 或 IME2，transb 使用 scalar 或 RVV，量化矩阵使用 scalar、IME1 或 IME2。
工厂按架构、VLEN 和 epilogue 查询对应的 v2 实例，找不到实例时返回空。
浮点实现统一放在 `src/<arch>/spe_mmt4d_v2.cc`。scalar 的同一乘加循环按 RHS 布局处理普通矩阵和 transb，
RVV 提供 transb，IME2 提供普通矩阵。量化实现位于 `spe_mmt4d_quantize_v2.cc`。
scalar 在同一张 `func_table` 中登记两种 RHS 顺序。各架构的 `spe_kernel_helper.h` 将 v2 工厂声明集中在一起。
`inc/spe_kernel_cxx_v2.h` 按 scalar、RVV、IME1、IME2 集中列出各架构支持的直接入口。函数类型和声明宏在 `inc/spe_kernel_func_types_v2.h`，内核共用的字节寻址与量化块映射在 `src/spe_kernel_common_inner_v2.h`。

`spe_mmt4d_v2` 和 `spe_mmt4d_quantize_v2` 的直接入口使用相同的参数顺序。
LHS、RHS、输出三个 `PackedPtr` 各自后跟一个 `STATIC_RANGE_ARGS(..., 2)`，
即 `const std::array<int64_t, 2>&`，元素是有符号字节步长。最后依次传 M、N、K、epilogue 的行列起点和参数指针。
两个直接入口的模板参数依次为 LHS、RHS、输出视图类型和 epilogue 位掩码。
两者的函数指针类型同为 `spekernel::spe_mmt4d_v2_function_def<Lhs,Rhs,Out>*`。
顶层同名函数调用已编译的 scalar 实例。块尺寸、RHS 顺序、输出布局和 epilogue 的组合必须有对应实现。
等价的折叠布局和更强的对齐沿用同一个实例。运行时需要探测支持情况时使用工厂。
已知目标架构时也可以在对应架构命名空间内直调已提供的实例。
旧调用方通过 `spe_mmt4d_entry_v2<Lhs,Rhs,Out,Kernel>` 传入原有 15 个 memref 实参。
它将每个有符号字节 offset 加到基址上，构造视图，并将原来的三组步长直接传给指定的 `Kernel`。
RVV transb 在 RHS 的 N 块紧凑时可连续处理多个块。非紧凑或反向的 N 块按传入的字节步长分别定位。
IME1 的 requant 内核按 RHS、输出和元数据的实际步长一次处理多个 N 块。
DEQUANT 汇编每次接收一个 N 块。HP requant 在 bias 指针为空且 bias 块步长非零时也逐块调用，保持空 bias 语义。
scalar 的普通整元素量化路径先完成整数点积及行列零点修正，再转为 FP32。requant 在转换到整数输出前作饱和处理。
scalar 浮点内核分别使用 LHS、RHS 的 K 块字节步长。要求紧凑 K 块的架构内核使用单个 tile 的字节数作为 K 块步长。
对于普通整元素输入，LHS 使用逻辑轴 (M,K)，RHS 使用
(N,K)。transb 在行优先块网格中使用 `TileLayout<C<kb>,R<nb>>`，物理布局为
`[nc,kc,kb,nb]`。相邻同轴折叠可以使用上游类型库的等价转换。

平铺输出用 `Tile2D<1,1>`。对行主序 `C[M,N]`，列连续，物理行距
`P >= N * sizeof(T)`，传入 `out_stride = {MB * P, P}`。两个步长分别跨 M 块和块内一行。原有
`blockwise_output=true` 使用完整的 MB×NB 输出块，两个步长分别跨 M 块和 N 块。
固定 8×8 的 repack 系列有自己的 v1 接口。亚字节类型的 tile 尺寸按存储单元
书写，x4×x4 输入沿 K 成对，x8×x4 的 RHS 沿 N 成对。原有 K 尾块、对齐、
全局 `m_start/n_start` 以及 `spe_epilogue_params_t` 的要求同样适用于 v2。

以下调用直接计算一个 8×32 的输出块。RHS 的每个 8×32 小块按 K、N 顺序存储。

```cpp
#include "spe_kernel_cxx_v2.h"

using namespace mlir::speir;
namespace sk = mlir::speir::spekernel;
void multiply_tile(ConstPackedPtr<float, Tile2D<8, 8>> lhs,
                   ConstPackedPtr<float, TileLayout<C<8>, R<32>>> rhs,
                   PackedPtr<float, Tile2D<1, 1>> out) {
    sk::spe_mmt4d_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                     ConstPackedPtr<float, TileLayout<C<8>, R<32>>>,
                     PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>(
        lhs, {lhs.tile_bytes, lhs.tile_bytes}, rhs, {rhs.tile_bytes, rhs.tile_bytes},
        out, {8 * 32 * sizeof(float), 32 * sizeof(float)}, 8, 32, 8, 0, 0, nullptr);
}
```

### `spe_permute`

- 状态（Status）：元素字节数 1、2、4 的注册组合为 `stable`
- Scope：`spekernel`
- 证据：二维 permute 声明、目标特化和注册信息已交叉核对

#### 架构（Arch）

按架构列出元素字节数特化；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  ```
#### 模板参数（Template）

```cpp
template <size_t element_bytes>
void spe_permute(void *in, int64_t in_offset,
                 const std::array<int64_t, 2> &in_stride,
                 void *out, int64_t out_offset,
                 const std::array<int64_t, 2> &out_stride,
                 const std::array<int64_t, 2> &in_size,
                 void *cache_buffer);
```

#### 接口（API）

offset 和 stride 单位是字节。`in_size` 是二维输入范围；具体排列由上层
调度契约决定。`cache_buffer` 是实现 scratch，是否允许为空必须遵循调用方
契约。

#### 参考语义（ref）

```text
for each source coordinate:
  read source using in_stride
  write the permuted coordinate using out_stride
```

#### 示例（example）

```cpp
spe_permute<sizeof(float)>(in, 0, in_stride, out, 0, out_stride,
                           {rows, cols}, cache_buffer);
```

#### 性能说明（Performance notes）

使用已注册的元素宽度和目标特化；如果消费者可以直接接受目标布局，应避免额外
生成中间 transpose。

#### 已知陷阱（Known pitfalls）

- `element_bytes` 必须与实际对象表示一致。
- stride 仍是字节，即使周围的扩展 API 使用元素 stride。

#### 证据

二维布局语义、元素宽度和目标调度结果已完成交叉核对。


## 扩展 NN 算子

### `spe_im2col_2d_nc`

- 状态（Status）：已列出的 RVV 几何/dtype 组合为 `stable`
- Scope：`spekernel_ext`
- 证据：scalar 参考、RVV 特化和几何注册信息已交叉核对

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_im2col_2d_nc<float, 3, 3, 1, 1>(...);
  template void spe_im2col_2d_nc<_spe_fp16_, 3, 3, 1, 1>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_im2col_2d_nc<float, 1, 1, 2, 2>(...);
  template void spe_im2col_2d_nc<float, 3, 3, 1, 1>(...);
  template void spe_im2col_2d_nc<_spe_fp16_, 3, 3, 2, 2>(...);
  template void spe_im2col_2d_nc<float, 7, 7, 2, 2>(...);
  template void spe_im2col_2d_nc<int8_t, 1, 1, 1, 1>(...);
  ```
RVV int8 supports `(kh,kw,sh,sw)` tuples `(1,1,1,1)`, `(1,1,2,2)`,
`(3,3,1,1)`, `(3,3,2,2)`, `(5,5,1,1)`, `(5,5,2,2)`, `(7,7,2,2)`,
`(1,3,1,1)`, `(3,1,1,1)`, `(1,7,1,1)`, `(7,1,1,1)`. It coalesces contiguous window-row columns into wide byte-vector copies
and combines padding runs; 1x1 stride-one copies the whole output row at once.
Single-column windows reuse input rows across adjacent output windows.
Grouped channels retain per-pixel vector copies, selected from the physical
pixel stride. The floating implementations keep their existing window-reuse
algorithms. Grouped channels and row pitch remain supported. Artifact selection requires an exact geometry match.
The fixed-geometry ABI also requires an explicit scalar instance, checked by
`IsSpeIm2col2dNcSpecialized`. A namespace selector's scalar fallback does not
guarantee that a template symbol exists. Unit dilation alone is insufficient:
unlisted geometries use `spe_im2col_2d_nc_common`, with runtime geometry and the
same element-stride and local-output-buffer contracts.
#### 模板参数（Template）

```cpp
template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(
    void *data_im, void *data_col,
    std::array<int64_t, 2> i_size,
    std::array<int64_t, 2> i_stride,
    std::array<int64_t, 2> o_start,
    std::array<int64_t, 2> o_size,
    int64_t pad_t, int64_t pad_l,
    int64_t group_channels, int64_t input_channels,
    void *pad);
```

`T` 通常为 `float` 或 `_spe_fp16_`。`kh`、`kw`、`sh`、`sw`
在编译期固定，dilation 固定为 1。`group_channels` 是每个 group 的输入
通道数；group 为 1 时等于 `input_channels`。

#### 接口（API）

`data_im` 是 NHWC 输入平面 `[ih, iw, input_channels]`，batch 维由外层循环负责。
`i_size` 为 `{ih, iw}`；`i_stride` 为
`{ih_stride, iw_stride}`，单位是元素，连续 NHWC 通常为
`{iw * input_channels, input_channels}`。`o_start` 是全局输出平面的起点，
`o_size` 是当前 tile 的 `{oh, ow}`。`data_col` 必须连续，逻辑形状为
`[oh*ow, kh*kw*group_channels]`。`pad` 可为空，默认填零。
输入 H/W 可以带 stride，但输出 scratch 必须按约定连续。alias 不属于公共保证。
Split 通道视图的 `iw_stride` 可以大于逻辑 `input_channels`；连续拷贝多个
窗口列必须同时满足 `group_channels == input_channels` 和
`iw_stride == input_channels`，否则按每个像素的物理 stride 分别 gather。
scalar 模板及 common 形式均遵循此规则。

#### 参考语义（ref）

```text
for each local output (lh, lw):
  for each kh/kw tap:
    if source coordinate is in bounds:
      gather group_channels values from NHWC input
    else:
      write pad value
```

#### 示例（example）

```cpp
std::array<int64_t, 2> i_size{ih, iw};
std::array<int64_t, 2> i_stride{iw * ic, ic};
spe_im2col_2d_nc<float, 3, 3, 1, 1>(
    input_nhwc, col_tile, i_size, i_stride,
    {oh_start, ow_start}, {oh_tile, ow_tile},
    pad_top, pad_left, ic / groups, ic, nullptr);
```

#### 性能说明（Performance notes）

group 为 1 且横向 dilation 为 1 时，可以对连续水平区间使用批量复制；分组
场景只收集 `group_channels` 个通道。RVV 特化避免了运行时几何分派。

#### 已知陷阱（Known pitfalls）

- `i_stride` 是元素单位；不要传入公共 memref 的字节 stride。
- `data_col` 必须覆盖所有输出像素、kernel tap 和 padding 元素。
- 此特化只支持 dilation 1；其他 dilation 应使用通用形式并重新核对状态。

#### 证据

scalar 参考语义、RVV 特化范围、padding 行为和调度键已完成交叉核对。

### `spe_im2col_2d_nc_common`

- 状态（Status）：`stable`
- Scope：`spekernel_ext`
- Evidence: 17 参数 ABI 注册、标量导出与选择器已交叉核对；rvv 实例与标量参考在
  K3 上逐位一致（`spacemit_spekernel_ext_rvv_copy_unit_test`，含 dilation/分组视图/
  pad/尾块），并在 qemu 上跑过 419 万组几何的逐位对拍。

The common ABI is the lowering fallback for dilated convolutions and for
geometries absent from the fixed-template inventory. Scalar and rvv instances are
exported for FP32, FP16 and int8; the artifact selector is dtype-keyed (the
geometry is a runtime argument) and picks rvv whenever the target carries it,
with the scalar reference as the fallback.

**性能边界（重要）**：rvv 实例按运行时几何在内部分派两种主体，收益方向相反，见
`doc/benchmark.md`：

- **patch extraction**（`K == S`、无 dilation、无 padding、单 group）：窗口正好平铺输入，
  内核按「源顺序」走一遍（源是单条顺序流），K3 实测比参考快 **1.49~1.95x**（K=4/8/16/32）。
- **其余几何**（dilation、重叠或带 padding 的窗口、拆分通道视图）：退化为逐 run 拷贝，
  K3 实测比参考的逐 run `memcpy` **慢约 10%**。

选择器是 dtype 唯一键控、无法按几何分流，所以这是一个整体取舍：K=S 类几何占主导的模型净赚，
只有 dilation 类几何的模型净亏约 10%。

#### 架构（Arch）

几何全部是 runtime 参数，dtype 就是实例化的全部 surface：

- `scalar`（语义参考）：
  ```cpp
  template void spe_im2col_2d_nc_common<float>(...);
  template void spe_im2col_2d_nc_common<_spe_fp16_>(...);
  template void spe_im2col_2d_nc_common<int8_t>(...);
  ```
- `rvv`：
  ```cpp
  template <> void spe_im2col_2d_nc_common<float>(...);
  template <> void spe_im2col_2d_nc_common<_spe_fp16_>(...);
  template <> void spe_im2col_2d_nc_common<int8_t>(...);
  ```
与 scalar 逐位一致（纯 gather/搬运）。两个主体：
  - **tiled**（`dh == dw == 1 && pad_t == pad_l == 0 && kh == sh && kw == sw` 且通道块像素内连续
    且整个 tile 在界内）：对每个输出行，按 tap 行 → 输出像素的顺序走源，源指针每步前进一个
    `kw*group_channels`，即整条源行是顺序读；目标每步跨一个像素块 `kh*kw*group_channels`。
    没有 clamp、没有 pad 段、没有越界判断。
  - **guarded**（其余）：`dw == 1` 且通道块像素内连续时，内点整行 tap 一次宽拷贝（走
    `spekernel::rvv::spe_memcpy`，worker 侧搬移的内核 ABI）、边界像素带左右 padding 段；
    否则每个 tap 一次通道向量拷贝；输入行越界时整行 tap 一次填 pad。
  两种主体都不做垂直行复用：几何是 runtime，行缓存需要 ABI 没有的 scratch。

#### 模板参数（Template）

```cpp
template <typename T>
void spe_im2col_2d_nc_common(
    void *data_im, void *data_col,
    std::array<int64_t, 2> i_size,
    std::array<int64_t, 2> i_stride,
    std::array<int64_t, 2> o_start,
    std::array<int64_t, 2> o_size,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw,
    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l,
    int64_t group_channels, int64_t input_channels, void *pad);
```

#### 接口（API）

内存布局和 stride 契约与特化形式相同；dilation 改为运行时参数，tap 的输入坐标
使用 `khi * dh` 和 `kwi * dw`。scalar 参考中 `pad` 可为空并默认填零。

#### 参考语义（ref）

```text
row = output_row * sh + khi * dh - pad_t
col = output_col * sw + kwi * dw - pad_l
gather valid group channels, otherwise write pad value
```

#### 示例（example）

```cpp
spe_im2col_2d_nc_common<float>(
    input, col, {ih, iw}, {iw * ic, ic}, {0, 0}, {oh, ow},
    kh, kw, sh, sw, dh, dw, pad_t, pad_left, ic, ic, nullptr);
```

#### 性能说明（Performance notes）

通用形式失去编译期特化，收益完全取决于几何：`K == S` 的 patch extraction 是它的主场景
（K3 实测快 1.49~1.95x），其余几何慢约 10%。两条曲线都在 `doc/benchmark.md`
（`spe_im2col_patch_*` / `spe_im2col_common_*`）里；引用收益时必须指明是哪一类几何。

#### 已知陷阱（Known pitfalls）

- 收益分几何：`K == S` 赚 1.49~1.95x，其余几何亏约 10%；不要笼统宣称「rvv 通用形式更快」。
- stride 仍是元素单位，不能与公共 kernel 的字节 stride 混淆。

#### 证据

通用几何、dilation、padding 和默认调度行为已完成核对。

### `spe_conv2d_dw_nc` / `spe_pool2d_avg_nc` / `spe_pool2d_max_nc`

- 状态（Status）：已列出的 scalar 参考 + RVV 特化为 `stable`（K3 实测：行表单测 15/15、
  tile compiler e2e 31/31）
- Scope：`spekernel_ext`
- 证据：行表 ABI 契约、三种 staging（DDR 帧 / DDR 行缓冲 / TCM 直连）、dilation、
  avg include/exclude-pad 除数、RVV interior/edge 与 artifact 注册已交叉核对

#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw,
          size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T *const *input_rows, void *weight, void *out,
                         int64_t input_row_count,
                         int64_t valid_w_begin, int64_t valid_w_end,
                         int64_t iw_stride, int64_t cin,
                         int64_t oh, int64_t ow,
                         int64_t oh_stride, int64_t ow_stride,
                         void *epilogue, void *pad);
template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T *const *input_rows, void *weight, void *out,
                             int64_t input_row_count,
                             int64_t valid_w_begin, int64_t valid_w_end,
                             int64_t iw_stride, int64_t cin,
                             int64_t oh, int64_t ow,
                             int64_t oh_stride, int64_t ow_stride,
                             int64_t kh, int64_t kw,
                             int64_t sh, int64_t sw,
                             int64_t dh, int64_t dw,
                             void *epilogue, void *pad);
// pad：[cin] 逐通道窗口填充值（nullptr = 字面 0；QDQ zero-point 轮之前的
// 编译态恒为 nullptr）。dw arity 14；dw_common arity 20（将 kh/kw/sh/sw/dh/dw
// 移至运行时参数，支持任意 dilation 与非对称几何）。
// spe_pool2d_avg_nc：尾部多 int64_t count_include_pad（arity 12）；
// spe_pool2d_max_nc：无 epilogue（arity 11）。
```

#### 接口（API）

输入是**行表**：`input_rows[i]` 指向逻辑窗口行 `i` 的 `valid_w_begin` 列元素，
整行图像 padding 时为 `nullptr`；`input_row_count` 是表长（kernel 只读
`[0, (oh-1)*sh+(kh-1)*dh+1)`）。tap `(ohi,khi,kwi)` 读行 `ohi*sh+khi*dh`、列
`owi*sw+kwi*dw`，有效当且仅当行非空且列在 `[valid_w_begin, valid_w_end)`；
kernel 从行基址偏移 `(col-valid_w_begin)*iw_stride` 取数。**无效 tap 从不触碰内存**。
kernel 不接收 residency/staging 信息——DDR 帧、环形行缓冲、TCM 直连由调用方归一成行表。

#### 参考语义（ref）

```text
dwconv: 有效 tap 进 FMA；无效 tap 贡献 pad == nullptr ? 0 : pad[c]（乘对应 tap 权重，
        与真实输入同权参与累加）；bias/clip 走尾部 epilogue。
avg:    divisor = count_include_pad ? kh*kw : 本位置有效 tap 数（零 tap 窗写 0）。
max:    有效 tap 取 max；浮点 seed = -infinity，整数 seed = dtype minimum；
        全 padding 窗得 seed。浮点 NaN 不覆盖数值，+0 优先于 -0；全 NaN 窗得 -inf。
        （pool 尚无 pad 向量，padding 语义不变）。
```

#### AveragePool epilogue contract

Every listed scalar/RVV average-pool geometry exports both
`EPILOGUE_TYPE_NONE` (preserve the signed average) and
`EPILOGUE_TYPE_MINMAXCLIP` (legacy ReLU on the average). The selector and retained
symbols distinguish these template instantiations. Plain ONNX AveragePool uses
`NONE`; padding/divisor selection never implies activation. Both instances use
the same twelve runtime arguments and element-unit strides.

The scalar fallback additionally exports k3s2d1 average pooling with
`float, NB=32` and `_spe_fp16_, NB=64`, for both epilogues. These match the
compiler's dtype-selected channel blocks. This geometry remains on scalar
when RVV is enabled; it has no corresponding RVV specialization. The standalone
FP32/FP16 E2E cases validate its include/exclude-pad behavior on x86 only.

#### 性能说明（Performance notes）

Floating AveragePool uses whole-call RVV interior / edge paths; DWConv also
provides per-position hybrid paths. The FP16 3x3/s1/d1 interior path shares ten
union-column loads across eight adjacent outputs with f16mf2 loads and f32m1
accumulators. Channel strip-mining keeps the eighteen live vector groups within
the register budget at any VLEN. Each output retains ordered FP32 tap addition,
FP32 division and a single FP16 output conversion; edge divisors are unchanged.
Floating DW exports NB16/32/64/128 for FP32/FP16 with ADD_BIAS_MINMAXCLIP
for 3x3/s1,s2, 5x5/s1,s2, 7x7/s1 and 3x3/s1/d2. The RVV selector and kernel
reject a packed NB above `min(128, 2 * VLEN_bits / element_bits)`. Within a
valid NB, live `cin` selects FP32 m1/m2 for 8/4 adjacent outputs, or FP16
mf2/m1/m2 with widening FP32 accumulation for 8/4/2 outputs. Packed tap
pitch remains NB for channel tails.

For signed DW REQUANT, see [quantized depthwise](#dense-depthwise-and-matrix-vector-requantization).
MaxPool classifies each output row and runs the existing paired interior loop
on its fully valid contiguous column interval. Only left/right fringes and
rows containing missing taps use the edge loop. This applies to f32/f16/i8
without changing the row-table ABI. The floating measurements below are
historical and do not describe current int8 performance.
（K3, 16x16x32, kernel 时间）：

- interior（整调用全有效：全行非空 + `valid_w_begin==0` + 全列跨度）：max f32 5.67us /
  max f16 8.70us / avg f32 24.6us / avg f16 39.5us / dw f32 6.19us / dw f16 8.58us——与
  v1 dense-frame kernel 持平（max f32 5.76 / avg f16 42.5），pool 在列格点对齐
  （`sw%dw==0`）时相邻输出列共享 tap 列加载。
- hybrid（整调用不满足 interior 时的逐位置切分）：**密集性是逐输出位置的性质**——输出列
  `owi` 密集 iff 其整个 tap 列跨度落在 `[valid_w_begin, valid_w_end)` 内，输出行 `ohi`
  密集 iff 其 kh 个行表项全非空。每行的密集中段走 interior 的列级联（行指针按
  `-valid_w_begin*iw_stride` 重定基到窗口列 0），仅左右边界列与含 null 行的行走 edge
  路径。SAME padding 使编译器折叠的整行调用恒有 `valid_w_begin>0`，此前整调用全落
  edge（MobileNetV2 dwconv 单算子比 default impl 慢 2-4x 的根因），切分后恢复
  1.0-2.5x。
- edge（null 行 + 截断列范围）：max f32 19.4us / dw f32 25.8us——有效 kwi 区间算术推导，
  无 tap 数组；相比 interior 的开销是边界语义正确性的代价（v1 无 edge 路径，
  以零填充当数据计算）。

#### 已知陷阱（Known pitfalls）

- TileCompiler 发射的行表是静态 `std::array<const T*, N>`（调用点临时量经 `.data()`
  交出 decayed 指针，临时量生命周期覆盖整个调用表达式）；native dispatch 则在
  ReDispatch 中规划每 worker 的运行时行表容量。一个指针指一行 `[W, C]` 输入，
  N 由调用的输出行数决定（`(oh-1)·sh+(kh-1)·dh+1`，可超过 kernel h）；调用方必须保证
  `input_row_count` 覆盖几何触达的行数。
- interior 判定的**行需求从 `oh` 推导、列需求从 `ow` 推导**（`WindowFullyValid`）。
  历史版本两者都从 `ow` 推导，`oh != ow` 的全有效窗口（含编译器发射的 oh==1 宽调用与
  多行宽块调用）被误判 non-interior 而落入 edge 路径——数值正确但慢数倍。
  Max 的 RVV kernel 在每行内切分 interior/edge；浮点 Avg 的 `WindowFullyValid`
  仍是整调用判定，且要求 `valid_w_begin == 0`。因此 Avg 调用方应分离 padding
  边界，并将内部行指针重定位到首窗口的输入列；不能只传负的 begin 而期望进入
  interior。INT8 Avg 按窗口收集有效 tap，不使用这项整调用快路径判断。
- **weight 是一个 padded `[kh, kw, nb]` 通道块**（packed weight 的逐块平面，尾块补零）：
  kernel tap 步长为模板 `nb`、只读每 tap 前 `cin` 个通道。per-block staging 拷整块
  （不能按 `c_count` 截断，否则尾块 tap 交错排错——144 通道形状曾整尾块算错，
  被后继 1x1 投影稀释而长期未被发现）。
- `iw_stride` 是相邻逻辑 W 列的元素 stride（staged 帧 = c_count；直连视图 = 物理 W stride），
  与 v1 的 gather stride 含义不同。
- dilation（`dh/dw`）是模板参；selector 以完整有效几何键控，膨胀调用不会落到 dense-tap 实例。
  对于上述 6 组固定几何之外的任意正整数 `(kh, kw, sh, sw, dh, dw)`（含任意 `dilation` 与非对称几何），
  `SupportsSpeConv2dDwNcCommon` / `SelectSpeConv2dDwNcCommonNs` 路由到 `spe_conv2d_dw_nc_common<T, nb, epilogue_type>`，
  在 RVV 侧按水平有效 tap 区间 `[k_lo, k_hi)` 的分段常量 run 分解执行，单 run 内提升 padding 贡献并走无边界分支的多输出向量块。

#### 证据

scalar 参考与 RVV 特化对独立 naive 实现逐点对拍（dense/W-strided/ring 行布局、
null 行、include/exclude-pad、-inf 输入、通道尾块、stride 2 / dilation 2 几何）；
tile compiler e2e（DDR 帧 / 行缓冲 / TCM 直连三路 staging）在 K3 实测通过。

### `spe_conv2d_dw_nc`

- 状态（Status）：已列出的 RVV `nb=32` 组合为 `stable`（**v1 legacy**：tile compiler
  已迁移到 v2 行表 ABI，此 kernel 只为已存在的 v1 生成物保留）
- Scope：`spekernel_ext`
- 证据：depthwise 参考、RVV 特化、epilogue 和注册信息已交叉核对

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<_spe_fp16_, 32, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<_spe_fp16_, 32, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<float, 32, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw,
          size_t epilogue_type>
void spe_conv2d_dw_nc(void *in, void *weight, void *out,
                      int64_t ih, int64_t iw, int64_t cin,
                      int64_t oh, int64_t ow,
                      int64_t ih_stride, int64_t iw_stride,
                      int64_t oh_stride, int64_t ow_stride,
                      void *epilogue);
```

`nb` 是向量/通道 block；`cin` 是运行时实际通道数，不能超过 `nb`。
`weight` 按 padded `[kh, kw, nb]` 保存当前通道块（packed weight 的逐块平面，尾块补零）；kernel tap 步长为模板 `nb`，只读每 tap 前 `cin` 个通道。

#### 接口（API）

输入是已经准备好的 `[ih, iw, cin]` receptive field，输出是
`[oh, ow, cout]` 视图。四个 H/W stride 都是元素单位。epilogue 指针解释为
`spe_epilogue_params_t<float> *`；bias 为 f32，可以为空，clip 边界从
`MinMaxClip` 读取。epilogue 为空表示无 bias 且不限制范围。内部使用 float
累加，写回时转换为 `T`。

#### 参考语义（ref）

```text
for each output pixel and channel c:
  acc = sum input[pixel + tap, c] * weight[tap, c]
  acc += bias[c] when supplied
  clamp when requested
  output[pixel, c] = cast<T>(acc)
```

#### 示例（example）

```cpp
spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1,
                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    tile_input, packed_weight, output,
    ih, iw, std::min<int64_t>(cin, 32), oh, ow,
    iw * 32, 32, ow * 32, 32, &epilogue_params);
```

边界和 padding 应先由 `spe_tile_cpy_nc` 处理；该计算 kernel 不做边界判断。

#### 性能说明（Performance notes）

RVV 将通道循环向量化，并支持尾部通道的 `cin` 截断。显式输入/输出
stride 允许在完整 tensor 视图和 tile-local scratch 之间切换。

#### 已知陷阱（Known pitfalls）

- stride 是元素单位，不是字节。
- `cin` 是当前 tile 的实际尾部大小；不能对所有 tile 都传 `nb`。
- 一个 epilogue 组合通过运行时字段覆盖 bias-only、clip 和 bias-plus-clip，不存在
  独立的 `ADD_BIAS` 特化。

#### 证据

depthwise 计算、尾部通道、epilogue 和 padding 前置条件已完成核对。

### `spe_pool2d_avg_nc`

- 状态（Status）：已列出的 RVV 组合为 `stable`；通用形式为 `unverified`
- Scope：`spekernel_ext`
- 证据：平均池化参考、RVV 组合、stride 和 epilogue 已交叉核对

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pool2d_avg_nc<float, 32, 2, 2, 2, 2, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  template void spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw,
          size_t epilogue_type>
void spe_pool2d_avg_nc(void *in, void *out,
                       int64_t ih, int64_t iw, int64_t cin,
                       int64_t oh, int64_t ow,
                       int64_t ih_stride, int64_t iw_stride,
                       int64_t oh_stride, int64_t ow_stride);
```

#### 接口（API）

输入是已经准备好的 dense receptive field，输出是 NHWC tile。H/W stride 使用
元素个数。平均值除以精确的 `kh * kw`；padding 已由前置 tile 阶段填零，
不会因为边界窗口而改变除数。当前 RVV 的 clip 组合会按其运行时字段执行裁剪。

#### 参考语义（ref）

```text
for output pixel and channel:
  sum all kh*kw input taps
  output = sum / (kh*kw)
  optionally clamp
```

#### 示例（example）

```cpp
spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(
    tile_input, output, ih, iw, cin, oh, ow,
    iw * 32, 32, ow * 32, 32);
```

#### 性能说明（Performance notes）

RVV 在通道维度上使用向量化，并在 3x3 路径中合并相邻输出列。dense tile 让内层
循环不需要重复判断边界。

#### 已知陷阱（Known pitfalls）

- stride 是元素单位。
- padding 是零填充，不是边界窗口减少除数。
- 通用运行时几何必须重新确认注册信息。

#### 证据

平均池化的除数、padding、clip 和目标特化已完成核对。

### `spe_pool2d_max_nc`

- 状态（Status）：已列出的 RVV 组合为 `stable`；通用形式为 `unverified`（**v1 legacy**：编译器已迁移 v2 行表 ABI）
- Scope：`spekernel_ext`
- 证据：最大池化参考、RVV 组合、stride 和 epilogue 已交叉核对

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pool2d_max_nc<float, 32, 2, 2, 2, 2, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_max_nc<float, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pool2d_max_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_max_nc<_spe_fp16_, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(...);
  ```
#### 模板参数（Template）

模板参数与 `spe_pool2d_avg_nc` 相同，函数名改为
`spe_pool2d_max_nc`，并使用已登记的 max-pool epilogue 组合。

#### 接口（API）

H/W stride 使用元素个数。输入是 dense receptive field；输出为每个窗口的最大值。
某些 epilogue 组合会额外执行零截断，具体由模板位掩码决定。

#### 参考语义（ref）

```text
acc = lowest representable value
for each tap: acc = max(acc, input[tap])
optionally acc = max(acc, 0)
store acc
```

#### 示例（example）

```cpp
spe_pool2d_max_nc<float, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(
    tile_input, output, ih, iw, cin, oh, ow,
    iw * 32, 32, ow * 32, 32);
```

#### 性能说明（Performance notes）

RVV 向量化通道维度；dense tile 让内层循环不需要边界判断。

#### 已知陷阱（Known pitfalls）

- `EPILOGUE_TYPE_NONE` 和带零截断的组合是不同模板特化。
- 不要把公共 kernel 的字节 stride 直接传给这里的元素 stride 参数。

#### 证据

最大值语义、零截断、stride 单位和目标特化已完成核对。

### `spe_reduce_max_nc` / `spe_reduce_max_cn`

- Status: `stable`; scalar and RVV exports cover all three types below and are verified on K3 hardware.
- Scope: `spekernel_ext`.
- Registered types: matching `float`, `_spe_fp16_`, or `int8_t` input/output; `EPILOGUE_TYPE_NONE` only.

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t c, int64_t n, int64_t n_start, void *epilogue);

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

- `_nc` (trailing-axis): input `[N, C]` to output `[N, 1]`, reducing `c` contiguous trailing elements along `in_stride[1] == sizeof(T)` for each of `n` rows along `in_stride[0]`.
- `_cn` (non-trailing-axis): input `[C, N]` to output `[1, N]`, reducing `c` strided rows along `in_stride[0]` for each of `n` contiguous columns along `in_stride[1] == sizeof(T)`.
- Offsets and strides are bytes; `out_stride[0] == sizeof(T)`; positive `c` and `n` are required; `n_start` does not offset already-positioned pointers; `epilogue` is unused.
- Seeded from the first element along the reduction axis, preserving `-infinity`, negative int8 values, and IEEE `fmax` NaN semantics. No scratch required; input/output must not overlap.

### `spe_reduce_min_nc` / `spe_reduce_min_cn`

- Status: `stable`; scalar and RVV exports cover `float`, `_spe_fp16_`, and `int8_t` with `EPILOGUE_TYPE_NONE`, verified on K3 hardware.
- Scope: `spekernel_ext`.
- Identical 10-argument `_nc` (trailing `[N, C] -> [N, 1]`) and `_cn` (non-trailing `[C, N] -> [1, N]`) ABI and invariants as `spe_reduce_max_{nc,cn}`, using `fmin` for floating types and signed `min` for `int8_t`, seeded from the first element along the reduction axis (preserving `+infinity` and all-NaN windows).

### `spe_reduce_sum_nc` / `spe_reduce_sum_cn`

- Status: `stable`; scalar and RVV exports cover `float` and `_spe_fp16_` with `EPILOGUE_TYPE_MINMAXCLIP`, verified on K3 hardware.
- Scope: `spekernel_ext`.
- Identical 10-argument `_nc` (trailing `[N, C] -> [N, 1]`) and `_cn` (non-trailing `[C, N] -> [1, N]`) ABI as `spe_reduce_avg_{nc,cn}` without division by `c`. Scalar accumulates in `double`; RVV widens `fp16` loads to `fp32` (`e16m2 -> f32m4`), accumulates in `fp32` (`vfredusum` for `_nc`, two-chain unrolled column accumulation for `_cn`), applies optional `MINMAXCLIP` (null disables clipping; NaN is preserved), and narrows once at store.

### `spe_reduce_avg_nc` / `spe_reduce_avg_cn`

- 状态（Status）：float/fp16 的 `EPILOGUE_TYPE_MINMAXCLIP` 组合为 `stable`
- Scope：`spekernel_ext`
- 证据：声明、scalar/RVV 实现、artifact/ABI 注册与 Default/TileCompiler lowering 一致；RVV 已通过 K3 实机测试（`spacemit_spekernel_ext_reduce_unit_test`）
- 语义分类：nn

#### 架构（Arch）

- `scalar`：float/fp16；`double` 累加并除以 `c`，作为参考实现。
- `rvv`：float/fp16；`_nc` 沿末轴连续规约维向量化并在末尾执行一次 `vfredusum`，`_cn` 沿连续输出列维向量化并对规约行做双链展开累加。fp16 加载后均扩展到 f32 累加与除法，最终写回时窄化一次（避免 fp16 中间和溢出）。

两种架构均显式实例化：

```cpp
template void spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>(...);
template void spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(...);
template void spe_reduce_avg_cn<float, float, EPILOGUE_TYPE_MINMAXCLIP>(...);
template void spe_reduce_avg_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(...);
```

#### 接口（API）

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t c, int64_t n, int64_t n_start, void *epilogue);

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
    int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

- `_nc`：输入 `[N, C]` -> 输出 `[N, 1]`（末轴规约），`c` 为规约长度，`n` 为外层行数。
- `_cn`：输入 `[C, N]` -> 输出 `[1, N]`（非末轴规约），`c` 为规约行数，`n` 为连续输出列数。
- 偏移与步长均为字节，`in_stride[1] == sizeof(in_type)`，`out_stride[0] == sizeof(out_type)`，`n_start` 不移动已偏移指针。`epilogue == nullptr` 不裁剪；否则指向 `spe_epilogue_params_t<float>`。

#### 已知陷阱（Known pitfalls）

- The extension uses `n=window_elements`, `c=channel_count`; public kernels
  retain their own separately scoped contract.
- 该扩展 ABI 与第三方同名 kernel 位于不同命名空间；调度必须同时指定
  `spekernel_ext` scope。
- 名称查询不能区分两个同名实现；codegen 必须使用 `(scope, func_name)` ABI key。

#### 证据

声明、scalar/RVV 实现、f32/fp16 数值测试、artifact selector、namespace-aware
ABI、NHWC lowering、x86 执行和 riscv64/A100 QEMU 执行已完成核对。

### `spe_mv`

Scope: `spekernel_ext`. FP32/FP16 accumulation is FP32. Bias is nullable and
uses the compute dtype `T`, unlike MMT4D's FP32 bias epilogue.

```cpp
// One signature for scalar, RVV and IME2; perm_inner is always explicit.
template <typename T, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>
void spe_mv(void *vec, void *weight, void *bias, void *out,
            int64_t k, int64_t m, void *epilogue);
```

`vec[k]`, optional `bias[m]` and `out[m]` have their true logical sizes.
Weights have `nc=ceil(m/nb)` and `kc=ceil(k/8)` blocks when packed. The
`Conv2dMmt4dPackWeightOp` initializer retains a leading singleton group axis.
The supported floating epilogues are NONE and MINMAXCLIP; clip reads
`spe_epilogue_params_t<float>`. A null clip parameter uses `T`'s value range.

| Layout | FP32 | FP16 |
| --- | --- | --- |
| Row-major `[m,k]`, `1,1,...,false` | RVV / scalar | IME2 / RVV / scalar |
| `[nc,kc,32,8]`, `32,8,...,false` | Not registered | IME2 / scalar |
| `[nc,kc,8,16]`, `16,8,...,true` | RVV / scalar | Not registered |
| `[nc,kc,8,32]`, `32,8,...,true` | Not registered | RVV / scalar |

IME2 selection requires its registered VLEN=1024 artifact. Shared SE
specialization chooses the FP16 inner-K pack for an IME2/VLEN1024 target,
otherwise the 32x8 transposed-inner pack. FP32 uses the 16x8 transposed-inner pack.
This decision depends only on the target; downstream artifact selection must
preserve the prepared layout, including any scalar fallback. Both native and
TileCompiler consumers validate full packed geometry and propagate the
layout explicitly. `perm_inner=false` denotes row-major for `nb=kb=1` and
inner-K for packed weights; `true` denotes packed inner-N. IME2 exposes only
`false` specializations. The four-argument template and its symbols are removed;
all clients and generated modules must rebuild using the explicit fifth argument.

For logical weight `[n,i]`, true-layout addressing is
`(((n/nb)*kc+i/8)*8+i%8)*nb+n%nb`. RVV broadcasts one input scalar over
contiguous output-channel lanes, uses widening FMA for FP16, then adds bias
and optionally clips. It reads only true K and writes only true M, without
runtime weight repacking or padding requirements on input/bias/output.
Four independent K accumulators hide FMA latency. Cores whose FP32 VLMAX covers the dtype-specific NB
use LMUL=1; narrower cores use LMUL=4 for the same logical block. Both consume exactly the same stored layout.

```cpp
rvv::spe_mv<float, 16, 8, EPILOGUE_TYPE_NONE, true>(
    vec, packed_weight, bias, out, k, m, nullptr);
```

Contract tests: `spe_kernel_ext_packed_mv_test.cc` covers independent logical
references, K/M tails, bias, clip, and output guards for scalar/RVV. Artifact
selection tests keep the old-layout negative case. SE integration checks init
pack and forward `spe.perm_inner` agreement. Benchmarks compare row-major and
packed MV under identical geometry and measurement rules.

### `spe_tile_cpy_nc`

- 状态（Status）：rank 2 的 float/fp16 组合为 `stable`
- Scope：`spekernel_ext`
- 证据：边界复制、padding、rank 2 实现和目标组合已交叉核对

#### 架构（Arch）

按架构列出 rank 2 显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_tile_cpy_nc<float, 2>(...);
  template void spe_tile_cpy_nc<_spe_fp16_, 2>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_tile_cpy_nc<float, 2>(...);
  template void spe_tile_cpy_nc<_spe_fp16_, 2>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t rank>
void spe_tile_cpy_nc(void *in, void *out, void *pad,
                     int64_t in_channel, int64_t out_channel,
                     std::array<int64_t, rank> in_size,
                     std::array<int64_t, rank> in_stride,
                     std::array<int64_t, rank> tile_start,
                     std::array<int64_t, rank> tile_size);
```

#### 接口（API）

rank 2 时，`in` 是已经定位到通道起点的 NHWC 输入，`out` 是
dense `[tile_h, tile_w, out_channel]`。`in_size`、`in_stride`、
`tile_start` 和 `tile_size` 都是元素坐标/数量。`pad` 可为空，默认填零。
越界的 H/W 位置填充 pad，合法位置复制连续的 `out_channel` 个通道。

#### 参考语义（ref）

```text
for local h,w:
  if global h,w is in bounds: copy out_channel input values
  else: fill output channel block with pad
```

#### 示例（example）

```cpp
spe_tile_cpy_nc<float, 2>(
    input, scratch, &zero, 0, 32,
    {input_h, input_w}, {input_w * input_channels, input_channels},
    {output_h_start - pad_top, output_w_start - pad_left},
    {tile_h, tile_w});
```

#### 性能说明（Performance notes）

先用该 kernel 把边界处理转换为 dense tile，再调用 depthwise convolution 或 pooling，
可以让后续计算内层循环避免边界分支。

#### 已知陷阱（Known pitfalls）

- `in_stride` 是元素单位。
- `out_channel` 同时决定复制通道数和 dense 输出行宽，必须与后续计算 kernel
  的尾部约束一致。
- `tile_start` 可以为负值，这正是产生 padding 的方式。

#### 证据

边界坐标、padding 默认值、输出布局和 rank 限制已完成核对。

### `spe_layernorm_nc`

The floating implementation uses compile-time normalization policies defined in
`spe_kernel_ext_common_inner.h`. See [the shared implementation](normalization.md).
- 状态（Status）：`stable`
- Scope：`spekernel_ext`
- 证据：`inc/spe_kernel_ext.h` 声明、`src/scalar/spe_norm_nc.cc` 与 `src/rvv/spe_norm_nc.cc` 实现、
  `spe_kernel_artifacts.cc` 对 `float` / `_spe_fp16_` 两个实参在 scalar 与 rvv 两个命名空间下的注册一致
- 语义分类：nn

#### 架构（Arch）
- `scalar`：`template void spe_layernorm_nc<float>(...)`、`< _spe_fp16_ >(...)`
- `rvv`：同两种模板实参；两行并行归约并共享 gamma / beta，奇数末行单独处理。输入、输出按各自通道步长选择连续或跨步访存；f16 载入即加宽到 f32、写回时收窄。
- 调度与 fallback：按 dtype 在 scalar / rvv 之间选择；无 IME 路径

#### 模板参数（Template）
- `in_type`：`float` 或 `_spe_fp16_`（`static_assert` 限定）。gamma / beta 与输入同类型，归约与归一化在 f32 上做。

#### 接口（API）
```cpp
template <typename in_type>
void spe_layernorm_nc(void *  in,     int64_t in_offset,     int64_t in_row_stride,  int64_t in_chan_stride,
                      void *  gamma,  int64_t gamma_offset,
                      void *  beta,   int64_t beta_offset,
                      void *  out,    int64_t out_offset,    int64_t out_row_stride, int64_t out_chan_stride,
                      int64_t n,      int64_t c,             float   epsilon, void * workspace);
```
- 输入输出：`n` 行 × `c` 通道的二维视图。核内不假设哪个轴是哪个——一行是调用方拍平出来的。
- stride 与 offset 单位：**全部字节**。`in_chan_stride` / `out_chan_stride` 必须为正。
- 连续性：`strided`。通道步长正是同一个核同时服务两种布局的方式：channels-last 取元素大小
  （如 f32 的 4），channels-first 取归约维长度。
- 对齐与有效范围：`n > 0`、`c > 0`、`epsilon >= 0`。
- gamma / beta：各 `c` 个元素的**稠密**每通道向量，所有行共享；`beta == nullptr` 表示不加偏置。
- scratch: trailing `workspace` is reserved, currently unused and may be null. No pad or epilogue.
- 别名：支持输入输出地址、offset、各 stride 完全相同的原地调用；不支持部分重叠、逻辑行重叠，或输出覆盖 gamma / beta。

#### 参考语义（ref）
```text
for row in [0, n):
    mean = sum_c(x[row, c]) / c
    var  = sum_c(x[row, c]^2) / c - mean^2
    y[row, c] = (x[row, c] - mean) / sqrt(var + eps) * gamma[c] + (beta ? beta[c] : 0)
```
采用 spine-kernel NC 实现的 `E[x^2] - mean^2` 算法：同一遍累加 FP32 sum / square-sum，
乘 FP32 `1/c` 得到两个 moment。`c > 1` 时，以 double 计算方差相减、加 epsilon、sqrt 与倒数，
逆标准差再转回 FP32，归一化和仿射运算为 FP32。RVV 使用有序向量归约；scalar 的累加顺序不同，
不承诺逐位相同。`c == 1` 跟随 upstream scalar fallback，方差与 sqrt 使用 FP32；
输入及平方均有限、正 epsilon 时输出 beta（无 beta 时为零），零 epsilon 可产生 NaN。

此实现不再承诺中心化方差的数值稳定性：大均值、小方差输入可能丢失方差信息，
舍入所得负方差不做截断，可能产生 NaN。与 ONNX 中心化算子链存在浮点数值差异。

#### 示例（example）
```cpp
// channels-last [1,197,768] axis=2：rows = 197，row_pitch = 768*sizeof(T)，chan_stride = sizeof(T)
spekernel_ext::rvv::spe_layernorm_nc<float>(x, 0, 768 * 4, 4, g, 0, b, 0, y, 0, 768 * 4, 4, 197, 768, 1e-6f, nullptr);
// channels-first [1,768,197] axis=1：rows = 197，row_pitch = sizeof(T)，chan_stride = 197*sizeof(T)
spekernel_ext::rvv::spe_layernorm_nc<float>(x, 0, 4, 197 * 4, g, 0, b, 0, y, 0, 4, 197 * 4, 197, 768, 1e-6f, nullptr);
```

#### 性能说明（Performance notes）
- 每行读取两遍（moment 归约、归一化写回），写一遍，不分配 scratch；连续通道使用 `vle/vse`，跨步通道使用 `vlse/vsse`。两行并行隐藏归约依赖并复用仿射参数。

#### 已知陷阱（Known pitfalls）
- `E[x^2] - mean^2` 的消减误差是上游算法的数值限制；不能用中心化平方和参考要求大均值输入逐位一致。
- gamma / beta 必须是稠密的 `c` 元素缓冲，带步长的每通道参数不被支持。
- `in` 与 `out` 不得部分重叠（写回会覆盖尚未读到的行数据）。

#### 证据
- 声明（`inc/spe_kernel_ext.h`）、实现（scalar / rvv）、注册（`spe_kernel_artifacts.cc`）三者已交叉核对。

## spe_conv2d_direct_pack

**Scope** `spekernel_ext`, **status** `stable`. Selection requires the target
capability and vector register width shown for each specialized instance.

| Element type | MB × KB | Available implementations |
| --- | --- | --- |
| INT8 | 8 × 8 | scalar, RVV VLENB32 |
| INT8 | 16 × 16 | scalar, RVV VLENB32, IME2 VLENB128 |
| FP16 | 16 × 8 | scalar, IME2 VLENB128 |

```cpp
template <typename T, size_t mb, size_t kb>
void spe_conv2d_direct_pack(void *data_im, void *data_col,
                            std::array<int64_t, 2> i_size, std::array<int64_t, 2> i_stride,
                            std::array<int64_t, 2> o_start, std::array<int64_t, 3> o_size,
                            int64_t pad_t, int64_t pad_l, int64_t input_channels, void *pad);
```

`data_im` addresses one NHWC plane with `i_size = {ih, iw}`, contiguous
channels and H/W pitches in elements. `data_col` owns a disjoint, contiguous
`[kh, mc, kc, mb, kb]` buffer with `o_size = {kh, mc, kc}`. The packed element
`[y, m, k, i, j]` reads image coordinates
`(o_start[0] - pad_t + y, o_start[1] - pad_l + m*mb + i, k*kb + j)`.
Coordinates outside the input use the single `T` at `pad`, or zero when it
is null. This includes every lane of extra physical blocks. An empty output
accesses neither buffer. A window with no readable input only fills its output.

The wrapper passes byte pitches and the two physical block counts to its
architecture's typed `spe_pack_v2` or `spe_pack_slide_v2`. A whole left-padding
block is filled directly, so the slide covers only the remaining partial
block. Each instance consumes a scalar padding value without allocating scratch.

### QDQ extension kernels

- Status: `stable` for the explicit scalar combinations below. Their declarations,
  implementations and artifact selectors agree; host contract tests cover the
  arithmetic and memory layouts. No RVV performance claim is implied.
- Scope: `spekernel_ext`; namespace `mlir::speir::spekernel_ext::scalar`.
- Semantics: signed i8 activations and weights, f32 scales, explicit zero points.
  Quantization rounds the normalized real value to nearest even **before** adding
  the output zero point, then saturates to i8. An odd zero point therefore must
  not be folded inside the rounding expression. The caller uses the default
  round-to-nearest floating-point environment.

#### spe_col_scale

- Status: `stable`; Scope: `spekernel_ext`; Arch: `scalar`, `rvv`.
- Template: `<typename in_type, typename out_type>`; the registered pair is
  `<float,float>`, matching the compiler's f32 scale contract. Other dtype
  selections fail explicitly.

```cpp
template <typename in_type, typename out_type>
void spe_col_scale(void *in_scale, void *weight_scale, void *out_scale,
                   void *col_scale, int64_t channels, int64_t weight_scale_count);
```

The encoding scale pointers each contain one element. `weight_scale_count` is
one or `channels`; the latter is a contiguous logical output-channel vector.
`col_scale` owns `channels` contiguous output elements. Counts are elements;
there are no implicit offsets, strides or padding. Pointers are already
positioned and aligned to their dtype; output must not overlap any input.
Input/output encoding scales must be positive and finite. The middle operand
may instead be signed or zero f32 bias: `spe_col_scale(1, bias, out_scale, ...)`
computes bias normalization with the same arithmetic and storage contract.
The kernel does not apply positivity checks to that middle operand.
No scratch, epilogue or config is needed.

```text
product = f32(in_scale[0] * weight_scale[weight_scale_count == 1 ? 0 : c])
col_scale[c] = f32(product / out_scale[0])
```

For example, `<float,float>` with `channels=64, weight_scale_count=1` replicates
the combined scalar scale across 64 channels. The three tensor dependencies
remain explicit in PIR. Constant-fed calls execute in module_init; nonconstant
calls execute once per forward invocation. Default can call the RVV entry
point directly for both scale modes. The per-channel path multiplies and divides
in f32, and the broadcast path computes one f32 result and copies it with
vector stores. EmitC continues to select the scalar entry point through
`SelectSpeColScaleNs`.

#### spe_colsum_colscale_hp

- Status: `stable` declaration, explicit instance and selector; execution
  validation is separate. Scope: `spekernel_ext`. Semantic class: utility.
- Arch: `scalar`, `rvv` under `mlir::speir::spekernel_ext`. Default may call the
  RVV entry point on supported CPUs. EmitC selects scalar through
  `SelectSpeColsumColscaleHpNs(arch, in_dtype, out_dtype)`.
- Template: `<typename T, typename C>`; the registered pair is
  `<int8_t,_spe_fp16_>`. The caller may prepare constants once or invoke it
  for dynamic bias/scale parameters when their values change.

```cpp
template <typename T, typename C>
void spe_colsum_colscale_hp(
    void *weight, void *bias, void *in_scale, void *weight_scale,
    void *out_scale, void *hp_bias, void *hp_scale,
    std::array<int64_t,5> shape, int64_t in_nc_stride,
    int64_t groups, int64_t channels_per_group, int64_t weight_scale_count,
    T in_zp, T out_zp);
```

**Layout and ownership.** `shape` is
`[groups*ceil(channels_per_group/NB), K0, K1, NB, K2]` with positive extents.
Each NC block is contiguous; `in_nc_stride` is in input elements and must be
at least `K0*K1*NB*K2`. Groups own consecutive NC blocks. This is a restricted
strided layout, not an arbitrary-stride view. Base pointers already contain
any offset and must have their dtype alignment. All packed K-padding must be
zero; N-padding inside each group's last block is ignored. Input buffers must
cover the described blocks; integer extent/offset overflow is rejected.

`bias` is nullable F32 `[groups*channels_per_group]` in logical channel order;
null denotes zero. `in_scale` and `out_scale` point to positive finite F32
scalars. `weight_scale` contains either one positive finite F32 value or a
logical F32 vector of `groups*channels_per_group` elements; select this with
`weight_scale_count`. Positivity/finiteness is the caller's obligation.
`hp_bias` and `hp_scale` each own exactly `groups*channels_per_group` contiguous
FP16 elements, with **no per-group NB padding**. Outputs must not overlap any
input or each other. The caller provides no scratch, epilogue or config buffer.
If the kernel throws while processing a later channel, earlier outputs may be
written.

**Reference semantics.** For each logical channel `c`, sum packed weights only
along the K axes of its group's block/lane:

```text
sumW = i64(sum(weight[c, all packed K]))
correction = -i64(in_zp) * sumW            # must fit i32, otherwise fail
product = f32(in_scale[0] * weight_scale[broadcast ? 0 : c])
scale = f32(product / out_scale[0])
scaled_correction = f32(f32(correction) * scale)
normalized_bias = bias ? f32(bias[c] / out_scale[0]) : 0
corrected_bias = f32(scaled_correction + normalized_bias)
hp_bias[c] = fp16(f32(corrected_bias + f32(out_zp)))
hp_scale[c] = fp16(scale)
```

The correction product is rounded to F32 before addition; it must not contract
into a fused multiply-add. Bias uses the F32 scale, not the already narrowed
`hp_scale`. Both zero points are folded for HP_REQUANT, whose compute kernel
does not consume the ordinary correction/output-zero-point fields.

**Example.** Two groups, five logical channels per group, NB=4, and a contiguous
packed reduction `[2,2,3]` use `shape={4,2,2,4,3}`, `in_nc_stride=48`,
`groups=2`, `channels_per_group=5`, and `weight_scale_count=10`; allocate ten
FP16 values for each output, rather than sixteen padded values. Pass the chosen
input/output signed zero points directly to
`scalar::spe_colsum_colscale_hp<int8_t,_spe_fp16_>(...)`.

**Performance and pitfalls.** RVV reuses the packed column reduction in bounded
channel slices, applies separate F32 arithmetic instructions, and narrows both
outputs to FP16. It skips reading the weights when the input zero point is zero.
If the conservative correction bound exceeds i32, the scalar implementation
checks the actual values and preserves the channel write order on overflow.
Callers pad compute epilogue buffers after logical preparation, separately for
each group. Tests cover group and channel tails, K padding, NC stride gaps,
broadcast scale, missing bias, F32 rounding, and correction overflow.

#### Quantized average pooling and reduction

```cpp
// Same geometry template parameters and row-table contract as avg_nc.
spe_pool2d_avg_quantize_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPI>(
    rows, out, row_count, valid_w_begin, valid_w_end, iw_stride,
    channels, oh, ow, oh_stride, ow_stride, count_include_pad,
    input_scale, input_zero_point, output_scale, output_zero_point);

// Offsets and strides are bytes. n is window elements; c is channels.
spe_reduce_avg_quantize_nc<int8_t, OutputType, EPI>(
    in, in_offset, in_stride, out, out_offset, out_stride,
    n, c, c_start, input_scale, input_zero_point, output_scale, output_zero_point, epilogue);
```

- Reduction exports only i8->i8 `EPILOGUE_TYPE_MINMAXCLIP_REQUANT` and
  i8->fp16/fp32 `EPILOGUE_TYPE_MINMAXCLIP_DEQUANT`. The selector rejects other
  input/output/epilogue combinations. Floating output ignores output scale/zp.
  Optional `spe_epilogue_params_t<float>*` clips in real units before output
  conversion; null means no additional clip. Its MinMaxClip fields supply
  bounds; quantization parameters remain explicit scalar arguments.
- Both scalar and RVV export every average-pool/reduction combination listed
  below. RVV uses contiguous channel vectors, signed widening to i32, and one
  prepared scale multiplication after accumulation. Reduction keeps scalar
  fallback for noncontiguous channels/output and windows exceeding
  `INT32_MAX / 255`, so the existing strided ABI and int64 range remain valid.
- Preparation computes `scale=(input_scale/divisor)/output_scale` and
  `colsum=valid_count*input_zero_point`. Floating reduction outputs omit the
  output-scale division. The inner loop sums raw codes; the epilogue applies
  `(sum-colsum)*scale`, rounds to nearest even, adds output zp, then saturates.
  This combined-scale evaluation is shared by scalar and RVV; floating-point
  reassociation can differ from successive per-channel divisions at rounding
  boundaries. Output zp is never included inside rounding.
- Window pooling accumulates raw codes in i16 (the largest exported window
  has 49 taps), then widens to i32 before compensation. A compile-time bound
  prevents overflowing that raw sum when adding geometry exports.
- Window pooling prepares parameters for each possible valid-tap count once
  per call, and builds valid tap pointers once per output pixel, outside the
  channel loop. Include-pad uses the full kernel area as divisor but still
  uses only valid taps for colsum. No caller-provided scratch is required.
- Pool geometry strides are elements, and row pointers already include their
  channel-block offsets. Missing rows/columns never read memory. Invalid taps
  contribute real zero; they enter the average divisor only with include-pad.
  Accumulation widens before subtracting the input zero point. An entirely empty
  window yields encoded real zero.
- Pool `NB` is 32 or 128; supported `(KH,KW,SH,SW,DH,DW)` tuples are
  `(2,2,2,2,1,1)`, `(3,3,1,1,1,1)`, `(3,3,2,2,1,1)`,
  `(5,5,1,1,1,1)`, `(5,5,2,2,1,1)`, `(7,7,2,2,1,1)`,
  `(3,3,1,1,2,2)`. `EPI` is NONE or MINMAXCLIP; MINMAXCLIP denotes a real-domain
  zero lower bound, matching the existing pool ABI.
- Reduction `OutputType` is `int8_t`, `float` or `_spe_fp16_`. Floating outputs
  return the real-domain average and ignore output scale/zero point. Input is
  logically `[n,c]`: `n` is the reduction-window element count and `c` is
  the channel count. Output channel `i` is stored at
  `out + out_offset + i*out_stride[0]`; `c_start` does not further offset an
  already positioned tile. A positive reduction count is required.
- MaxPool reuses `spe_pool2d_max_nc<int8_t,NB,...,NONE>` with the same listed
  geometries and NB choices. It preserves integer encoding, skips padding and
  emits -128 for an all-padding window. Any encoding change is a separate
  compiler operation; there is no separate MaxPool quantization ABI.
  The scalar and RVV exports both cover NB32/NB128 with 2x2/s2, 3x3/s1,
  3x3/s2, 5x5/s1, 5x5/s2, 7x7/s2 (dilation1), and 3x3/s1/dilation2.
  `SelectSpePool2dMaxNcV2Ns` selects only those fourteen RVV tuples when RVV
  is available; other requests retain scalar extension fallback. The RVV path
  reuses the interior/edge loops with signed i8 M1 comparisons and runtime
  channel VL. Strides remain elements, and only the active channels are
  written. No float conversion or scale/zero-point arithmetic is performed.
- Selectors: `SelectSpePool2dAvgQuantizeNcV2Ns` and
  `SelectSpeReduceAvgQuantizeNcNs` select scalar extension implementations.

#### Packed weight column correction

```cpp
template <typename InputType, typename ColsumType = int32_t>
void spe_colsum(void *in, void *out, std::array<int64_t,5> in_shape,
                int64_t in_nc_stride, int64_t out_nc_stride,
                int64_t nb, InputType zero_point);
```

- Registered combination: `<int8_t,int32_t>` in `scalar` and `rvv`.
  Default can use RVV directly. `SelectSpeColsumNs` selects scalar for EmitC.
- Layout: `[NC,K0,K1,NB,K2]`, contiguous inside each NC block. The three K axes
  are reduced, and output is `[NC,NB]` containing `-zero_point * sum(weight)`.
  Both base pointers already include offsets. NC strides count elements of the
  corresponding input/output dtype, so an output stride of NB means NB i32
  elements. `nb` cannot exceed `in_shape[3]`.
- Normalized views are zero-copy: MMT4D `[NC,KC,1,NB,KB]`, direct
  `[NC,KC,KH*KW,NB,KB]`, depthwise `[NC,1,KH*KW,NB,1]`, and ConvTranspose
  `[G*T*NC,KC,1,NB,KB]` from contiguous `[G,T,NC,KC,NB,KB]`. The latter
  preserves independent per-group/per-tap correction. Padded channels remain
  zero because weight packing writes zeros there. Only the first `nb` columns
  of each block are written. The scalar path uses i64 and rejects corrections
  outside i32. RVV widens partial sums and uses the scalar path if the geometry
  and zero point cannot bound all corrections to i32. A zero point of zero
  produces zero corrections without traversing the weights.

#### Exact signed INT8 matrix accumulation for ConvTranspose

Public `spe_mmt4d_quantize<int8_t,int8_t,int32_t,spe_kernel_block_m16n32k16,
false,EPILOGUE_TYPE_NONE>` is retained and selectable for scalar/IME2. It keeps
the full dot and `MMT4D.cols_sum` correction in I32 without bias, scaling or
output clipping. `cols_sum_stride_0` and all public matrix memref pitches are
bytes. The extension pipeline scatters these per-tap I32 columns, then performs
one output quantization. See the [ConvTranspose contract](convtranspose.md).
No other integer-output block or epilogue is admitted by this selector.

#### IME1 INT8 matrix with FP16 output

- **Scope / status:** public `spekernel`, scalar reference and IME1 specialization.
- **Tuple:** `spe_mmt4d_quantize<int8_t,int8_t,_spe_fp16_,spe_kernel_block_m8n16k8,false,EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>`.
- **Target:** IME1 with VLEN256. `SelectSpeMmt4dQuantizeNs` selects this exact
  tuple, retaining the narrow packing; builds without IME1 use its scalar reference.
- **Layout:** packed A `[MC,KC,8,8]`, B `[NC,KC,16,8]`; K panels are internally
  contiguous. Packed A/B effective addresses and outer tile pitches must be
  four-byte aligned for the existing `vle32.v` loads; FP32/INT32 epilogue arrays
  are four-byte aligned and FP16 output addresses/pitches are two-byte aligned.
  All public offsets, outer tile strides and output row strides are bytes.
  Output N is contiguous FP16. `out_stride[0]` advances eight-row blocks
  and `out_stride[1]` advances rows inside a block.
- **Epilogue:** `spe_epilogue_params_t<float>` owns FP32 scale and optional FP32
  bias pointers, INT32 column corrections and optional INT32 row corrections.
  Apply integer dot/corrections, FP32 multiply, bias and floating clipping, then
  one FP16 conversion. DEQUANT ignores output zero point; this is not an HP epilogue.
- **Tails / memory:** packed K rounds up to 8; A/B and provided corrections cover
  complete 8-row/16-column panels. Only valid M/N outputs are written, preserving
  output pitch gaps. No output padding or intermediate FP32 output is required.
  Operands/output must be disjoint. Optional null bias/row correction stay null
  across tiles, even when their unused stride fields are nonzero.
- **Subranges:** block-aligned `m_start`/`n_start` select epilogue panels;
  callers independently position packed tensor bases/offsets. No extra scratch
  is required. F32/unsigned F32 siblings retain their original instructions.

#### Dense, depthwise and matrix-vector requantization

Default inplace ConvAdd uses these signed-I8 matrix artifacts:
VLEN256/IME1 `m8n16k8` ordinary396 and HP480, VLEN1024/IME2 `m16n32k16` ordinary396 and
`m32n32k16` HP480, with scalar fallbacks for the same exact tuples. They read
the residual from the output address, so caller alias planning must establish
that address before execution. Bias and column scale are in real units; ordinary
bias/scale are F32 with separate I32 correction, HP payloads are F16 with
correction folded into bias. `InplaceAddOrMul` supplies residual scale/zero point,
reciprocal final output scale and final zero point. Pre-Add clipping reads
`MinMaxClip.f_min_value/f_max_value`, including the IME2 HP480 wrapper. Ordinary
HP224 retains encoded integer clip fields. HP480 applies fixed `[-128,127]`
saturation after final quantization, independently of its real pre-Add clip.
For ordinary396, IME1 and IME2 combine the residual scale and reciprocal output
scale into one FP32 multiplier and fold both zero points into one offset. They
apply two FP32 fused multiply-adds to the clipped Conv value and the original
residual code before rounding once and saturating to INT8. The scalar reference
adds the decoded residual in real units before applying the final scale, which
can round differently near a half-integer.
The ordinary IME1 epilogue reads only the logical residual rows and columns,
including partial `m8n16` tiles and outputs with a padded row pitch.
IME2 full-column HP tiles bound both sixteen-row residual loads by logical M.
For partial N, strided byte vector loads read only valid columns and rows, then
zero-extension/shift/OR reconstructs the same eight-byte-per-row register segments.
Matrix computation and the epilogue stay on IME2, without scalar tail fallback
or output padding requirements. Ordinary IME2 residual row loading uses the remaining M count independently
of N/VL, including the single ninth row. No residual staging buffer is introduced.
The preparation and native eligibility
contract is [Default inplace ConvAdd](../../tile_compiler/qdq_representation.md#default-inplace-convadd).

- Public `spekernel::{scalar,ime2}` provides
  `spe_mmt4d_quantize<int8_t,int8_t,int8_t,spe_kernel_block_m16n32k16,false,
  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>` and
  `spe_direct_conv2d_quantize_channel` with the same dtype/block, slide_h=1,
  3x3/s1 or 3x3/s2, dilation 1. The corresponding quantized selectors select
  public IME2 only when the build and target support it, otherwise public scalar.
  The i8 K block is 16; the f16 direct K block remains 8.
- The same selector admits the existing `m16n32k16` signed INT8-input,
  FP16/FP32-output `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` (138) instances.
  Bias and scale payloads are FP32 even for FP16 output; the computation is
  `(accumulator + column_correction) * scale + real_bias`, then floating clip
  and output conversion. TileCompiler retains/selects the actual output dtype,
  with no output zero point. FP32 DEQUANT now preserves null bias across N
  blocks and null row-sum across M blocks, matching the existing FP16 guards.
  This path is build/EPC checked only; numerical and K3 performance validation
  was not performed.
- The quantized MMT4D artifact selector also admits the existing INT8 HP
  instance `m32n32k16` with `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`
  (`HP_REQUANT | HP_ADD_BIAS | MinMaxClip`, 224). Blocking and epilogue are
  matched together: INT8 output uses m16/140 or m32/224, with N32/K16. IME2 retains both
  symbols; its existing 32x16 byte A-pack is already available. Expanded Conv
  fused packs retain and select both m16 and m32, k16, for 3x4/6x8/7x8,
  stride2/dilation1, using the existing four-channel expansion contract.
  Default and TileCompiler share the internal INT8 HP scale policy: all F32
  `Ws*Is/Os` values must be in `[2^-8, max_binary16/(127*127*K)]`, inclusive,
  with original per-group logical K before physical expansion. This is a
  numerical eligibility check before selecting the matched block/epilogue,
  not a kernel ABI change. Missing compile-time scale proof declines Tile HP;
  its existing constant-parameter validation still rejects runtime encodings.
  HP INT8 uses a `spe_epilogue_params_t<float>` container but reads FP16 bias
  and scale payloads. Correction and output zero point must be folded into
  the FP16 bias. TileCompiler calls `spe_colsum_colscale_hp` to prepare
  `(correction*scale_f32 + bias/output_scale) + output_zp` in F32 before
  the final half cast, and to produce the half scale in the same call.
  It omits separate correction/zp inputs for HP. FP16 HP uses half bias and a
  half parameter container. Both use two-byte parameter strides and per-group
  tail padding. HP arithmetic follows the existing half kernel contract and
  need not match ordinary F32 REQUANT bitwise. Scalar HP bias selection uses
  a typed half zero for absent bias; an integer zero would promote the host's
  half wrapper to integer and discard fractional bias in both ordinary and
  in-place-add HP epilogues. The host scalar path multiplies and adds the half
  parameters in F32; native RISC-V half scalar and IME2 round the scaled
  accumulator and bias addition to half before integer conversion.
- Extension scalar and RVV depthwise provide i8 REQUANT for NB16/32/64/128, 3x3/s1,s2,
  5x5/s1,s2, 7x7/s1 and 3x3/s1/d2. Its packed weight is `[KH,KW,NB]` for one channel
  block; `0 < cin <= NB`. Invalid image taps use the supplied per-channel i8
  feature-zero-point pad vector; null pad contributes literal integer zero.
  RVV loads channel scale, colsum and f32 bias once per channel chunk, then
  reuses them across spatial outputs. Fully valid 3x3/5x5 unit-horizontal-dilation
  interiors share union input columns and packed weights across four adjacent
  outputs. Inputs and weights sign-extend to i16 before widening multiply-add
  into exact i32 accumulators. Checked output pairs and a single odd tail retain
  padding semantics. RVV rejects packed NB above `min(128, 2 * VLEN_bits / 8)`.
  A live block covered by i32m1 uses i8mf4/i16mf2/i32m1; larger live blocks
  use i8mf2/i16m1/i32m2. Four m2 sums use eight vector registers. The channel
  loop keeps the packed NB weight pitch when it splits work across vectors.
  Arbitrary colsum values near the i32 limits use scalar i64 fallback, keeping
  the existing accumulator range. The requantizing epilogue uses f32 FMA as
  in the scalar RISC-V build, nearest-even rounding before output zp, and
  encoded integer clipping. Floating DW continues to use its existing
  interior/hybrid/edge implementation. No caller scratch or ABI change is needed.
- Extension scalar `spe_mv<int8_t,NB,KB,REQUANT,false>` supports `(NB,KB)=(1,1)`,
  `(32,8)`, `(32,16)`. `(1,1)` reads row-major `[M,K]`; packed variants read
  `[ceil(M/NB),ceil(K/KB),NB,KB]`. The vector has only K logical elements;
  padded vector lanes are never read. Only M outputs are stored.
- Ordinary requantizing epilogues use `spe_epilogue_params_t<float>`:
  `MMT4D.cols_sum` is i32 correction, `ReQuantAndDeQuant.scale` is
  `F_scale*W_scale/Out_scale`, `AddBias.bias` is f32 `Bias_real/Out_scale`,
  and `ReQuantAndDeQuant.zero_point` is separate output zp. The formula is
  `round_even((dot+correction)*scale+bias)+out_zp`. `MinMaxClip.min_value`
  and `max_value` are integer encoded-domain bounds. Public dense parameter
  strides are bytes between channel blocks; DW/MV pointers already address
  this call's first channel and their lane arrays are contiguous. MV's separate
  non-null bias argument overrides `AddBias.bias`, and is f32 for i8 REQUANT;
  the existing floating MV bias remains the floating data dtype.
- Scalar i8 movement kernels cover direct feature pack `<int8_t,8,8>` / `<int8_t,16,16>`,
  direct weight pack `<int8_t,16,8>` / `<int8_t,32,16>`, MMT4D weight pack `<int8_t,32,8/16,
  true/false>`, depthwise pack, im2col/common im2col and rank-2 tile copy.
  Their existing element-stride, scalar-pad and packed-layout contracts apply.

## spe_softmax_nc / spe_softmax_cn

The `spekernel_ext::scalar` and `spekernel_ext::rvv` namespaces each provide
both kernels for `float` and `_spe_fp16_`. Default and TileCompiler use
`SelectSpeSoftmaxExtNs(target, dtype)` for both layouts. The selector requires
FP16 or FP32 and selects RVV when both the target and the compiled package
support it.

Both functions use the same signature.

```cpp
template <typename T>
void spe_softmax_nc(void* input, int64_t input_offset, int64_t input_stride,
                    void* output, int64_t output_offset, int64_t output_stride,
                    int64_t n, int64_t c, void* workspace);
```

Offsets and row strides use bytes. NC has `n` independent rows with `c`
contiguous elements per row. CN has `c` reduction rows with `n` independent
contiguous columns. Input and output row pitches are independent. Exact
in-place calls use identical input and output geometry. Other calls require
disjoint input and output storage. A call with a nonpositive extent touches
no buffer.

`SoftmaxWorkspaceElements(nc, n, c)` returns the shared Softmax and
LogSoftmax workspace size in floats. NC reserves `c+8` and CN reserves
`n*(c+1)`. RVV FP16 NC uses the final eight slots for its row-max batch.
Nonempty workspace must be float-aligned and disjoint from the tensors.
Callers check that the element-to-byte conversion fits their allocation
type. The extension RVV entries use scalar for unaligned tensor geometry
or a null workspace. The scalar null-workspace path recomputes shifted
exponentials during the final write.

- The extension kernels subtract the distribution maximum before exponentiation.
  Scalar uses widened arithmetic. RVV keeps the existing vector exponential
  approximation and FP16 NC row batching. The approximation clamps shifted
  values, so nonfinite input behavior can differ between RVV and scalar.
- TileCompiler shares the Softmax/LogSoftmax schedule: when reduction is on
  the last axis, NC batches rows along the preceding axis; otherwise CN
  batches only the final axis into TCM-bounded column blocks. Every other
  independent axis remains an explicit loop with its original byte pitch.
  Blocks and outer iterations reuse workspace, and tail blocks pass their
  actual column count. New TileCompiler regions emit these extended Softmax
  entries. Existing EPC bundles may continue to call the original
  `spekernel` symbols.
- Default partitions the flattened independent `(outer, inner-column)` domain
  across workers. Each CN call owns complete distributions and keeps the full
  physical row pitch. Its column span follows the `(c+1)*sizeof(float)` scratch
  cost and available worker-local shared capacity, rather than one vector
  length. It borrows aligned shared memory when it fits and retains an
  explicitly planned executor workspace fallback, including one column when
  shared memory is absent or too small. NC retains its `c+8` contract.

### spe_conv2d_direct_pack_weight

- Status: explicit scalar instances; target execution verification is separate.
- Scope: `spekernel_ext`; layout transformation, common-core preparation only.
- Arch: scalar for FP16/NB32/KB8 and INT8/NB16/KB8 or NB32/KB16.
  Artifact selection rejects tuples without an explicit instance.
- API:
  ```cpp
  template <typename T, size_t nb, size_t kb>
  void spe_conv2d_direct_pack_weight(void *weight, void *packed,
      int64_t oc, int64_t ic, int64_t kh, int64_t kw, int64_t group,
      int64_t nc_start, int64_t nc_count, void *pad);
  ```
- Input is contiguous OIHW with `ic` per group and full `oc`. Output is
  `[group, ceil((oc/group)/nb), ceil(ic/kb), kh, kw, nb, kb]`.
  Geometry and block indices are in elements; buffers require dtype alignment
  and must not overlap. `nc_start`/`nc_count` are local output-channel blocks
  within each group. Tail channels receive the scalar `pad` value, or zero
  when `pad == nullptr`. No scratch buffer is needed.
- Prerun owns the output. Runtime DirectConv consumes this address directly;
  TCM copies are transient placement, not a second persistent weight tensor.
- Example: `spe_conv2d_direct_pack_weight<int8_t,16,8>(w,p,38,11,3,3,2,0,2,nullptr)`
  preserves separate padded channel tails for both groups.
- Evidence: declaration, scalar instantiation and artifact tuples agree.

### spe_conv2d_mmt4d_pack_weight

- **Scope / Status:** `spekernel_ext`; explicit scalar instances and artifact
  selection agree. New K1 tuples require separate build/execution verification.
- **Arch:** scalar on every target, including common-core preparation. There is
  no RVV/IME preparation specialization for this family.
- **Template tuples `(T, NB, KB, perm_inner)`:** FP32 `(1,1,false)`, `(16,8,true)` and
  `(32,8,true)`; FP16 `(16,8,true)` and `(32,8,false/true)`; INT8 `(16,8,false)`
  and NB32 with KB8/KB16 in either inner order. Artifact selection rejects
  other tuples instead of claiming a scalar symbol exists.

```cpp
template <typename T, size_t nb, size_t kb, bool perm_inner>
void spe_conv2d_mmt4d_pack_weight(void *weight, void *packed,
    int64_t ic, int64_t kh, int64_t kw, int64_t oc, int64_t group,
    int64_t nc_start, int64_t nc_count, void *pad);
```

`weight` is contiguous OIHW. `ic` is the per-group input-channel count; `oc`
is the full output-channel count and must be divisible by positive `group`.
All geometry/count arguments use elements. The reduction order is KH, KW, IC,
matching NHWC im2col. Set `NC=ceil((oc/group)/nb)` and
`KC=ceil((kh*kw*ic)/kb)`. The destination is contiguous
`[group, NC, KC, nb, kb]`, or `[group, NC, KC, kb, nb]` when `perm_inner`
is true. Every group owns a distinct padded N domain.

`nc_start/nc_count` select N blocks within each group; the caller provides the
full destination allocation and a valid subrange. Both N and K tails use the
typed scalar at `pad`, or zero when `pad` is null. Input/output must be
disjoint and naturally aligned for T; no workspace is needed. The caller
validates positive geometry and representable products. For a whole weight,
pass `nc_start=0` and `nc_count=NC`. This pack changes channel/tap order as
well as tiling, so a plain two-dimensional `spe_pack` over OIHW is insufficient.
The FP32 `(1,1,false)` tuple is also the Default single-output pointwise
convolution preparation contract: with group one and unit spatial kernel,
`[1,1,C,1,1]` contains C contiguous immutable weights. Its existence does not
register a public MMT4D matrix kernel with NB1 or enable TileCompiler lowering
of that tuple.

### spe_conv2d_expand_mmt4d_pack_weight
- 状态（Status）：`experimental`
- Scope：`spekernel_ext`
- 语义分类：nn

#### 架构（Arch）
- scalar reference；调用方可在支持的目标架构上复用该 ABI。
- 当前显式实例：`int8_t, nb=16, kb=8, perm_inner=false`（K1）与 `int8_t, nb=32, kb=16, perm_inner=false`（K3）。

#### 接口（API）
```cpp
template <typename T, size_t nb, size_t kb, bool perm_inner>
void spe_conv2d_expand_mmt4d_pack_weight(void *weight, void *packed,
    int64_t ic, int64_t ic_expand, int64_t kh, int64_t kw,
    int64_t kw_expand, int64_t oc, int64_t nc_start, int64_t nc_count,
    void *pad);
```
- `weight` 是连续 OIHW `[oc,ic,kh,kw]`，`packed` 是 `[nc,kc,nb,kb]`（`perm_inner=false`）或内层转置布局。
- reduction 顺序为 `(h, expanded_w, expanded_c)`；新增 channel/width lane 恒填零，只有 K/OC 尾块使用 `pad`（空指针时为零）。
- 几何 stride 以元素计；输入输出均为连续缓冲区，尾部 K/M block 使用 `pad` 填充。

### Native INT8 ConvExpand composition

`SpineConvExpandMmt4dDispatch` consumes prepared C4 NHWC activations and packed
weights. The public `spekernel::spe_im2col_pack_2d` selector precedes quantized
MMT4D. This path passes zero for `pad_left`, `pad_right`, `pad_top`, and
`pad_bottom` because the activation already contains the spatial padding.
The weights require symmetric zero points. Shared prerun weight preparation
uses `spe_conv2d_expand_mmt4d_pack_weight` on the common core, with K1 NB16/KB8
or K3 NB32/KB16. The width alignment is KB/4: narrow 3x4, 6x6 and 7x8 fused
packs exist in scalar. The 3x4 and 6x6 RVV versions use the runtime
vector length, and the 7x8 RVV instance uses VLEN256. Wide 3x4, 6x8 and 7x8 have
IME2 instances. A K1 INT8 matrix keeps m8n16k8 and never substitutes m16n32k16
to obtain a scalar fallback. Its ordinary DEQUANT supports FP16/FP32 output;
ConvExpand still admits integer-output artifacts only.

IME2 fused-pack fast paths consume complete output rows. The intrinsic tail
also reads a full M block even when fewer logical outputs remain. A caller
may read an externally prepared C4 input directly when the call's logical M
is divisible by MB, W pitch equals logical C bytes, and the complete access
window lies within that image. The fused pack encodes its logical channel count
in that pitch, so a wider physical W pitch requires bounded window staging too.
Otherwise it must allocate and initialize staging for
`ceil(ceil(logical_m / mb) * mb / output_width)` output rows, converted to input
window height by stride/kernel geometry. Fill extra rows with the input zero
point, while passing only the logical output count to the pack and MMT4D calls.
The scalar implementation's tail checks do not prove IME2 memory safety.
Native scheduling prices M in output pixels, including the actual epilogue
reservation, then rounds execution to complete output rows and rechecks the
physical A footprint against TCM. Scoring rows as pixels underestimates A by
the output width and is not a valid capacity model.

### Public narrow fused im2col-pack

`spekernel::rvv::spe_im2col_pack_2d<1,1,8,8,KH,KW,2,2,1,1>` implements the
same public signature and `[MC,KC,8,8]` layout as its scalar reference for
`KH, KW = (3,4)` or `(6,6)`. The public getter and `SelectSpeIm2colPack2dNs`
select both instances for RVV independently of vector length. The outer
C++ wrappers handle geometry and boundaries. An inline
assembly inner kernel in `asm/spe_im2col_pack_inner_kernel.h` strip-mines its
byte spans using the actual VL. For an already padded NHWC activation, commonly
C4, pass zero for all four spatial padding arguments. The public ABI places
`pad_left`, `pad_right`, `pad_top`, and `pad_bottom` after `output_shape` and
before `output_start`. Offsets and strides are bytes:
input strides give physical row and pixel pitches; `out_stride[0]` gives the
MC pitch. The shared scalar/RVV layout packs the whole window in K order
(kernel row, kernel column, channel), then pads K to a multiple of 8. Use
compact 64-byte KC panels (`out_stride[1]=64`) with the 3x4 C4 RVV fast path.
The 6x6 C4 RVV path honors both the MC pitch and the KC pitch.

Arbitrary valid output starts/counts can cross image rows. Complete C4/s2 MB8
panels within one output row use RVV assembly. Each kernel row contributes two
64-byte KC panels for 3x4 or three for 6x6. The 6x6 path uses the scalar
reference for explicit spatial padding. Other pixel pitches, row-crossing
blocks and partial MBs also use the scalar reference, including K-tail
padding. Unused final MB lanes use the supplied
signed-byte pad without reading extra input windows. Byte loads/stores impose
no alignment requirement. This narrow implementation does not relax the
separate IME2 complete-window staging contract above. Input/output must be
disjoint, geometry and allocation arithmetic valid, and every logical source
window reachable in the supplied padded input.

## spe_log_softmax_nc / spe_log_softmax_cn

- Status: `stable` for the explicit FP32 and FP16 scalar/RVV instance sets;
  the workspace changes have only been statically reviewed, without build,
  unit-test or hardware execution in this change.
- Scope: `spekernel_ext`; semantic family: normalization.
- Arch: `mlir::speir::spekernel_ext::scalar` and `...::rvv`. The selectors
  `SelectSpeLogSoftmaxNcNs` and `SelectSpeLogSoftmaxCnNs` accept only `float`
  and `_spe_fp16_`, selecting RVV when both the build and requested target
  enable RVV, otherwise scalar.
- Template: `T` is both input and output storage, with explicit instances for
  `float` and `_spe_fp16_`.

Default also selects scalar/RVV NC/CN instances through `SpineSoftmaxDispatch`
for LogSoftmax. Its existing worker partitioning supplies independent complete
distributions and the shared FP32 workspace. It preserves explicit Cast/QDQ
boundaries and does not fuse quantized LogSoftmax. Default and TileCompiler use the architecture selectors described above.
The operator applies legacy ONNX flatten-from-axis semantics before opset 13,
and single-axis semantics from opset 13 onward.

```cpp
template <typename T>
void spe_log_softmax_nc(void* input, int64_t input_offset, int64_t input_stride,
                       void* output, int64_t output_offset, int64_t output_stride,
                       int64_t n, int64_t c, void* workspace);
template <typename T>
void spe_log_softmax_cn(void* input, int64_t input_offset, int64_t input_stride,
                       void* output, int64_t output_offset, int64_t output_stride,
                       int64_t n, int64_t c, void* workspace);
```

Offsets and row pitches are bytes. NC represents `n` independent rows, each
with `c` contiguous reduction elements. CN represents `c` reduction rows, each
with `n` contiguous independent columns. Input and output row pitches are
independent. A CN column block shifts both base offsets, passes its actual
column count as `n`, and retains the original full row pitches.

Unaligned bases and row gaps are valid. The scalar implementation uses
byte-addressed loads/stores; RVV checks both effective base addresses and both
row pitches for element alignment and delegates to scalar if any is unaligned.
Independent positive, zero, or negative input row pitches are permitted when
the addressed storage is valid; output row pitches must also satisfy the
disjoint-cell requirement below. All addressed elements and signed address
arithmetic must fit the caller's live storage. Output cells must be disjoint. Exact in-place
execution with identical input/output geometry is supported; shifted or
partially overlapping input/output is unsupported. Nonpositive `n` or `c`
performs no memory access, including workspace. A non-null workspace must be
float-aligned, disjoint from input/output, and contain at least
`SoftmaxWorkspaceElements(nc,n,c)` floats. NC uses the first `c` floats for
centered logits; the final eight slots are reserved and unused by LogSoftmax.
CN reserves the first `n` floats and uses the following `c*n` for centered
logits in `[c,n]` order. These unused slots preserve the shared Softmax
allocation contract. FP16 and FP32 use the same FP32 scratch layout. A null pointer
retains the original streaming path for existing EPC callers. No internal
dynamic allocation, pad, config or epilogue is required; the function ABI
and runtime compatibility version are unchanged.

For each independent distribution, the scalar reference computes:

```text
m = max(double(X))
s = sum(exp(double(X) - m))
Y = T(double(X) - m - log(s))
```

The scalar null-workspace reference uses double intermediates and one final
conversion to T. With workspace, it retains double maximum, exponential sum
and logarithm calculations but rounds the centered logits to FP32 for the
output pass; this may differ from the streaming path in final rounding.
RVV widens FP16 to FP32 before arithmetic and narrows only the final result.
NC vectorizes the contiguous reduction axis: FP32 maximum and per-vector
exponential sums feed a double scalar sum and logarithm. CN vectorizes the
independent contiguous columns and traverses the reduction rows with FP32
compensated summation. Its logarithm decomposes the FP32 sum into exponent and
mantissa, then uses the odd atanh series through degree eleven.

Both RVV layouts use FP32 range reduction and a degree-seven exponential
polynomial. Exponential contributions whose shifted logits are below -87 are
omitted from the denominator (each is below approximately 1.65e-38, while the
denominator contains an exact 1). The original logits and final outputs are
not clamped. Both layouts evaluate the stable log-softmax expression directly;
neither takes the logarithm of rounded FP16 Softmax probabilities. Thus large
FP16 gaps retain finite log probabilities when those results are representable.

RVV does not promise bitwise equality with the double scalar reference or a
universal output ULP bound. FP32 intermediate rounding and vector reduction
order can change the final result; near-zero FP16 subnormal outputs require
an absolute-error comparison rather than only relative error. Numerical tests
must cover finite gaps, reduction tails and both layouts against a widened
reference without relaxing the model-level acceptance tolerance.

All implementations preserve the following nonfinite classifications: a NaN
or positive infinity in a distribution propagates NaNs; an all-negative-infinity
distribution also yields NaNs. A negative-infinity element among otherwise
finite values yields negative infinity at that element. RVV explicitly restores
NaNs after math operations that would otherwise discard them. This does not
add a nonfinite-input guarantee to the compiler's existing normalization contract.

Example: allocate `SoftmaxWorkspaceElements(true,3,5)` floats (13), then
`spe_log_softmax_nc<float>(x, 0, 5*sizeof(float), y, 0,
5*sizeof(float), 3, 5, workspace)` computes three independent five-element
log-softmax distributions. Passing `nullptr` remains supported. CN with the same logical matrix instead passes
`n=5, c=3` and reduces each of its five columns.

The workspace path reads input for maximum and exponential sum, staging
centered FP32 logits during the latter. The output pass reads scratch rather
than input and avoids recomputing the subtraction of the maximum. The null
path makes three input traversals: maximum, exponential sum, and output.
RVV uses runtime vector lengths and handles tails without padding; no
throughput or speedup is claimed without a benchmark. The direct
`spacemit_spekernel_ext_log_softmax_unit_test` covers the memory and numerical
contracts, exact workspace capacity with canaries, null compatibility and
artifact selection. These cases have not been executed for this change.
TileCompiler normalization E2E coverage
includes orthogonal axes and large finite FP16 gaps.

### `spe_layernorm_quantize_nc`

- Status: registered scalar/RVV INT8 instances; execution and performance unverified.
- Scope: `spekernel_ext`; category: normalization; no IME specialization.
- Template: `in_type=int8_t` for both input and output. Gamma and optional beta
  are dense FP32 C-element vectors shared by all rows.

```cpp
template <typename in_type>
void spe_layernorm_quantize_nc(
    void *in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void *gamma, int64_t gamma_offset, void *beta, int64_t beta_offset,
    void *out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon,
    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point,
    void *workspace);
```

All offsets and strides are bytes; channel strides are positive and row views
must not overlap. Both encodings are per-tensor, with finite positive FP32 scales
and signed INT8 zero points. Epsilon is nonnegative. Empty n/c touches no buffer.
Workspace contains `LayernormQuantizeWorkspaceElements(c)` half-aligned FP16
elements (3*C elements / 6*C bytes, with checked overflow), laid out as
`data[C], gamma[C], beta[C]`. It is disjoint from all operands,
and is private to each concurrent caller. Exact input/output alias with identical
views is supported; partial overlap and output/affine alias are unsupported.

Convert external FP32 gamma/beta to their FP16 segments once per call (skip a
null beta). Each row follows S8 -> FP16 DQ -> FP32 statistics/affine -> FP16
LN result -> S8 Q. Scalar calls `spe_layernorm_nc<_spe_fp16_>` in place.
RVV fuses this into two channel passes:

1. DQ, narrow to FP16 and store `data[C]`, then widen the rounded FP16 values
   in registers to accumulate FP32 sum and square-sum.
2. Read `data[C]`, apply FP32 normalization/affine, narrow the result to FP16
   and widen in registers for Q, writing S8 directly without storing the LN
   result back into workspace.

RVV retains the standalone half kernel's VLMAX e32m4 lane accumulation and
ordered reduction, including tail-undisturbed accumulators. For C > 1, moment
variance subtraction, epsilon, sqrt and reciprocal use double; C = 1 retains
FP32 statistics, with no variance clamp. Both FP16 rounding boundaries and the
floating kernel's moment variance and reduction-order limitations apply.
Q uses reciprocal output-scale multiplication, nearest-even rounding, output
zero-point addition and saturation to [-128,127]. NaN maps to the output zero
point. Scalar requires the default RNE floating-point environment; RVV
explicitly requests RNE conversion, including C = 1.

Both implementations reuse one C-half data row across all N rows, without
hidden heap allocations or full-tile intermediate tensors. RVV specializes
unit input/output channel strides independently and retains general positive
byte-stride paths. Its two passes reduce data-row workspace traffic from 10*C
to 4*C bytes, excluding affine and external S8 accesses, and remove the per-row
standalone LN call. This is a static traffic count, not a measured speedup.
The precision path includes half rounding for data and affine; it is not
numerically equivalent to the former FP32 internal path. Execution and K3
performance of the fused implementation have not been validated.

```cpp
std::vector<_spe_fp16_> workspace(spekernel_ext::LayernormQuantizeWorkspaceElements(c));
spekernel_ext::rvv::spe_layernorm_quantize_nc<int8_t>(
    x, 0, c, 1, gamma, 0, beta, 0, y, 0, c, 1, n, c, 1e-6f,
    input_scale, input_zp, output_scale, output_zp, workspace.data());
```

### Quantized MMT4D optional bias across column blocks

The IME2 signed INT8 `m16n32k16`, `ADD_BIAS_MINMAXCLIP_REQUANT` kernel accepts
`AddBias.bias == nullptr`. An absent bias remains null for every N block,
including the K32 fast path; `bias_stride_0` applies only to a present bias.
This preserves the existing optional-bias ABI for multi-block QKV projections
and other bias-free quantized matrix multiplies. A nonzero bias stride must not
turn the null sentinel into a low address that the inner kernel dereferences.

### Direct convolution physical tail and existing K1 packing

Scalar and RVV VLENB32 `spe_conv2d_direct_pack<int8_t,8,8>` provide the K1
feature layout. Its signature and element-unit geometric strides match the
16x16 INT8 and 16x8 FP16 instances. Unregistered dtype/block tuples are rejected.
Quantized Direct2D artifact selection checks input/output dtype, MB/NB/KB,
KH/KW, SH/SW and epilogue together. K1 m8n16k8 supports ordinary REQUANT INT8
and DEQUANT FP32; K3 m16n32k16 supports ordinary REQUANT. The 5x5 K3 artifact
has no scalar fallback. Its IC1 implementation requires complete M16 tiles
and an output channel pitch equal to the call's N; callers that cannot prove
these conditions must choose another algorithm before freezing dispatch.

The default physical-panel contract is as follows. For
Direct2D D1, let MR=MB/SW and MC_window=ceil((MR*SW+KW-1)/MB). Every packed
input row needs `ceil(W/MR)-1+MC_window` panels, filled through the complete
capacity. K1 1xKW consumes `ceil(W/8)+ceil((KW-1)/8)` panels. K3 Direct1D
KW3/7/11 consumes `ceil(W/16)+1` panels for each nonempty dilation residue.
An MC panel occupies `KC*MB*KB*sizeof(input)` bytes. Workspace, TCM budgeting,
residue/row pitches and pack output sizes must use the same physical extent.
Fill extra panels with the input zero point, without reading beyond the real
activation. A fixed trailing guard does not replace per-row physical panels.

The existing IME1 INT8 3x3 stride-two kernel (m8n16k8, VLEN256,
`new_version=0`, MR=4) also admits compact logical rows:
`logical_MC=ceil(((W-1)*2+3)/8)`, while its full-lane reach is
`physical_MC=ceil(W/4)+1`. Each KC reads 32 bytes from the current panel,
another 32 bytes at +32, and 32 bytes from the next panel, advancing by
64 bytes; the terminal KC does not preload another activation block. Reads
past a compact logical row only contribute to output lanes omitted by the
real M store bound. Intermediate rows may therefore share that readable span
with the following row. The final row must have a readable guard of at least
`(physical_MC-logical_MC)*KC*8*8` bytes. The native dispatch retains Default's
4 KiB guard floor and grows it with KC, including it in scoring, TCM placement
and DDR allocation. This exception applies only to the proven IME1 k3s2 ABI;
it does not change the physical-panel requirements of unproven Direct tuples.

IME2/VLEN1024 FP16 m16n32k8 3x3 D1, equal stride 1 or 2, with
ADD_BIAS_MINMAXCLIP also admits compact rows. Let `P=KC*16*8*2`,
`MR=16/SW`, `L=ceil(((W-1)*SW+3)/16)` and
`PH=(output_tile_height-1)*SH+3`. Packing writes `PH*L*P` bytes. The
activation load's exclusive upper bound is
`(PH-1)*L*P + (ceil(W/MR)+1)*P - 128`: each KC reads the current panel's
two 128-byte halves and the next panel's first half; terminal KC has no further
activation preload. Only unstored M lanes consume loads beyond the logical
row. The existing IME1 bound is analogous with `P=KC*8*8` and a 32-byte half.

For these proven compact-row tuples, the terminal read span may overlap a
following read-only B buffer. Pack only the logical A payload, then initialize
B before invoking the kernel. A/B/metadata write regions remain disjoint and
the complete read extent remains within the allocated TCM range. One NB weight
panel covers the actual extra activation reads; it need not cover an arbitrary
guard allocation floor. Native placement therefore reserves
`max(A_payload+guard, A_payload+B_bytes+placed_metadata_bytes)` bytes, not the
sum of overlapping read and write ranges. DDR fallback retains a standalone
guard. The new runtime packed-A cache is confined to these compact-row tuples.
Copies must exclude the guard and use the actual short tile's payload size;
copying the readable tail back into A can corrupt B.

## spe_poolnd_max_nc / spe_poolnd_avg_nc / spe_poolnd_avg_quantize_nc

- Status: `experimental`; scalar/RVV declarations, explicit instances and artifact
  selectors are present. Hardware verification is reported separately; a successful
  cross build does not establish a hardware pass.
- Scope: `spekernel_ext`; semantic category: pooling channel reduction.
- Arch: `mlir::speir::spekernel_ext::{scalar,rvv}`. RVV requires RV64 vector
  execution and FP16 vector support for half instances; no IME requirement.
- Template: only `T`. Maximum exports `float`, `_spe_fp16_`, `int8_t`;
  average exports `float`, `_spe_fp16_`; quantized average exports `int8_t`.
  Rank/window geometry and NB are not template parameters.

### API

The declarations below are identical in the scalar and RVV namespaces:

```cpp
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output,
                       int64_t valid_taps, int64_t channels);
template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps, T * output,
                       int64_t valid_taps, int64_t channels, int64_t divisor);
template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps, T * output,
                                int64_t valid_taps, int64_t channels, int64_t divisor,
                                float input_scale, int32_t input_zero_point,
                                float output_scale, int32_t output_zero_point);
```

One call reduces a window into one output spatial position and a contiguous
channel stripe. Every active tap already addresses its first channel. The tap
addresses may be unrelated; each points to `channels` readable elements. Output
has `channels` writable elements, with no overlap with the input. All counts are
**elements**; this ABI has no stride or offset fields. Callers calculate checked
byte addresses and channel offsets exactly once. Data requires ordinary T
alignment; no vector alignment or rounded channel allocation is required.

`valid_taps`, `channels`, and `divisor` are nonnegative. An active tap is nonnull;
when `valid_taps == 0`, the table itself may be null. With zero channels, output
may also be null and no data is accessed. The table and activations remain alive
only for the synchronous call. There is no retained state, heap allocation,
scratch, padding row or epilogue pointer. The caller owns the pointer table, its
workspace and all input/output storage.

The caller enumerates only actual input samples. Exclude-pad average passes
`divisor = valid_taps`. Include-pad passes the number of sampled coordinates
inside the **declared padded input domain**, independently on every axis;
positions beyond that domain introduced solely by ceil do not increase the
count. Dilation affects sampled coordinates, not a dense padded bounding box.
The kernel needs no rank or geometry to interpret that explicit divisor. Max
never inserts padding values into the active table.

### Reference semantics

```text
maximum: seed = -infinity (floating) / -128 (INT8)
         reduce fmax / integer max across valid taps
average: sum valid samples in FP32, divide by divisor, convert to T
INT8 average:
  corrected = exact INT64(sum(raw_codes) - valid_taps * input_zero_point)
  scale = (input_scale / float(divisor)) / output_scale
  normalized = float(corrected) * scale
  result = saturate_INT8(RNE(normalized) + output_zero_point)
```

Floating maximum ignores NaN when compared with its numeric seed or another
numeric value; an all-NaN or empty window produces -infinity. This is the chosen
seeded fmax contract, not a claim about unspecified provider-specific ONNX NaN
payload behavior. Floating average propagates NaN through ordinary sum
arithmetic and accumulates F16 inputs in F32 before narrowing. An empty/zero-
divisor average safely emits real zero, or the INT8 output zero point. Native
operator admission independently rejects empty divisors for actual outputs.

INT8 scales are finite and positive and zero points lie in [-128,127]. The caller
must bound `valid_taps <= INT64_MAX / 255` before launch to keep raw sum,
correction and corrected accumulation representable. RVV widens to INT64; it
does not inherit the small-window INT16 restriction of older2D average kernels.
The final conversion rounds to nearest-even **before** adding the output zero
point. NaN normalized values map to encoded real zero, infinities saturate.
The new scalar private helper uses bounded floor/half/parity arithmetic; RVV
uses explicit RNE conversion. Neither changes the caller's floating environment
or alters the old shared quantization helper. Preceding FP32 normalization still
uses the existing SPE calling environment; arbitrary fenv modes are not promised
to produce identical full-pipeline FP32 arithmetic.

### Selection and example

`SelectSpePoolNdMaxNcNs(target,dtype)`, `SelectSpePoolNdAvgNcNs(target,dtype)` and
`SelectSpePoolNdAvgQuantizeNcNs(target,dtype)` select the exact dtype inventory
above and throw for an unregistered dtype. Selectors choose RVV when the target
package and hardware profile contain it, otherwise scalar. Native callers use
compiled-library capabilities; cross-compilation callers must supply the actual
target package capabilities. A selector result does not execute a kernel.

```cpp
const float a[] = {-5, -2}, b[] = {-3, -4};
const float * taps[] = {a, b};
float out[2];
// Two valid samples and one declared pad sample: divide by three.
scalar::spe_poolnd_avg_nc<float>(taps, out, 2, 2, 3);
```

RVV vectorizes channels with dynamic VL and handles the tail without overreading.
No measured performance claim is made. Window enumeration/scheduling is owned
by the caller; these primitives do not replace existing2D row-table fast paths.
Declaration, explicit-instance and selector inventory are cross-checked by the
shipped-core-linked `PoolNdKernel.*` tests; device validation remains separate.

## Spatial Resize

See [the complete Resize contract](resize.md) for NWC/NHWC/NDHWC signatures,
explicit scalar/RVV instances, element pitches, global/view geometry and backend
boundaries. Default supports 1D/2D/3D; TileCompiler lowers only `pd_op.resize2d`.

### `spe_reduce`

- Status: `stable` for the listed source-verified instances; device execution is separate evidence.
- Scope: `spekernel`; semantic category: nn.
- Arch: scalar and RVV through `get_spe_reduce_function(arch, Tin, Tout, op)`.
- Relevant instances: F32/F16 to the same dtype for ReduceMean/ReduceSum/ReduceMax/ReduceMinMax;
  F32/F16/I8 to I64 for ArgMax/ArgMin. Other instance sets are not implied by this entry.

```cpp
template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce(void *in, int64_t in_offset, int64_t in_stride_0,
                void *out, int64_t out_offset, int64_t out_stride_0,
                int64_t in_size);
```

Offsets and strides are **bytes**, but this interface is restricted to contiguous
vectors: `in_stride_0=sizeof(Tin)` and `out_stride_0=sizeof(Tout)`. A non-last
logical axis must be gathered before calling it. Count must be positive; one
output element is written except ReduceMinMax, which writes two contiguous
values in minimum/maximum order. Storage must be naturally aligned and disjoint.
The kernel owns no scratch or payload.

Arg returns the first extremum index. Last-index semantics can reverse the
logical gather order and map the returned I64 index with exact integer
`count-1-index` metadata arithmetic. The existing F16 RVV Arg path initializes
finite extrema; Default selects its scalar tuple for infinity/extreme tie
correctness. Generic F16 RVV Mean materializes a half sum before division and
can overflow even when the final average is representable; Default does not
use that tuple for general Mean. The extension Avg NC below retains wide
accumulation until final conversion.

```cpp
int64_t index;
auto argmax = get_spe_reduce_function(arch, typeid(float), typeid(int64_t), spe_reduce_op::ArgMax);
argmax(contiguous_input, 0, sizeof(float), &index, 0, sizeof(index), count);
```

MinMax is used over contiguous physical runs before scalar summary merging in
DynamicQuantizeLinear. It is not an all-element nonfinite validator: NaN handling
can depend on position and architecture. Finite input remains the caller's
precondition. No throughput claim follows from source registration.

### `spe_reduce_sum_cn`

- Status: `stable` for the F32/F16 MINMAXCLIP instances; hardware validation is separate.
- Scope: `spekernel`; semantic category: nn.
- Arch: the public selector currently returns the existing scalar implementation.

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_cn(void *in, int64_t in_offset,
                      const std::array<int64_t, 2> &in_stride,
                      void *out, int64_t out_offset,
                      const std::array<int64_t, 2> &out_stride,
                      int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

Matching F32 or F16 input/output and `EPILOGUE_TYPE_MINMAXCLIP` are the relevant
registered tuples. Input is `[c,n]`: reduce the first dimension, leaving a
contiguous vector of `n` outputs. Input row pitch may include gaps;
`in_stride[1]=sizeof(T)` and `out_stride[0]=sizeof(T)`. Both counts are positive;
`n_start` does not move already positioned pointers. Offsets and strides are
bytes, storage is naturally aligned, input/output do not alias, and no scratch
is required. The scalar sum accumulates in double and converts once.

A null epilogue uses finite dtype clip bounds. To preserve infinities, provide
`spe_epilogue_params_t<float>` with MinMaxClip bounds `-infinity,+infinity`.
Public CN's `[reduced,surviving]` argument order matches extension Avg/Max NC's
`[n,c]` physical layout, despite the opposite naming. Do not exchange their
argument names without checking the exact declaration.

```cpp
spe_epilogue_params_t<float> bounds{};
bounds.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
bounds.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();
auto sum = get_spe_reduce_sum_cn_function(arch, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP);
sum(input, 0, {row_pitch_bytes, sizeof(float)}, output, 0,
    {sizeof(float), sizeof(float)}, reduction_rows, channels, 0, &bounds);
```

Declarations, implementations and selectors were cross-checked. No new kernel
ABI or instance is introduced by Default's native reduction consumers.


## Quantized sum reduction

- Scope: `spekernel_ext`; status: scalar reference and RVV registered.
- Template: `spe_reduce_sum_quantize_nc<int8_t,int8_t,EPILOGUE_TYPE_MINMAXCLIP_REQUANT>`.
- API matches `spe_reduce_avg_quantize_nc` above: byte input/output offsets and
  two byte strides, `n,c,c_start,in_scale,in_zp,out_scale,out_zp,epilogue`.
  It sums `n` rows independently for each of `c` columns, without division.
  Output column pitch is `out_stride[0]`; `c_start` never repositions pointers.
- Positive strides must address valid, nonoverlapping input/output storage;
  n must be positive with `255*n` representable in int64. No workspace or
  thread coordination. Channels may tail at arbitrary widths.
- Scalar accumulates signed int64 and applies the input zero-point correction
  once. RVV uses I32 lanes only when `255*n <= INT32_MAX`, contiguous channels
  and contiguous output; otherwise it calls the scalar I64 reference. Both
  normalize the complete sum once, clip in the real domain if a float epilogue
  is supplied, round nearest-even and saturate to signed I8. Null epilogue means
  no real-domain clipping. Encodings require finite positive scales and I8 zps.
- `SelectSpeReduceSumQuantizeNcNs` accepts only the registered I8/I8 REQUANT tuple.
  Existing average and max kernels are unchanged; quantized Mean reuses average,
  while encoding-preserving Max uses the existing signed-I8 maximum.
