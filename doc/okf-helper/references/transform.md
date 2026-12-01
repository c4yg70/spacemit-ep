# 数据布局转换 Kernel

本页描述用于矩阵布局准备和数据重排的 transform 类 kernel。公共 memref 的 offset 和 stride 都是**字节**。

### `spe_pack`

- 状态（Status）：注册表中存在的 scalar/RVV/IME2 模板组合为 `stable`
- Scope：`spekernel`
- 证据：声明、scalar 实现、目标特化和注册信息已交叉核对

#### 架构（Arch）

按架构列出已注册的代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pack<1, 1, 8, 8, false, false>(...);
  template void spe_pack<2, 2, 16, 16, false, false>(...);
  template void spe_pack<4, 4, 8, 16, true, true>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pack<1, 1, 8, 8, false, false>(...);
  template void spe_pack<2, 2, 16, 16, false, false>(...);
  template void spe_pack<4, 4, 8, 16, false, true>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_pack<1, 1, 16, 16, false, false>(...);
  template void spe_pack<2, 2, 16, 8, false, false>(...);
  template void spe_pack<2, 2, 8, 16, true, true>(...);
  ```
调度必须同时匹配元素字节数、block 尺寸和两个排列布尔值；模板能够编译不等于该组合已注册。

Public RVV instances `<2,2,8,8,false,false>` and `<4,4,8,8,false,false>` use
dynamic VL, including VLEN256 and VLEN1024. Both the public runtime factory and
TileCompiler artifact table register these two tuples without a fixed VLEN.
They honor both input byte strides and outer output pitches, fill every declared
physical block (including extra padded blocks and zero logical domains), and
preserve input and nonzero pad bit patterns. Masked K-tail loads do not read
disabled lanes; entirely padded rows/blocks never form a source address. No
extension pack entry is needed. Public scalar remains the general reference.

Public IME2 FP16 16x8 consumes an entire logical K row from `pad_raw` for missing
M rows; provide a full zero row (compiler allocates aligned Kp capacity), not
one scalar.

#### 模板参数（Template）

```cpp
template <size_t in_element_bytes, size_t out_element_bytes,
          size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void spe_pack(void *in, int64_t in_offset,
              const std::array<int64_t, 2> &in_stride,
              void *out, int64_t out_offset,
              const std::array<int64_t, 2> &out_stride,
              const std::array<int64_t, 2> &in_size,
              const std::array<int64_t, 4> &out_size,
              void *pad_raw);
```

- `in_element_bytes`、`out_element_bytes` 是输入和输出元素字节数，常见稳定值为 1、2、4。
- `mb`、`nb` 是内部 tile 的两个维度。
- `perm_inner` 调换 tile 内部的 `mb/nb` 顺序；`perm_outer` 调换外层 block 顺序。
- `in_size` 为 `[M,K]`；`out_size` 为 `[outer0,outer1,mb,nb]`，
  还包含尾块的分配尺寸。

#### 接口（API）

offset 和两个 stride 数组的单位都是字节。输入可以是带 stride 的二维矩阵，
scalar 参考按 `in[m*in_stride[0] + k*in_stride[1]]` 取值。输出必须为对应
packed 布局分配足够空间。越界输入元素使用 `pad_raw` 指向的值填充；alias
不是公共契约，默认输入输出不重叠。

除上述两组动态 VL 的 8x8 RVV 实例外，现有 RVV/IME2 特化仍要求
`in_stride[1] == in_element_bytes`。TileCompiler 的 ABI selector 从 lowering
的字节 stride 提取连续性事实，`SelectSpePackNs` 按实例能力决定是否加速：
这两组实例支持非连续或未知 K stride，其余实例在未证明连续时使用 scalar。
直接调用该 selector 默认 `contiguous_inner=true`，调用者需满足既有连续性前提。
公共 runtime factory 没有 stride 参数，其 legacy 实例的连续性前提仍由调用者保证。

scalar 实现即使 M/K 整除也会读取 `pad_raw`。调用方传入一个有效的填充值元素。
IME2 的 FP16 行优先 `16x8` 和 `32x8` 内核会广播该值，填充缺失的行和列。

#### 参考语义（ref）

```text
for each outer block and each inner (mi, ni):
  source = input[m_idx, n_idx] if in bounds else pad_value
  write source according to perm_inner and perm_outer
```

布局组合如下：

| `perm_inner` | `perm_outer` | packed 顺序 |
|---|---|---|
| false | false | `[m//mb, n//nb, mb, nb]` |
| true | false | `[m//mb, n//nb, nb, mb]` |
| false | true | `[n//nb, m//mb, mb, nb]` |
| true | true | `[n//nb, m//mb, nb, mb]` |

#### 示例（example）

```cpp
constexpr int64_t M = 16;
constexpr int64_t K = 24;
constexpr int64_t mb = 16;
constexpr int64_t nb = 8;
constexpr int64_t out_nc = 1;
constexpr int64_t out_kc = (K + nb - 1) / nb;
float pad = 0.0f;
std::array<int64_t, 2> in_stride{K * sizeof(float), sizeof(float)};
std::array<int64_t, 2> out_stride{out_kc * mb * nb * sizeof(float),
                                   mb * nb * sizeof(float)};
spe_pack<sizeof(float), sizeof(float), 16, 8, false, false>(
    input, 0, in_stride, packed, 0, out_stride,
    {M, K}, {out_nc, out_kc, mb, nb}, &pad);
```

调用前必须按 dtype、`mb`、`nb` 和两个排列布尔值查询特化，不要只看
模板签名。

#### 性能说明（Performance notes）

`spe_pack` 为后续 `spe_mmt4d` 创建 blocked 布局。生产者和消费者使用
相同 block 尺寸时，可以避免再次 repack。RVV/IME2 对部分 tile 有专门实现，
scalar 负责参考和 fallback。

#### 已知陷阱（Known pitfalls）

- `pad_raw` 须指向一个有效的填充值元素。
- stride 单位是字节，与扩展计算 kernel 的元素 stride 不同。
- `out_size` 描述 packed 分配，不只是逻辑 `[M,K]` 范围，尾块必须有空间。

#### 证据

声明、布局语义、目标特化和注册调度结果已完成交叉核对。

## Pack v2

`spe_kernel_cxx_v2.h` 提供普通 pack、slide 和 fused im2col 的直接入口和工厂。
三个直接入口均按值接收输入、输出视图，步长按字节计。
对应的直接函数类型为 `spekernel::spe_pack_v2_function_def<Src,Dst>`、`spekernel::spe_pack_slide_v2_function_def<Src,Dst>` 和
`spekernel::spe_im2col_pack_2d_v2_function_def<Src,Dst>`，由 `spe_kernel_func_types_v2.h` 声明。工厂按 `march` 和视图类型选取架构实例。
fused im2col 的模板工厂接受编译期卷积几何，其输入可以写成 NHWC 的元素类型或对应的 1×1 行优先视图。
Default 的 expanded Conv 使用同一工厂的运行时重载，传入目标布局的类型标识、PIR 扩宽后的卷积窗口、步长和膨胀率。
各架构的实现和工厂位于 `src/<arch>/spe_pack_v2.cc`、`spe_pack_slide_v2.cc` 和 `spe_im2col_pack_v2.cc`。
普通 pack、slide 和 im2col 的直接入口均要求有对应的已编译实例。每个架构在本算子的 `.cc` 中登记布局，im2col 还登记卷积核、步长和膨胀率。等价的折叠布局和更强对齐复用同一实例。运行时用工厂查询支持情况，未登记组合返回空。

| 工厂 | 函数类型 | 架构 |
|---|---|---|
| `get_spe_pack_function_v2<Src,Dst>` | `spe_pack_function_def` | scalar、RVV、IME2 |
| `get_spe_pack_slide_function_v2<Src,Dst>` | `spe_pack_slide_function_def` | scalar、RVV、IME2 |
| `get_spe_im2col_pack_2d_function_v2<In,Dst,KH,KW,SH,SW,DH,DW>` | `spe_im2col_pack_2d_function_def` | scalar、RVV、IME2 |

已知目标架构时，也可在相应的架构命名空间绑定 typed 实现，例如
`rvv::spe_pack_v2<Src,Dst>`。直接绑定须满足该架构实例的几何和 ISA 条件。
运行时工厂负责检查这些条件并选择回退实现。

直接调用 `spe_pack_v2` 或 `spe_pack_slide_v2` 时，`in_size` 是有效输入的行数和列数，
`out_size` 是两条物理外轴上的块数。行优先网格传 `{行块数, 列块数}`，列优先网格传
`{列块数, 行块数}`。目标视图确定块内尺寸和排列。工厂返回的 memref 入口沿用四维
`out_size`，取前两维传给直接入口，并把各自的有符号字节 offset 加到基址。
下例将 31×5 个 FP32 权重打包为一个 32×8 的 transb 块。

```cpp
#include "spe_kernel_cxx_v2.h"

using namespace mlir::speir;
void pack_weights(const float *weights, float *packed) {
    float pad = 0;
    spekernel::spe_pack_v2(ConstPackedPtr<float, Tile2D<1, 1>>(weights), {5 * sizeof(float), sizeof(float)},
                           PackedPtr<float, Tile2D_T<32, 8>>(packed), {256 * sizeof(float), 256 * sizeof(float)},
                           {31, 5}, {1, 1}, &pad);
}
```

按 `out_size` 传入完整物理分配，包括额外的全 padding 块。填充值保持原始位模式。
这三类 pack 搬运等字节宽度的完整存储单元。已打包的 INT4 数组可用 `std::byte` 视图按字节原样搬运。
字节内重新配对 nibble 属于独立的 `spe_shuffle_pack_x4` 操作。
行主序输入 `T[M,N]` 按字节传 `in_stride = {P, sizeof(T)}`，其中 `P >= N * sizeof(T)`。
RVV/IME2 的普通 pack 和 slide 用实际行距读取有效列，按请求的物理网格写入紧排的输出块，多出的块填入 `pad_raw` 的值。
水平或反向 slide 以及原生内核无法表示的步长由 scalar v2 处理。各特化按实际访存宽度检查对齐。
例如 RVV INT8 的 8×8 和 16×16 slide 对未按 8 字节对齐的输出使用字节向量写入，输入行距可以是奇数。
RVV 行优先 8×8 的 x16/x32 普通 pack 还支持独立的列和块步长。
slide 的偏移按逻辑输入元素计。按 dilation 分组打包继续调用原有 `spe_pack_slide_shuffle`。
fused im2col 的两组二维尺寸分别传 `{输入高, 输入宽}` 和 `{输出高, 输出宽}`，
`output_start/output_count` 选定要打包的输出位置。NHWC 行和像素的步长仍按字节计，
块内尺寸由目标视图提供。IME2 的 INT8 IC4 3×4、6×8 和 7×8 窗口在输出宽度对齐且从行首打包完整行时可用整行汇编。
非整块宽度、行中起点和跨行区间可用向量 intrinsic 打包完整 M 块，最后一个不满的 M 块由 scalar 填充。
RVV VLEN256 的 7×8 IC4 窗口支持行中切片，在输入行或输出块无法满足 64 位访存对齐时使用字节向量搬运。
长度为零时不写输出。RVV 的 INT8 8×8 块在 3×4、stride 2 的窗口上支持显式空间
padding。v2 的边界处理使用实例自身的 3×4 几何。v1 的这个实例需使用预先填充的图像并传入零 padding。

scalar slide 的 v2 对已登记的混合 `perm_inner/perm_outer` 组合按布局填充。
v1 scalar 对这些组合在启用断言时报告未实现，关闭断言时跳过写入。

## spe_memcpy2d

- **Scope / Status:** `spekernel`, `stable` for element sizes 1, 2, 4 and 8 bytes.
- **Arch:** public dispatch selects RVV when available, otherwise scalar. No
  IME-specific layout is involved.
- **Template:** `template<size_t element_bytes>`; this is a byte-preserving copy,
  not a dtype conversion.

```cpp
void spe_memcpy2d(void* in, int64_t in_offset, int64_t in_stride_0,
                  void* out, int64_t out_offset, int64_t out_stride_0,
                  int64_t n, int64_t c);
```

Offsets and row strides are **bytes**; `n` counts rows and `c` counts elements
per row. Columns are contiguous; rows may have independent gaps. Every copied
row spans `c * element_bytes` bytes. The caller supplies valid non-overlapping
source/destination regions and nonnegative dimensions; the kernel performs no
allocation or bounds validation and does not provide memmove semantics.
RVV uses byte loads/stores without requiring cache-line alignment or a separate
scratch/padding buffer. Zero rows or zero columns copy nothing. Contrib attention restricts its
packed path to positive row strides and uses `<2>`/`<4>` for FP16/FP32 staging;
its arbitrary-strided Reference path remains separate.

```cpp
auto copy = get_spe_memcpy2d_function(arch, sizeof(T));
copy(source, head_offset_bytes, source_row_pitch_bytes,
     compact, 0, D * sizeof(T), rows, D);
```

The scalar implementation copies each logical row using `spe_memcpy`. The RVV
implementation uses an eight-row assembly loop with LMUL=1 when a row fits
in one vector register. With K3's 1024-bit VLEN, the same loop uses LMUL=2 for
rows of 129 through 256 bytes. Remaining rows use a one-row assembly loop.
Rows wider than these limits use the existing RVV `spe_memcpy` per row. Both
paths preserve the gaps between rows and copy only the requested rectangle.

## DepthToSpace byte-copy consumer

Default and TileCompiler reuse existing `spe_memcpy2d<element_bytes>` for
DepthToSpace. Each `(N,C,H,dh,dw)` stripe copies `W` one-element rows, with the
source width byte pitch and `blocksize * destination_width_byte_pitch`.
DCR selects source channel `(dh*blocksize+dw)*Cout+c`; CRD selects
`c*blocksize*blocksize+dh*blocksize+dw`. Explicit NCHW/NHWC determines physical
axis positions. This performs bit-preserving movement for admitted 1/2/4-byte
storage and needs no scratch, conversion or new kernel ABI.
