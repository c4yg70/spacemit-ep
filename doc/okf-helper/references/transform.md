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

scalar 实现即使 M/K 整除也会读取 `pad_raw`，因此不能传空指针；需要零填充时
传入一个有效的零值对象。IME2 的 FP16 `16x8` / `32x8`、
`perm_inner=false, perm_outer=false` 特化会把缺失输入行的地址替换成
`pad_raw`，随后读取整行。因此这些特化要求 `pad_raw` 指向至少
`in_size[1] * in_element_bytes` 字节的填充值行，不能仅传一个标量。
调用方可以按 K block 向上对齐该行，并把它计入 workspace；例如 Attention
复用长度为 `max(padded sequence_length,padded head_size)` 的零行供 Q/K/P pack 使用。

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

- `pad_raw == nullptr` 对 scalar 实现无效；IME2 FP16 非转置 pack 的缺行路径还要求完整填充值行。
- stride 单位是字节，与扩展计算 kernel 的元素 stride 不同。
- `out_size` 描述 packed 分配，不只是逻辑 `[M,K]` 范围，尾块必须有空间。

#### 证据

声明、布局语义、目标特化和注册调度结果已完成交叉核对。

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
