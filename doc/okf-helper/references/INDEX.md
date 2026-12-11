# OpenKernelFormat（OKF）索引

**OKF 版本：** `0.1`

OpenKernelFormat 是描述 `spine-kernel` 和 `spine-kernel-ext` 的文档规范。
每个条目都应遵循 [TEMPLATE.md](TEMPLATE.md)，并区分“已经注册的特化”和
“只有通用声明的形式”。本目录只保留接口、布局、调度和使用约束，不展开工程
实现细节。

## Public header boundary

`src/spine_kernel_ext/inc/spe_kernel_ext.h` provides the kernel declarations,
required ABI types and public allocation contracts. `spe_kernel_artifacts.h`
in the same directory provides the artifact selection API.
`src/spine_kernel_ext/inc/spe_kernel_ext_utils.h` defines quantization helpers
and policies shared by extension kernels and the Default backend.

`src/spine_kernel_ext/src/spe_kernel_ext_common_inner.h` defines portable
helpers and instance lists shared by extension implementations.
Architecture-specific helpers live alongside their callers, including
`spe_normalization_rvv_utils.h` in `src/spine_kernel_ext/src/rvv/`.
These private headers use the source tree's implementation include paths. The public kernel
header depends only on the SPE data and operation types, not internal block
implementations or the aggregate public SPE function declarations. Explicit
instantiation and specialization definitions belong in implementation files.
Kernel templates in the public header have primary declarations only: no concrete
instance lists, `extern template`, `template <>` declarations, or macros
enumerating supported template arguments. Artifact registration describes the
implementations available for dispatch.
`SoftmaxWorkspaceElements(nc,n,c)` is the shared Softmax/LogSoftmax allocation
contract: NC reserves `c+8` floats and CN reserves `n*(c+1)` floats; empty
geometry returns zero and an unrepresentable element count throws.

## 运行库打包

SPE kernel、extension、contrib operator 与 Spert 运行时统一打包为
`libspacemit_core.so`，TileCompiler JIT 只链接该库。既有 kernel namespace 和
artifact 选择规则不变。Contrib 使用独立的 `mlir::speir::speoperator` C++ 调用及
元素步长 `DLTensor`，不进入 SPE kernel 注册表；详见
[whole operator 契约](../../tile_compiler/operator_call.md)。

Linux RISC-V 的 GNU ELF 链接将原 SPE archive 的代码放入独立的
`.text.spekernel`，保持 archive 内部顺序及 whole-archive 行为。模块按当前
K1/K3 支持核心最大的指令缓存 `size / ways` 周期（64 KiB / 4 = 16 KiB）
与 ELF common page size 的较大者对齐，同时设置 section alignment，使加载段
及 ASLR 基址遵守该边界。扩展代码增长不再改变 SPE 模块的虚拟 PC 低位周期；
这不保证物理缓存颜色，也不固定整个 DSO 或 extension 函数的位置。
该布局仅对已验证的 GNU RISC-V Linux 链接配置启用，不改变导出、ABI、运行时
后端选项或 JIT 链接接口。新增核心时应复核此资源上界及整模型回归。

## 状态与证据

| 状态 | 含义 | 采用条件 |
|---|---|---|
| `stable` | 当前可以对外说明的可选内核特化 | 声明、实现和注册信息三者一致 |
| `experimental` | 有实现依据，但不属于默认可选集合 | 有实现依据，注册信息可能不完整 |
| `deprecated` | 为迁移或兼容性保留 | 仍可使用，但必须说明替代方案 |
| `unverified` | 只有通用形式或局部依据，不能直接承诺可用 | 使用前必须重新核对当前构建产物 |

状态针对具体的模板参数组合，而不是整个算子家族。例如，通用
`_common` 形式可以是 `unverified`，同一家族中已经注册的 RVV 特化仍可为
`stable`。

## 术语

- **Scope：** `spekernel` 表示公共/第三方 ABI，`spekernel_ext` 表示扩展 ABI。
- **Arch：** `scalar`、`rvv`、`ime1`、`ime2`。
- **Dtype：** 使用 `float`、`_spe_fp16_`、`int8_t`、`uint8_t`、`int32_t`、
  `int64_t` 等接口中的原始拼写。
- **Stride 单位：** 公共 `spekernel` memref 通常使用字节；扩展图像内核的
  几何 stride 通常使用元素个数，必须以条目说明为准。
- **连续性：** `contiguous`、`strided` 或 `restricted`。签名中出现 stride
  参数，并不代表实现支持任意非连续视图。

## 分类

| 分类 | 文档 | 覆盖家族 |
|---|---|---|
| 2D pointwise extensions | [pointwise_2d.md](pointwise_2d.md) | Eight byte-pitch unary/binary/cast/Q/DQ/requantize families; Q has an explicit division overload |
| 一元与逐元素 | [unary.md](unary.md) | `spe_unary`、`spe_binary`、`spe_cast` |
| 神经网络与扩展 | [nn.md](nn.md) | `spe_mmt4d`、`spe_mmt4d_transb`、`spe_permute`、卷积、池化、`spe_mv`、tile copy |
| 数据布局转换 | [transform.md](transform.md) | `spe_pack` |

## Kernel 目录

| Kernel | Scope | 状态 | 架构摘要 | 文档 |
|---|---|---|---|---|
| `spe_resize{1,2,3}d_linear_nc` / `spe_resize{1,2,3}d_nearest_nc` | `spekernel_ext` | explicit registered instances | scalar / RVV; INT8 linear scalar; Default 1D/2D/3D, TileCompiler 2D only | [Resize](resize.md) |
| `spe_gather<element_bytes,Index>` | `spekernel_ext` | `stable` eight instances per architecture; hardware verification separate | scalar / RVV contiguous stripes with per-element fallback, signed element strides, INT32/INT64 indices, negative-index checks | [Gather](gather.md) |
| `spe_where_1d<ElementBytes>` | `spekernel_ext` | `stable` explicit instances | scalar / RVV, opaque 1/2/4/8-byte elements and independent broadcasts | [Where](where.md) |
| `spe_log_softmax_nc` / `spe_log_softmax_cn` | `spekernel_ext` | stable explicit FP32/FP16 instances; workspace changes not execution-verified | scalar/RVV, independent byte row pitches, shared Softmax workspace contract with null compatibility; unaligned RVV calls fall back to scalar | [nn.md](nn.md#spe_log_softmax_nc--spe_log_softmax_cn) |
| `spe_softmax_nc` / `spe_softmax_cn` | `spekernel_ext` | stable | FP32/FP16, scalar/RVV, independent byte pitches and shared workspace. Default and TileCompiler use `SelectSpeSoftmaxExtNs` | [nn.md](nn.md#spe_softmax_nc--spe_softmax_cn) |
| `spe_{unary,binary,cast,quantize,dequantize,requantize}_2d` and fused `_2d_quantize` | `spekernel_ext` | `stable` explicit instance sets; hardware verification is separate | scalar/RVV, independent byte row pitches and binary two-axis broadcast | [pointwise_2d](pointwise_2d.md) |
| `spe_unary<Tin,Tout,op>` | `spekernel` | `stable` | scalar、RVV | [unary](unary.md#spe_unary) |
| `spe_binary<Tlhs,Trhs,Tout,op,vector_scalar>` | `spekernel` | `stable` | scalar、RVV | [unary](unary.md#spe_binary) |
| `spe_cast<Tin,Tout>` | `spekernel` | `stable` | scalar、RVV | [unary](unary.md#spe_cast) |
| `spe_cast_2d<int32_t/int64_t, bool>` | `spekernel_ext` | `stable` | scalar、RVV，按整数非零转换并写入单字节 BOOL | [pointwise_2d](pointwise_2d.md#template-instances-and-selection) |
| `spe_mmt4d<L,R,O,block,blockwise,epilogue>` | `spekernel` | `stable` | scalar、IME2 | [nn](nn.md#spe_mmt4d) |
| MMT4D v2 matrix, transb and quantize | `spekernel` | Same registered instances as the corresponding v1 family | scalar/IME2 matrix, scalar/RVV transb, scalar/IME1/IME2 quantize | [MMT4D v2](nn.md#mmt4d-v2) |
| `spe_mmt4d_quantize<i8,i8,f16,m8n16k8,false,DEQUANT>` | `spekernel` | scalar reference + IME1 specialization | VLEN256; FP32 scale/bias/clip, final FP16 store | [nn](nn.md#ime1-int8-matrix-with-fp16-output) |
| `spe_mmt4d_quantize<i8,i8,i8,block,false,epilogue>` | `spekernel` | HP parameter ABI documented; targeted validation | scalar/IME2; m16n32k16/140 and m32n32k16/224 | [nn](nn.md#dense-depthwise-and-matrix-vector-requantization) |
| `spe_mmt4d_transb<...>` | `spekernel` | `stable` | scalar、RVV | [nn](nn.md#spe_mmt4d_transb) |
| `spe_conv2d_direct_pack<T,MB,KB>` | `spekernel_ext` | `stable` | scalar FP16 16×8 and INT8 8×8/16×16, RVV VLENB32 INT8 8×8/16×16, IME2 VLENB128 FP16 16×8 and INT8 16×16 | [nn](nn.md#spe_conv2d_direct_pack) |
| `spe_permute<bytes>` | `spekernel` | `stable` | scalar、RVV、IME2 | [nn](nn.md#spe_permute) |
| `spe_memcpy2d<element_bytes>` | `spekernel` | `stable` | scalar/RVV, contiguous columns, independent byte row pitches | [transform](transform.md#spe_memcpy2d) |
| `spe_pack<in_bytes,out_bytes,mb,nb,perm_inner,perm_outer>` | `spekernel` | `stable` | scalar/RVV/IME2; public 2/4-byte 8x8 false/false RVV supports dynamic VL and both byte strides | [transform](transform.md#spe_pack) |
| Pack v2, slide and fused im2col | `spekernel` | Same selection keys as the corresponding v1 family | scalar/RVV/IME2 according to the family | [Pack v2](transform.md#pack-v2) |
| `spe_mmt4d_quantize<i8,i8,i32,m16n32k16,false,NONE>` | `spekernel` | `stable` existing scalar/IME2 exports | Exact integer dot plus per-tap column correction; no requantization | [ConvTranspose](convtranspose.md#public-matrix-integration) |
| `spe_conv2d_transpose_finalize_quantize` | `spekernel_ext` | `stable` I32/F32/I8 ABI; K3 validation separate | scalar/RVV separate F32 multiply/add, RNE before integer zero point and saturation | [ConvTranspose](convtranspose.md#spe_conv2d_transpose_finalize_quantize) |
| `spe_col2im_2d_nc` / `spe_col2im_2d_nc_common` | `spekernel_ext` | `stable` explicit input/output types; K3 validation separate | scalar/RVV six fixed geometries and dynamic geometry; F16/F16, F16/F32, F32/F32, I32/I32 partial accumulation | [ConvTranspose](convtranspose.md#spe_col2im_2d_nc--spe_col2im_2d_nc_common) |
| `spe_conv2d_transpose_mmt4d_pack_weight` / `spe_conv2d_transpose_finalize` | `spekernel_ext` | `stable` explicit FP16/FP32; pack also INT8 NB32/KB16/false | scalar/RVV IOHW per-tap packing and FP32 bias/clip/store | [ConvTranspose](convtranspose.md) |
| `spe_im2col_2d_nc<T,kh,kw,sh,sw>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable` | RVV 几何特化、scalar 参考 | [nn](nn.md#spe_im2col_2d_nc) |
| `spe_im2col_pack_2d<1,1,8,8,KH,KW,2,2,1,1>` | `spekernel` | explicit scalar/RVV instances for 3x4 and 6x6 | runtime-VL RVV byte packing of padded NHWC windows; scalar handles K/M tails | [nn](nn.md#public-narrow-fused-im2col-pack) |
| `spe_im2col_2d_nc_common<T>` | `spekernel_ext` | `stable` | 通用几何形式；rvv 按 arch 命中，K=S 快 1.5~1.95x、其余几何慢约 10% | [nn](nn.md#spe_im2col_2d_nc_common) |
| `spe_conv2d_dw_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | 已列出的 scalar 参考 + RVV 特化为 `stable`（K1/K3 实测） | NB16/32/64/128 for fp32/fp16/i8, limited by LMUL=2 on RVV; six geometries including 7x7/s1 | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_conv2d_dw_nc_common<T,NB,epilogue>` | `spekernel_ext` | scalar 参考 + RVV 通用几何实现为 `stable`（K3 实测） | NB16/32/64/128 for fp32/fp16/i8, limited by LMUL=2 on RVV; runtime kh/kw/sh/sw/dh/dw supporting arbitrary dilation and asymmetric geometry | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_poolnd_max_nc` / `spe_poolnd_avg_nc` / `spe_poolnd_avg_quantize_nc` | `spekernel_ext` | `experimental`; device verification separate | scalar/RVV valid-tap channel reduction; F32/F16 max/avg, I8 max/quantized avg, explicit divisor, safe I64 sum | [nn](nn.md#spe_poolnd_max_nc--spe_poolnd_avg_nc--spe_poolnd_avg_quantize_nc) |
| `spe_pool2d_avg_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | Listed RVV specializations are `stable` (K3 verified); scalar k3s2 f32 NB32 / fp16 NB64 is x86 verified | RVV interior/edge and scalar fallback; include/exclude-pad divisors and NONE / MINMAXCLIP epilogues | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_pool2d_max_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | 已列出的浮点 scalar 参考 + RVV 特化为 `stable`（K3 实测）；i8 见参考页 | RVV interior/edge、scalar 参考；浮点 NB32，i8 NB32/NB128 | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_conv2d_dw_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（v1 legacy，编译器不再发射） | RVV 几何特化、scalar 参考 | [nn](nn.md#spe_conv2d_dw_nc) |
| `spe_pool2d_avg_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（v1 legacy，编译器不再发射） | RVV 特化、scalar 参考 | [nn](nn.md#spe_pool2d_avg_nc) |
| `spe_pool2d_max_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（v1 legacy，编译器不再发射） | RVV 特化、scalar 参考 | [nn](nn.md#spe_pool2d_max_nc) |
| `spe_reduce<Tin,Tout,op>` | `spekernel` | listed source-verified instances; hardware evidence separate | scalar/RVV contiguous vectors only; F32/F16 reductions and F32/F16/I8 to I64 Arg; F16 Mean/Arg caveats | [nn](nn.md#spe_reduce) |
| `spe_reduce_sum_{nc,cn}<T,T,MINMAXCLIP>` | `spekernel_ext` | `stable` scalar/RVV（float/fp16） | `_nc` 末轴规约 `[N,C]->[N,1]`，`_cn` 非末轴规约 `[C,N]->[1,N]`；fp16 宽累加至 fp32 | [nn](nn.md#spe_reduce_sum_nc--spe_reduce_sum_cn) |
| `spe_reduce_avg_{nc,cn}<T,T,MINMAXCLIP>` | `spekernel_ext` | `stable` scalar/RVV（float/fp16） | `_nc` 末轴规约 `[N,C]->[N,1]`，`_cn` 非末轴规约 `[C,N]->[1,N]`；NHWC GlobalAveragePool / ReduceMean 调度 | [nn](nn.md#spe_reduce_avg_nc--spe_reduce_avg_cn) |
| `spe_reduce_sum_quantize_nc<I,O,EPI>` | `spekernel_ext` | scalar/RVV registered | signed I8 complete centered sum with final requantization, byte pitches | [nn](nn.md#quantized-sum-reduction) |
| `spe_reduce_avg_quantize_nc<I,O,EPI>` | `spekernel_ext` | `stable` scalar/RVV | i8 NHWC window average to i8/f32/f16; prepared scale and zp correction | [nn](nn.md#quantized-average-pooling-and-reduction) |
| `spe_pool2d_avg_quantize_nc` | `spekernel_ext` | `stable` scalar/RVV | i8 NB32/NB128; NONE/MINMAXCLIP; valid-count padding correction | [nn](nn.md#quantized-average-pooling-and-reduction) |
| `spe_layernorm_nc<T>` | `spekernel_ext` | `stable` scalar/RVV | f32/fp16 strided NC, byte strides, upstream moment variance; trailing reserved workspace | [nn](nn.md#spe_layernorm_nc) |
| `spe_layernorm_quantize_nc<int8_t>` | `spekernel_ext` | registered; execution unverified | scalar/RVV, external FP32 affine, S8/FP16/S8 path and 3*C-half workspace, independent INT8 encodings | [nn](nn.md#spe_layernorm_quantize_nc) |
| `spe_batch_norm_spatial<T>` | `spekernel_ext` | experimental scalar/RVV | independent positive byte S/C pitches, compact FP32 per-channel alpha/beta, no workspace | [normalization](normalization.md#compact-affine-spatial-entries) |
| `spe_instance_norm_spatial<T>` | `spekernel_ext` | experimental scalar/RVV | independent positive byte S/C pitches, compact channel affine, centered variance, checked 2*C-float scratch | [normalization](normalization.md#compact-affine-spatial-entries) |
| `spe_group_norm_spatial<T,input_precision,group_affine>` | `spekernel_ext` | experimental scalar/RVV | complete groups, compact C/G affine, version-specific rounding, checked 2*C-float scratch | [normalization](normalization.md#compact-affine-spatial-entries) |
| `spe_reduce_max_{nc,cn}<T,T,NONE>` | `spekernel_ext` | `stable` scalar/RVV（float/fp16/i8） | `_nc` 末轴规约，`_cn` 非末轴规约；无编码转换 | [nn](nn.md#spe_reduce_max_nc--spe_reduce_max_cn) |
| `spe_reduce_min_{nc,cn}<T,T,NONE>` | `spekernel_ext` | `stable` scalar/RVV（float/fp16/i8） | `_nc` 末轴规约，`_cn` 非末轴规约；无编码转换 | [nn](nn.md#spe_reduce_min_nc--spe_reduce_min_cn) |
| `spe_mv<T,nb,kb,epilogue,perm_inner>` | `spekernel_ext` | Explicit row-major / packed layout contracts | RVV F32 `[nc,kc,8,16]`, F16 `[nc,kc,8,32]`; IME2 F16 `[nc,kc,32,8]` (VLEN=1024); scalar references | [nn](nn.md#spe_mv) |
| `spe_tile_cpy_nc<T,rank>` | `spekernel_ext` | rank 2 float/fp16 为 `stable` | RVV、scalar | [nn](nn.md#spe_tile_cpy_nc) |
| `spe_binary_quantize<L,R,O,op,vector_scalar>` | `spekernel` | `stable` registered combinations | i8 ADD/MUL scalar and RVV, contiguous vectors or one scalar | [unary](unary.md#spe_binary_quantize) |
| Public Q/DQ boundaries | `spekernel` | `stable` registered combinations | f32/fp16 Q with f32 scale; i8/i32 DQ to f32; scalar and RVV | [unary](unary.md#public-qdq-boundaries) |
| QDQ unary | `spekernel` | scalar/RVV | Sigmoid/Swish/HardSwish; public quantization contract | [unary](unary.md#qdq-elementwise-unary) |
| `spe_col_scale<I,O>` | `spekernel_ext` | `stable` scalar/RVV | f32 input × weight / output scale; scalar or per-channel weights | [nn](nn.md#spe_col_scale) |
| `spe_colsum_colscale_hp<int8_t,_spe_fp16_>` | `spekernel_ext` | `stable` declaration/implementation/registration; runtime validation separate | scalar/RVV grouped HP bias/scale preparation | [nn](nn.md#spe_colsum_colscale_hp) |
| `spe_colsum<int8_t,int32_t>` | `spekernel_ext` | `stable` scalar/RVV | Five-dimensional packed weight correction with independent NC strides | [nn](nn.md#packed-weight-column-correction) |
| Quantized MV | `spekernel_ext` | `stable` scalar | f32 requantization epilogue | [nn](nn.md#qdq-extension-kernels) |
| Quantized MMT4D / direct convolution | `spekernel` | `stable` declared/registered combinations | INT8 inplace Add on IME1 m8n16k8 (FP32/HP) and IME2 m16n32k16 (FP32) or m32n32k16 (HP), with scalar fallbacks. Direct convolution supports 3x3 s1/s2. | [nn](nn.md#qdq-extension-kernels) |
| `spe_conv2d_expand_mmt4d_pack_weight<T,nb,kb,perm_inner>` | `spekernel_ext` | `experimental` scalar i8 NB16/KB8 and NB32/KB16 | OIHW zero extension of input channels and kernel width, then `[nc,kc,nb,kb]` packing | [nn](nn.md#spe_conv2d_expand_mmt4d_pack_weight) |
| `spe_conv2d_direct_pack_weight<T,nb,kb>` | `spekernel_ext` | explicit scalar instances; target verification separate | FP16 NB32/KB8; INT8 K1 NB16/KB8 and K3 NB32/KB16, grouped tap-preserving packing | [nn](nn.md#spe_conv2d_direct_pack_weight) |
| `spe_conv2d_mmt4d_pack_weight<T,nb,kb,perm_inner>` | `spekernel_ext` | explicit scalar instances; target execution verification separate | grouped OIHW to im2col RHS order; K1 NB16/KB8 and K3 NB32 tuples | [nn](nn.md#spe_conv2d_mmt4d_pack_weight) |

## 证据规则

条目的状态来自三类交叉核对：公共声明、具体实现和运行时注册/调度信息。
文档不展开这些信息的内部位置；如果当前构建与本文描述不一致，以当前注册
结果和实际 ABI 为准。

性能只允许记录有 benchmark 依据的数字，或者来自实现结构的定性结论，不能
凭经验补写吞吐量。调度说明必须同时考虑 dtype、模板参数、epilogue 和目标
架构，不能只根据函数名选择实现。

## 阅读顺序

1. 先在本索引中确认 kernel 家族、Scope、状态和架构范围。
2. 再阅读对应分类文档的完整条目，不要只复制调用片段。
3. 将 dtype、模板参数、epilogue 和架构作为一个整体匹配。
4. 看到 `unverified` 时，必须把“需要重新核对”写进使用建议。


### Default extended normalization

- [Normalization rows](normalization.md): public `spe_rms_norm_nc`,
  `spe_simplified_layer_norm_nc`, `spe_skip_simplified_layer_norm_nc`,
  `spe_instance_norm_nc` and `spe_group_norm_nc` scalar/RVV entries share typed
  row engines with `spe_layernorm_nc`. Compile-time policies retain floating
  dtype boundaries and versioned Group arithmetic; Default dispatch owns Q/DQ
  and row staging.
