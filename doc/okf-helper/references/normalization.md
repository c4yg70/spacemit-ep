# Typed normalization rows

## Status, scope and architecture

- Status: `experimental` until integrated hardware verification completes.
- Scope: `spekernel_ext`; semantic category: normalization.
- Arch: `scalar` and `rvv`, with runtime vector length and FP32 accumulation.
- Each normalization family retains its own public entry point. The six floating
  families, including LayerNorm, share `scalar/spe_norm_nc.cc` and
  `rvv/spe_norm_nc.cc`. Template specializations in `spe_kernel_ext_common_inner.h`
  retain each family's statistics and narrowing boundaries. Architecture-local
  row engines share address handling, reduction traversal and affine stores.
  No runtime normalization mode or quantization wrapper is part of these
  floating kernel contracts. LayerNorm retains its separate existing quantized
  entry point for TileCompiler callers.
- `SelectSpeRmsNormNcNs`, `SelectSpeSimplifiedLayerNormNcNs` and
  `SelectSpeSkipSimplifiedLayerNormNcNs` select the input/output dtype pair.
  `SelectSpeInstanceNormNcNs` and `SelectSpeGroupNormNcNs` select one dtype.
  Native selection respects the compiled architecture inventory; scalar is the
  implementation on targets without RVV. Group precision is a template choice.

## Templates and API

`InT` and `OutT` independently support `float` and `_spe_fp16_` for RMS,
SimplifiedLayerNorm and SkipSimplifiedLayerNorm. InstanceNorm and GroupNorm
support `T=float` and `T=_spe_fp16_`. Both values of `input_precision` have
explicit GroupNorm instances. Affine data has output dtype (`OutT` or `T`).

```cpp
template <typename InT, typename OutT>
void spe_rms_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);

template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    float* inverse, int64_t n, int64_t c, float epsilon);

template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* skip, void* pre_bias,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    void* residual, float* mean, float* inverse,
    int64_t n, int64_t c, float epsilon);

template <typename T>
void spe_instance_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* beta,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);

template <typename T, bool input_precision>
void spe_group_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* beta,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);
```

## Layout and ownership

The following contracts apply to the five APIs listed above. LayerNorm retains
its existing positive `n`/`c` preconditions and ABI workspace argument; see
[the LayerNorm contract](nn.md#spe_layernorm_nc).

- Continuity: `strided` activation rows with independent input/output pitches.
  All activation offsets and row/channel strides are **bytes**, positive and
  aligned to their element type. Rows contain `c` elements; `n` is the number
  of independent normalization regions. Empty geometry touches no memory.
- Gamma is required and contains `c` contiguous values shared across rows.
  Instance/Group beta has the same layout and may be null. Dispatch expands
  broadcast affine parameters before calling a kernel.
- Skip's optional skip/residual contain `n*c` contiguous `InT` values;
  optional pre-bias contains `c` contiguous `InT` values. These tensors do not
  inherit the input/output row or channel pitches.
- Simplified's optional inverse and Skip's optional mean/inverse each contain
  `n` FP32 values. Skip mean is zero, since its statistics use RMS. Every
  optional output can be omitted independently. RMS, Instance and Group
  expose only Y and accept no optional statistics or residual pointers.
- No kernel requires workspace, padding, retained state or an epilogue object.
  Exact input/output alias is supported only when dtype and views agree.
  Mixed-dtype alias, partial overlap, overlapping rows, output-to-output alias,
  and output aliasing gamma/beta/skip/pre-bias are unsupported.

## Reference arithmetic

- **RMSNorm:** FP32 `inverse = 1 / sqrt(mean(x*x) + epsilon)`, then
  `OutT(InT(x*inverse) * gamma)`. Normalized values narrow to the input type
  before affine, even when output is FP32.
- **SimplifiedLayerNorm:** the same RMS inverse, then `OutT(x*inverse*gamma)`
  with FP32 intermediates. Optional inverse stores the FP32 statistic.
- **SkipSimplifiedLayerNorm:** form `v = x + skip + pre_bias` in FP32; compute
  its RMS inverse and `OutT(v*inverse*gamma)` without an intermediate input
  cast. Optional residual stores `InT(v)` without changing statistics or Y.
- **InstanceNorm:** compute FP32 mean, then a second pass over
  `(x-mean)*(x-mean)` for variance. Compute FP32 normalization and affine,
  narrowing only on the final `T` output store.
- **GroupNorm, `input_precision=false` (opset 21):** FP32 raw moments
  `mean(x*x)-mean(x)*mean(x)`, FP32 epsilon addition and square root; normalize
  by division, then cast normalized values and affine products to `T` before
  beta addition and final `T` store.
- **GroupNorm, `input_precision=true` (opset 18/20):** retain raw moments but
  round each function tensor to `T`: mean, elementwise squares, mean square,
  square mean, variance, epsilon, stabilized variance, square root, centered
  values, division result and affine product. Accumulation remains FP32.

LayerNorm shares the typed row policy while retaining its existing public ABI,
FP32 FMA moments, double variance arithmetic for `c > 1`, and scalar FP32
`c == 1` behavior. Its RVV specialization keeps paired rows and shared affine
loads. See [the LayerNorm contract](nn.md#spe_layernorm_nc).

RMS and Simplified share the RMS statistics loop. Skip adds its FP32 residual
load policy to that loop. Group computes sum and square sum in one input pass
without changing the accumulation order or introducing fused RVV squares;
Instance retains its required second centered-variance pass.

RVV reduction order can differ from scalar without changing these dtype
boundaries. Raw moments retain their cancellation behavior; GroupNorm does not
silently switch to InstanceNorm's centered variance or clamp negative variance.

## Dispatch and quantization boundary

The Default norm dispatch template selects its floating kernel, Q/DQ kernels
and affine casts once through per-family policies. Quantized execution uses externally planned per-worker buffers for
`I8 -> FP16 -> normalization -> FP16 -> I8`; independent skip encoding and
output-Q division precision remain dispatch responsibilities. The floating
normalization kernels accept no quantization scales, zero points or arithmetic
enums and make no Q/DQ calls. The five APIs above have no scratch argument;
LayerNorm retains its existing unused workspace argument.

Default passes real input/output NC pitches for representable suffix rows,
batching only consecutive rows with invariant affine and legal ancillary output
storage. Runtime affine staging/casting is reused within broadcast-derived runs;
its payload is refreshed on every Run. Skip batching additionally requires its
separate dense skip/residual contract. Nonrepresentable rows retain planned
staging/scattering. Spatial execution uses the additive entries below. These
entries do not add a TileCompiler lowerer or emitted CodeGen declaration.

## Compact-affine spatial entries

Status: `experimental`; scalar/RVV, F32/F16. Existing NC signatures and their
region-length affine contract are unchanged. New named entries are:

```cpp
template <typename T>
void spe_batch_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    const float* alpha, const float* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels);

template <typename T>
void spe_instance_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    void* gamma, void* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels, float epsilon, void* workspace);

template <typename T, bool input_precision, bool group_affine>
void spe_group_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    void* gamma, void* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels, int64_t groups,
    float epsilon, void* workspace);
```

The logical matrix is `[S,C]`, with address `base+offset+s*spatial_stride+
c*channel_stride`; every offset and pitch is **bytes**, while extents count
elements. Pitches are positive, element-aligned, and input/output are independent.
The caller proves nonoverlap of matrix elements and accessible storage. The
implementation checks geometry, alignment and representable signed address spans.
Empty S/C touches no buffers. Nonempty calls require valid gamma, X/Y, finite
nonnegative epsilon, and `C%G==0` for Group. Beta is optional.

BatchNorm applies precomputed compact FP32 channel coefficients `y(s,c) =
T(alpha[c] * float(x(s,c)) + beta[c])` with `SelectSpeBatchNormSpatialNs`,
requiring no workspace and supporting exact same-view X/Y alias. Instance
normalizes S positions independently for each channel and indexes compact
gamma/beta by C. Group normalizes all S*C/G values of one complete group;
`group_affine=true` indexes a compact G-vector, otherwise a compact C-vector.
`input_precision` retains the exact existing Group version policy independently
of affine indexing. No affine vector is expanded over S.

The authoritative checked `SpatialNormWorkspaceElements(C)` returns `2*C` FP32
elements, including a checked byte conversion bound. Each nonempty call requires
that much float-aligned disjoint scratch, even if its selected traversal uses
less. Worker pools must separately multiply their checked per-call capacity by
prepared workers. No kernel allocates, retains state, pads operands or invokes
Q/DQ. Exact same-type/same-view X/Y alias is supported; partial overlap and output
aliasing affine/scratch are unsupported.

RVV Instance traverses NHWC channels as independent vector lanes, with separate
mean, centered-square and apply sweeps. Compact statistics occupy scratch;
scalar policy finalization retains the same mean/reciprocal-sqrt formula. For
spatial-contiguous NCHW it vectors over S within a channel. Group accumulates
complete groups across every channel/VL block before finalizing statistics; it
keeps raw moments, division and each input-type round point. All traversals share
the existing private numeric policies and affine/output helpers. Layout-dependent
FP32 reduction order can differ from the NC or scalar traversal and requires
numerical tolerance validation; this does not relax the explicit narrowing
boundaries or permit fused squares, variance clamps or reciprocal substitution.

Default proves constant spatial pitch separately for X and Y by coalescing all
non-unit spatial axes. Batch pitch stays separate. It partitions N*G independent
regions, coalescing owned complete groups within a batch; there are no interworker
barriers. Calls are clipped to planned per-worker channel capacity, including
when execution uses fewer than the prepared workers. Noncoalescible ND views
retain activation gather/scatter, followed by the same spatial entry on a compact
local matrix with compact affine. Quantized paths also use that local F16 matrix,
with compact runtime affine cast once per worker Run; selected DQ/Q stay in the
Default dispatch. Small N*G limits parallelism to independent region ownership.

## Example

```cpp
// One contiguous FP16 RMS row with FP32 affine/output.
mlir::speir::spekernel_ext::scalar::spe_rms_norm_nc<_spe_fp16_, float>(
    x, 0, c * sizeof(_spe_fp16_), sizeof(_spe_fp16_), gamma,
    y, 0, c * sizeof(float), sizeof(float), 1, c, 1e-5f);
```

`x`, `gamma` and `y` must point to `c` values in their declared element types.
The corresponding mixed-type selector chooses scalar or RVV from the target
and registered input/output types.

## Evidence and performance

Public declarations, typed scalar/RVV implementations and artifact retention
lists describe the same instances. `NormalizationNc.*` directly
exercises the five entries, mixed precision, offsets/pitches, optional output
holes, centered variance and version-specific Group rounding. Operator tests
cover Q/DQ encodings and the imported ONNX contracts. Hardware verification is
reported separately; compilation alone is not a device pass. RVV vectorizes
channel statistics and affine; no throughput claim is implied.
