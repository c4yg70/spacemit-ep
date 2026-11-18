# Gather stripe kernel

## spe_gather

- Status: `stable` explicit instances; x86 scalar semantics verified, hardware execution is separate.
- Scope: `spekernel_ext`.
- Semantic class: layout / indexed copy.
- Evidence: public declaration, eight scalar and eight RVV instantiations and artifact selection agree.

### Arch

`mlir::speir::spekernel_ext::rvv` is selected when the requested architecture
supports RVV and the target package advertises RVV capability; otherwise
`mlir::speir::spekernel_ext::scalar` is selected. Target capabilities may describe
a cross-EPC package independently of the compiler host. RVV source compilation
and symbol retention remain gated by the native build's RVV enablement.
The selector rejects unsupported element widths and index types before dispatch.

### Template

- `element_bytes`: 1, 2, 4 or 8, describing opaque storage elements. No floating
  arithmetic, conversion or NaN canonicalization occurs.
- `Index`: `int32_t` or `int64_t`. All eight width/index combinations are instantiated in both namespaces.

### API

```cpp
// The same declaration is available in spekernel_ext::rvv.
namespace mlir::speir::spekernel_ext::scalar {
template <size_t element_bytes, typename Index>
void spe_gather(const void* data, const void* indices, void* output,
                int64_t axis_extent, int64_t axis_stride,
                int64_t data_step, int64_t index_step,
                int64_t output_step, int64_t count);
}
```

The three pointers already denote the logical origins for this output stripe.
`data` has coordinate zero on the gathered axis; all other coordinates have been
applied by the caller. No pointer offset is added implicitly.

- `axis_extent` is the full gathered-axis length.
- `axis_stride`, `data_step`, and `output_step` use **data elements** of
  `element_bytes` bytes. `index_step` uses **Index elements** of `sizeof(Index)` bytes.
- `data_step` advances the source's retained coordinates for each output lane;
  `index_step` advances the index coordinates. Either or both read steps may be zero.
- `output_step` advances the output lane. It must be nonzero when `count > 1`.
- Continuity: `strided`, including negative strides and broadcast read strides.
  The caller must adjust logical-zero pointers for reverse views and prove every
  reachable span is inside its allocation. The kernel does not receive allocation sizes.
- Alignment: byte alignment suffices for all pointers. Index loads use `memcpy`,
  including unaligned INT64 index storage. Data copies use `memcpy` in scalar
  and the byte-oriented `spekernel::rvv::spe_memcpy` in RVV.
- Alias: the output write span must be disjoint from both input read spans. The
  two read-only inputs may overlap. Separate concurrent callers must have disjoint
  output elements. In-place Gather is not supported.
- Arithmetic: the caller proves all lane/stride products, summed element offsets,
  and byte offsets are representable as signed int64 and valid pointer offsets.
  This includes intermediate products even if their mathematical sum cancels.
- No scratch, padding, epilogue, allocation, worker parameter or internal threading.

### Reference semantics

```text
reject count < 0
if count == 0: return without dereferencing any pointer
reject axis_extent <= 0 or (count > 1 and output_step == 0)
for t in [0, count):
    index = unaligned_load<Index>(indices + t * index_step * sizeof(Index))
    reject index < -axis_extent or index >= axis_extent
    if index < 0: index += axis_extent
    memcpy(output + t * output_step * element_bytes,
           data + (t * data_step + index * axis_stride) * element_bytes,
           element_bytes)
```

Geometry rejection throws `std::invalid_argument`. Invalid index throws
`std::out_of_range` before forming its data address. Validation never negates the
index, so `INT64_MIN` is safely rejected. An exception on a later lane may follow
writes from preceding valid lanes: this is an execution failure, not an atomic update.
A zero-count call permits null pointers and ignores the other geometry values.

### Example

```cpp
int32_t data[] = {10, 11, 12, 20, 21, 22};
int64_t index = -1;
int32_t output[3];
mlir::speir::spekernel_ext::scalar::spe_gather<4, int64_t>(
    data, &index, output, 2, 3, 1, 0, 1, 3);
// output = {20, 21, 22}
```

A caller may split these three retained-axis elements into independent stripes,
even though the index tensor contains only one element. It adjusts `data` and
`output` to each stripe's start and passes that stripe's `count`; it never adds a
second partition inside the kernel. General ND Gather is represented by outer
coordinate loops and these stripes, without a fixed-rank tensor descriptor.

### Performance notes and pitfalls

Both implementations keep `count` as an element count. If `index_step == 0`,
`data_step == 1`, and `output_step == 1`, a checked index selects a contiguous
stripe: one chunk contains all `count` elements. Otherwise each chunk contains
one element. The count loop validates and normalizes the index for each chunk,
then copies `chunk_elements * element_bytes` bytes; RVV calls
`spekernel::rvv::spe_memcpy` inside this loop. Unaligned byte storage remains
supported. A contiguous byte count exceeding signed int64 is rejected before
multiplication or pointer dereference. Signed/noncontiguous strides and varying
indices retain the per-element fallback. Kernel coalescing requires the same
non-aliasing contract as the reference semantics.
No vector speedup or throughput number is claimed without hardware measurement.

Do not pass byte strides, assume dense source storage, narrow normalized INT64
indices to INT32, or use the number of indices as the available output work.
Bounds checks on index values cannot validate a wrong pointer/span supplied by
the caller. Frontend ONNX admission may be narrower than this public kernel ABI.
