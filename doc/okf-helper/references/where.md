# Where block kernel

## spe_where_1d

| Field | Value |
| --- | --- |
| Status | `stable` explicit instances |
| Scope | `spekernel_ext` |
| Semantic class | Pointwise selection |
| Evidence | Public declarations, scalar and RVV instances, and artifact selection agree |

### Architecture

`SelectSpeWhere1dNs` returns the RVV namespace when the architecture supports
RVV and the target package advertises its capability. Otherwise it returns
the scalar namespace. Scalar and RVV instantiate `ElementBytes` of 1, 2, 4,
and 8. The selector rejects other widths.

### Interface

```cpp
namespace mlir::speir::spekernel_ext::scalar {
template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void * x,
                  const void * y,
                  void * output,
                  int64_t count,
                  bool condition_broadcast,
                  bool x_broadcast,
                  bool y_broadcast);
}
```

The RVV namespace exposes the same declaration. Every pointer denotes the
logical start of its block. `count` is the number of output elements.
`condition` contains one byte per element. A nonzero byte selects `x`, and a
zero byte selects `y`. The kernel copies the selected element's bit pattern.

The output is contiguous. Each input is independently contiguous or broadcast.
A true broadcast flag selects element zero throughout the block, giving stride
zero in that input's elements. A false flag gives stride one. The caller supplies
valid spans, keeps `count * ElementBytes` representable as `int64_t`, and aligns
both data inputs and the output to `ElementBytes`. Nonpositive counts may use
null pointers.

Output and input may alias at identical element positions with the same width.
Input elements that broadcast over a larger output require disjoint output
storage. The caller owns any partition into disjoint output ranges. The kernel
uses no scratch space.

### Reference semantics

```text
for i in [0, count):
    if condition[0 if condition_broadcast else i] != 0:
        output[i] = copy_bytes(x[0 if x_broadcast else i], ElementBytes)
    else:
        output[i] = copy_bytes(y[0 if y_broadcast else i], ElementBytes)
```

### Example

With a byte mask and a broadcast 16-bit `x` over a contiguous 16-bit `y`, the
scalar instance selects each of `count` output elements as follows.

```cpp
mlir::speir::spekernel_ext::scalar::spe_where_1d<2>(
    mask, x, y, output, count, false, true, false);
```

### Performance notes

A broadcast condition selects one input for the entire block. The kernel copies
the selected contiguous input in bulk or fills the block with one selected value.
For varying conditions, RVV selects per lane and stores each output vector once.
Default derives compatible contiguous blocks from tensor pitches and broadcast
geometry before calling the kernel.
