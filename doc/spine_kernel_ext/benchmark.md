# Spine Kernel Extension RVV Benchmarks

> **Deprecated kernels removed (2026-08-30).** The v1 dense-frame window
> kernels — `spe_conv2d_dw_nc`, `spe_pool2d_avg_nc`, `spe_pool2d_max_nc`, and
> the `spe_pool2d_{avg,max}_nc_common` runtime-shape variants — were deleted
> from the kernel library and the compiler ABI. The window operators now use
> only the v2 row-table kernels (`spe_conv2d_dw_nc`,
> `spe_pool2d_{avg,max}_nc`). The sections below are retained as a
> historical record of the removed kernels; their numbers no longer describe
> anything the compiler emits.

## RVV reduction matrix

Run the installed RVV benchmark on an idle device using the same test
executable for both core libraries. Check the library path with `ldd`.

```sh
spacemit_spekernel_ext_perf_test --benchmark_filter='rvv/reduction/' \
  --benchmark_min_time=0.008s --benchmark_out=reduce.json --benchmark_out_format=json
```

Each run covers 160 combinations. The 12 main paths are FP16, FP32 and
quantized INT8 Sum and Avg in NC and CN. Quantized Avg with floating output
adds four paths. Each path measures ten shapes, including one output, one
term, channel tails, a padded pitch and long rows. The `pad` argument is in
elements. Use the `kernel_ns` counter for time per call. A timed batch makes
1,000 calls on one worker with warm shared buffers. No staging or model
dispatch time is included.

On K3, five alternating runs per library compared the new RVV implementation
with `93fd9915` on the common ten-shape matrix above (all shapes fit the K1
shared arena). The table reports 100 times one minus the geometric mean of
the per-shape median time ratios, with equal weight for all ten shapes.

| Input → output | Avg NC | Avg CN | Sum NC | Sum CN |
| --- | ---: | ---: | ---: | ---: |
| FP16 → FP16 | 45.7% | 44.8% | 44.7% | 46.0% |
| FP32 → FP32 | 54.9% | 25.3% | 54.5% | 26.5% |
| INT8 → INT8 | 48.8% | 64.8% | 49.0% | 64.8% |
| INT8 → FP16 | 50.6% | 51.2% | — | — |
| INT8 → FP32 | 50.5% | 50.3% | — | — |

These are aggregate kernel results at 1.8 GHz on K3 A100 cores (a second K3
board agreed within 0.2 percentage points on all 16 paths). Short reductions
can still cost more: FP32 Avg NC with three terms and seven outputs took
about 4 ns more per call. On K1 (1.8 GHz X60 cores) with the same matrix,
aggregate latency fell by 14.2%–26.9% for FP16, 9.8%–17.5% for FP32, and
49.8%–68.1% for quantized INT8, with isolated per-shape regressions (notably
~20% on FP32 CN `n=784, c=32`).

## LayerNorm migration from spine-kernel (2026-09-20)

Direct kernel measurements on K3, pinned to CPU 3, userspace governor at
1.8 GHz. Before each run, short-interval `vmstat` samples showed 99-100% idle
CPU and no unrelated compute workload. The baseline is the extension RVV
LayerNorm from commit `64a7c23f`; the migrated implementation follows
spine-kernel commit `5ce9685179bc325595fd58266c26eee0b32dae00`.
Both kernels were freshly compiled with GCC 14.3.0, `-O3 -DNDEBUG`,
`-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`, and disabled
compiler auto-vectorization. They run in the same executable, using the same
buffers and alternating baseline/candidate measurement order.

Each case warms both kernels ten times. The call count doubles until a baseline
batch exceeds 15 ms, then each kernel runs seven timed batches at that call
count. Values below are median microseconds per call from the second complete
run; speedup ranges cover both complete runs. These are warm-buffer,
single-thread kernel timings, excluding framework launch, staging and models.
NC uses row stride `c*sizeof(T)` and channel stride `sizeof(T)`; CN uses row
stride `sizeof(T)` and channel stride `n*sizeof(T)` for both input and output.
Gamma and beta are present. Input element `i` is `((37*i)%101-50)/25`, gamma
channel `j` is `0.5+(j%7)*0.125`, beta is `(j%5-2)*0.125`, epsilon is `1e-5`.

| Type | n x c | Layout | Baseline us | Migrated us | Speedup across two runs |
|---|---|---|---:|---:|---:|
| FP32 | 197 x 768 | NC | 369.28 | 126.65 | 2.92-3.12x |
| FP16 | 197 x 768 | NC | 421.01 | 169.88 | 2.47-2.48x |
| FP32 | 197 x 768 | CN | 1389.06 | 899.57 | 1.53-1.54x |
| FP16 | 197 x 768 | CN | 1454.40 | 966.32 | 1.50-1.51x |
| FP32 | 4 x 4096 | CN | 66.74 | 38.96 | 1.71-1.74x |
| FP16 | 49 x 96 | CN | 22.19 | 22.36 | 0.992x |

The FP16 `49 x 96` CN case has a repeatable approximately 0.8% regression;
no shape-specific dispatch was added. Of the 28 dtype/layout/shape combinations
measured, the other 27 improved. Cases with n=1 have identical NC/CN physical
layouts; they are not independent layout evidence.

Correctness was checked before timing against the previous kernel for these
ordinary inputs. Separately, freshly built spine-kernel NC assembly and the
migrated kernel gave identical outputs in 88 cases per dtype: n=1/2/3/197,
c=2/13/31/32/33/127/128/129/768/1025/4096, beta absent/present. Six dedicated
unit tests pass on host Debug and K3 Release, including independent strides,
guards, exact aliasing and the new moment-variance precision contract.

This migration intentionally adopts `E[x^2]-mean^2`, including its cancellation
limitations; the former centered algorithm is not the numerical oracle for
large-mean inputs. See the [numerical contract](../okf-helper/references/nn.md#spe_layernorm_nc).
Validation covers the direct kernels; no full-model speedup or full EP build is
claimed.

## Signed depthwise requantization (2026-09-06)

K3 Release, one SPERT compute worker, fresh deployed binaries and no unrelated
compute workload. Both implementations use shared-memory input, packed NB32
weights, pad, channel scale, colsum, f32 bias and output. Each batch contains
1,000 calls; Google Benchmark repeats batches for at least 0.1 seconds and
reports three repetitions. Median `kernel_ns` is converted to microseconds.
This compares the RVV kernel with the existing scalar extension on the same
worker, excluding launch and staging; it is not an end-to-end model speedup.

Interior uses `oh=1,ow=16,cin=32`; edge uses `oh=1,ow=15,cin=31`, one null
row and one clipped column. Input zp is -17, output zp is 3, scale varies by
channel, bias is 0.5, and integer clip bounds are [-101,109]. The row-table
extent follows each geometry, including dilation. Correctness is verified
separately against scalar and an independent integer-dot/epilogue oracle.

```bash
./spacemit_spekernel_ext_perf_test --benchmark_filter=spe_dw_quantize \
  --benchmark_min_time=0.1s --benchmark_repetitions=3
```

| Geometry / boundary | Scalar us | RVV us | Speedup |
|---|---:|---:|---:|
| `k3s1d1/edge_true` | 82.399 | 2.101 | 39.21x |
| `k3s1d1/edge_false` | 90.988 | 2.360 | 38.55x |
| `k3s2d1/edge_true` | 83.356 | 2.153 | 38.72x |
| `k3s2d1/edge_false` | 91.644 | 2.515 | 36.43x |
| `k5s1d1/edge_true` | 171.379 | 4.204 | 40.76x |
| `k5s1d1/edge_false` | 188.484 | 4.818 | 39.12x |
| `k5s2d1/edge_true` | 173.750 | 4.185 | 41.52x |
| `k5s2d1/edge_false` | 191.213 | 4.897 | 39.05x |
| `k3s1d2/edge_true` | 82.802 | 2.328 | 35.57x |
| `k3s1d2/edge_false` | 90.973 | 2.804 | 32.44x |

## Signed pooling and packing (2026-09-06)

K3, Release build, one SPERT compute worker, with fresh binaries deployed and
no unrelated compute workload. Each batch runs 1,000 calls in shared memory;
Google Benchmark repeats batches for at least 0.1 seconds, with three repetitions.
The table reports median `kernel_ns` in microseconds. Baseline is the current
scalar extension on the same worker, including its prepared average parameters.
These are kernel timings, excluding launch, staging and end-to-end model costs.

```bash
./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='(spe_reduce_(max|avg_quantize)_nc|spe_pool_avg_quantize|spe_direct_pack|spe_im2col_.*i8)' \
  --benchmark_min_time=0.1s --benchmark_repetitions=3
```

Reduction uses `n=196,c=129`. Pooling uses i8 3x3/s1, NB128, `oh=1,ow=16,c=129`,
with include-pad and input/output zp -17/3. `edge_true` omits one row and clips
one column. Direct pack uses i8 M16K16, input 5x23x72, packed height 3 and two
M blocks, with top/left padding and K tails. Im2col uses the shapes selected
by `SpeIm2col2dNc`: 1x1 input 32x32x129; 3x3 and asymmetric windows 16x16x75;
5x5/s1 input 8x8x75; 5x5/s2 input 10x10x193; 7x7/s2 input 16x16x49.

| Kernel / case | Scalar us | RVV/IME2 us | Speedup |
|---|---:|---:|---:|
| `spe_reduce_max_nc/f32/n196_c129` | 149.322 | 4.765 | 31.34x |
| `spe_reduce_max_nc/f16/n196_c129` | 204.443 | 2.342 | 87.28x |
| `spe_reduce_max_nc/i8/n196_c129` | 226.175 | 2.760 | 81.95x |
| `spe_reduce_avg_quantize_nc/i8/n196_c129` | 163.194 | 6.390 | 25.54x |
| `spe_pool_avg_quantize/i8/edge_true/NONE` | 192.183 | 5.897 | 32.59x |
| `spe_pool_avg_quantize/i8/edge_true/MINMAXCLIP` | 197.000 | 5.968 | 33.01x |
| `spe_pool_avg_quantize/i8/edge_false/NONE` | 237.756 | 7.250 | 32.80x |
| `spe_pool_avg_quantize/i8/edge_false/MINMAXCLIP` | 241.675 | 7.318 | 33.03x |
| `spe_direct_pack/i8/m16k16` | 54.491 | 1.428 | 38.16x |
| `spe_im2col_1x1s1/i8` | 41.795 | 3.284 | 12.73x |
| `spe_im2col_1x1s2/i8` | 11.389 | 9.549 | 1.19x |
| `spe_im2col_3x3s1/i8` | 39.526 | 34.995 | 1.13x |
| `spe_im2col_3x3s2/i8` | 10.846 | 8.669 | 1.25x |
| `spe_im2col_5x5s1/i8` | 19.039 | 16.777 | 1.13x |
| `spe_im2col_5x5s2/i8` | 6.778 | 5.275 | 1.28x |
| `spe_im2col_7x7s2/i8` | 27.670 | 21.067 | 1.31x |
| `spe_im2col_1x3s1/i8` | 12.240 | 10.171 | 1.20x |
| `spe_im2col_3x1s1/i8` | 38.856 | 15.778 | 2.46x |
| `spe_im2col_1x7s1/i8` | 15.707 | 11.490 | 1.37x |
| `spe_im2col_7x1s1/i8` | 79.364 | 44.688 | 1.78x |

The byte im2col implementation combines contiguous window-row spans and padding
runs. Fully valid windows bypass boundary handling; 1x1/s1 copies whole output
rows, while single-column windows reuse adjacent vertical windows. These rules
replace per-tap byte copies that regressed several large windows in the first
measurement. All eleven registered geometries pass scalar cross-checks with
nonzero padding, channel tails, groups and custom row pitches.

The following sections describe earlier measurements and their own methods.

## Method

The measurements below were collected from Release commit
`835e53f74a53c6d72e8be25b33d32424c44352f6`. Each Google Benchmark iteration
creates one `stream.launch(spert::Grid{1})`, executes 100,000 RVV kernel calls in
the launch closure, and waits for `future.sync()`. The A100 worker starts its
timer immediately before the first kernel call and stops it immediately after
the last call. Google Benchmark uses this interval as manual time. Launch,
synchronization, arena allocation, and status reporting are excluded.

Every input, weight, bias, and output region is allocated directly from
`ctx->shared_buffer()` inside the launch closure. The benchmark does not
initialize buffers, copy data from or to DDR, read output, or validate output.
Correctness is covered separately by the scalar-versus-RVV unit tests.

`kernel_ns` is the worker-side measured interval divided by the number of inner
kernel calls. `GB/s` is logical working-set throughput: MV counts vector,
weight, bias, and output bytes; tile copy counts input and output bytes; im2col
counts the full input and output regions. It is not a hardware memory-bus
counter. MV `GFLOP/s` counts one multiply and one add per matrix element. There
is no performance pass threshold.

## Target

| Item | Value |
| --- | --- |
| Board | SpacemiT K3 |
| Kernel | Linux 6.18.3-generic, riscv64 |
| Measured core | A100 compute core, worker CPU 8 |
| RVV VLEN | 1,024 bits / 128 bytes on the launched A100 worker |
| Host core VLEN | 256 bits / 32 bytes on X100; not used by the kernel launch |
| Shared memory | 384 KiB / 393,216 bytes per worker |
| spert resources | 8 compute cores, core architecture ID `0xA064` |
| Compiler | GCC 14.3.0, `rv64gcv_zfh_zvfh` Release build |
| Google Benchmark | 1.8.5 |
| Run time | 2026-08-23T23:30:44+08:00 |

CPU frequency scaling was enabled during the run. Google Benchmark reported a
load average of 2.21, 2.64, and 2.88 at startup.

## Cases

All working-set sizes include the benchmark arena's worst-case initial
alignment padding and 64-byte alignment between regions.

| Kernel | Type | Shape | Working set |
| --- | --- | --- | ---: |
| `spe_mv` | F32 | K=259, M=256 | 262.1 KiB |
| `spe_mv` | F16 | K=259, M=256 | 131.1 KiB |
| `spe_tile_cpy_nc<2>` | F32 | 12x12x257 | 289.2 KiB |
| `spe_tile_cpy_nc<2>` | F16 | 16x16x257 | 257.1 KiB |
| `spe_im2col_2d_nc<1,1,2,2>` | F32 | 32x32x65 | 325.1 KiB |
| `spe_im2col_2d_nc<1,1,2,2>` | F16 | 32x32x129 | 322.6 KiB |
| `spe_im2col_2d_nc<3,3,2,2>` | F32 | 16x16x97 | 315.3 KiB |
| `spe_im2col_2d_nc<3,3,2,2>` | F16 | 16x16x193 | 313.7 KiB |
| `spe_im2col_2d_nc<3,3,1,1>` | F32 | 16x16x37 | 370.1 KiB |
| `spe_im2col_2d_nc<3,3,1,1>` | F16 | 16x16x75 | 375.1 KiB |

The odd K/channel dimensions exercise vector tails and do not assume a fixed
VLEN.

## Results

The table reports the median of five repetitions. CV is the coefficient of
variation of worker-side kernel time across those repetitions.

| Kernel | Type | Median `kernel_ns` | `GB/s` | `GFLOP/s` | Kernel-time CV |
| --- | --- | ---: | ---: | ---: | ---: |
| `spe_mv` | F32 | 35,138.3 | 7.636 | 3.774 | 0.003% |
| `spe_mv` | F16 | 37,054.6 | 3.620 | 3.579 | 0.003% |
| `spe_tile_cpy_nc<2>` | F32 | 8,981.8 | 32.963 | - | 0.013% |
| `spe_tile_cpy_nc<2>` | F16 | 8,534.1 | 30.837 | - | 0.010% |
| `spe_im2col_2d_nc<1,1,2,2>` | F32 | 8,613.7 | 38.636 | - | 0.008% |
| `spe_im2col_2d_nc<1,1,2,2>` | F16 | 8,617.3 | 38.323 | - | 0.012% |
| `spe_im2col_2d_nc<3,3,2,2>` | F32 | 12,775.8 | 25.268 | - | 0.044% |
| `spe_im2col_2d_nc<3,3,2,2>` | F16 | 12,828.6 | 25.034 | - | 0.084% |
| `spe_im2col_2d_nc<3,3,1,1>` | F32 | 34,721.1 | 10.912 | - | 0.007% |
| `spe_im2col_2d_nc<3,3,1,1>` | F16 | 34,768.6 | 11.044 | - | 0.013% |

## Interpretation

All ten worker-side measurements were stable across repetitions, with CV
between 0.003% and 0.084%. These numbers are absolute RVV measurements, not
scalar speedup claims, and they intentionally exclude runtime launch and
synchronization overhead.

For each channel chunk, 3x3s2 reads a 3x9 input window as 27 vectors and emits
four patches at width offsets 0, 2, 4, and 6. The 3x3s1 specialization reads
the same 27 vectors and emits seven patches at offsets 0 through 6. The stride
template selects m4 for s2 and m2 for s1 based on their measured store costs.
Compared with the same worker-side methodology before width reuse, the 3x3s2
F32 and F16 medians improved by approximately 1.1% and 1.6%.

All channel loops use dynamic `vsetvl` and have no fixed-VLEN branches. This
run exercises the 1,024-bit A100 configuration; it does not replace validation
on other hardware VLEN values.

## New RVV Specializations

### `spe_mv` epilogue and K-threshold update

`spe_mv` now exposes `spe_mv<T, 1, 1, EPILOGUE_TYPE_NONE|EPILOGUE_TYPE_MINMAXCLIP, false>(..., void *epilogue)`;
the bias remains the third pointer argument, and `epilogue` carries
`spe_epilogue_params_t<float>` only for min/max clipping. The RVV implementation
uses a small-K inline-assembly path for `K <= 2*V`, a four-vector path for
`K <= 4*V`, and a general 4/1-row intrinsic fallback. On the VLEN=1024 A100
worker, `V` is 32 for F32 and 64 for F16.

The correctness/performance validation was rerun on the K3 A100 worker on
2026-08-24 after the 8/4/1-row inline-assembly scheduler was added. Six RVV
MV tests passed, including F32 K=64/128/129, F16 K=128/256/257, M tails,
explicit min/max clipping, and null-epilogue output-type bounds. The benchmark
uses `M=256`, five repetitions, and reports the worker-side kernel interval.

| Kernel | Shape | Median `kernel_ns` | `GB/s` | `GFLOP/s` |
| --- | --- | ---: | ---: | ---: |
| `spe_mv` | F32 K=64, M=256 | 13,373.9 | 5.073 | 2.450 |
| `spe_mv` | F32 K=128, M=256 | 15,763.4 | 8.477 | 4.157 |
| `spe_mv` | F32 K=129, M=256 | 17,956.4 | 7.499 | 3.678 |
| `spe_mv` | F32 K=259, M=256 | 22,297.7 | 12.033 | 5.947 |
| `spe_mv` | F16 K=128, M=256 | 18,518.3 | 3.608 | 3.539 |
| `spe_mv` | F16 K=256, M=256 | 24,586.7 | 5.393 | 5.331 |
| `spe_mv` | F16 K=257, M=256 | 29,347.4 | 4.536 | 4.484 |
| `spe_mv` | F16 K=259, M=256 | 29,408.4 | 4.562 | 4.509 |

The K259 values are collected with the current ABI and the 8/4/1-row assembly
schedule. Relative to the earlier documented K259 measurements (F32 35,138.3
ns, F16 37,054.6 ns), the worker-side intervals decreased in this rerun.
CPU frequency scaling was enabled during the run.

The MV rerun command was:

```bash
LD_LIBRARY_PATH=/usr/lib ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='rvv/spe_mv/.*' \
  --benchmark_min_time=0.01s \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true
```

The following measurements were collected on the same SpacemiT K3 board and
worker configuration on 2026-08-24 between 11:56 and 12:01 +08:00. They cover the newly
optimized 7x7 stride-2 im2col and nb=32 pooling specializations. Each row is
the median of five repetitions; `kernel_ns` is the worker-side time for one
kernel call and `GB/s` uses the logical input-plus-output working set. CPU
frequency scaling was enabled.

| Kernel | Type | Shape | Median `kernel_ns` | `GB/s` | Kernel-time CV |
| --- | --- | --- | ---: | ---: | ---: |
| `spe_im2col_2d_nc<7,7,2,2>` | F32 | 16x16x25 -> 8x8x49x25 | 100,391 | 3.379 | 0.03% |
| `spe_im2col_2d_nc<7,7,2,2>` | F16 | 16x16x49 -> 8x8x49x49 | 102,126 | 3.255 | 0.05% |
| `spe_pool2d_avg_nc<32,3,3,1,1>` | F32 | 16x16x32 | 25,332 | 2.931 | 0.01% |
| `spe_pool2d_avg_nc<32,3,3,1,1>` | F16 | 16x16x32 | 29,573 | 1.255 | 0.01% |
| `spe_pool2d_max_nc<32,3,3,1,1>` | F32 | 16x16x32 | 6,216 | 11.943 | 0.01% |
| `spe_pool2d_max_nc<32,3,3,1,1>` | F16 | 16x16x32 | 9,553 | 3.886 | 0.03% |
| `spe_pool2d_max_nc<32,3,3,2,2>` | F32 | 16x16x32 | 6,190 | 27.810 | 0.01% |
| `spe_pool2d_max_nc<32,3,3,2,2>` | F16 | 16x16x32 | 11,467 | 7.507 | 0.01% |

The run used the installed worker runtime (`LD_LIBRARY_PATH=/usr/lib`) and
these commands:

```bash
LD_LIBRARY_PATH=/usr/lib ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='rvv/spe_im2col_7x7s2/f32' \
  --benchmark_min_time=0.01s \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true

LD_LIBRARY_PATH=/usr/lib ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='rvv/spe_im2col_7x7s2/f16' \
  --benchmark_min_time=0.01s \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true

LD_LIBRARY_PATH=/usr/lib ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='rvv/spe_pool2d.*' \
  --benchmark_min_time=0.005s \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true
```

The eight measurements were stable and did not show a performance anomaly
that justified another kernel iteration. QEMU correctness runs are reported
separately and are not hardware performance data.

## Requested RVV Specializations (2026-08-24)

These measurements cover the requested 12 im2col and 8 depthwise-convolution
specializations. They were collected on the same K3 board and worker runtime
as the preceding section. Each row is the median of three repetitions. The
benchmark still executes 100,000 kernel calls inside the worker-side timed
closure; the shorter repetition count keeps the 5x5 cases practical while
preserving the same measurement path.

| Kernel | Type | Shape | Median `kernel_ns` | `GB/s` | `GFLOP/s` |
| --- | --- | --- | ---: | ---: | ---: |
| `spe_im2col_2d_nc<1,7,1,1>` | F32 | 16x16x37 | 38,023.3 | 7.972 | - |
| `spe_im2col_2d_nc<1,7,1,1>` | F16 | 16x16x75 | 37,974.2 | 8.090 | - |
| `spe_im2col_2d_nc<7,1,1,1>` | F32 | 16x16x37 | 44,426.7 | 6.823 | - |
| `spe_im2col_2d_nc<7,1,1,1>` | F16 | 16x16x75 | 44,253.4 | 6.942 | - |
| `spe_im2col_2d_nc<1,3,1,1>` | F32 | 16x16x37 | 11,528.8 | 13.145 | - |
| `spe_im2col_2d_nc<1,3,1,1>` | F16 | 16x16x75 | 11,650.0 | 13.185 | - |
| `spe_im2col_2d_nc<3,1,1,1>` | F32 | 16x16x37 | 14,329.9 | 10.576 | - |
| `spe_im2col_2d_nc<3,1,1,1>` | F16 | 16x16x75 | 14,307.5 | 10.736 | - |
| `spe_im2col_2d_nc<5,5,2,2>` | F32 | 10x10x97 | 24,203.8 | 11.622 | - |
| `spe_im2col_2d_nc<5,5,2,2>` | F16 | 10x10x193 | 24,317.6 | 11.508 | - |
| `spe_im2col_2d_nc<5,5,1,1>` | F32 | 8x8x37 | 57,049.6 | 4.317 | - |
| `spe_im2col_2d_nc<5,5,1,1>` | F16 | 8x8x75 | 56,439.7 | 4.422 | - |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F32 | 16x16x32 | 10,842.2 | 6.965 | 13.600 |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F16 | 16x16x32 | 26,744.3 | 1.414 | 5.514 |
| `spe_conv2d_dw_nc<32,3,3,2,2>` | F32 | 16x16x32 | 12,151.8 | 14.273 | 12.135 |
| `spe_conv2d_dw_nc<32,3,3,2,2>` | F16 | 16x16x32 | 30,062.3 | 2.887 | 4.905 |
| `spe_conv2d_dw_nc<32,5,5,1,1>` | F32 | 8x8x32 | 7,370.6 | 4.064 | 13.893 |
| `spe_conv2d_dw_nc<32,5,5,1,1>` | F16 | 8x8x32 | 18,892.8 | 0.796 | 5.420 |
| `spe_conv2d_dw_nc<32,5,5,2,2>` | F32 | 8x8x32 | 7,832.6 | 7.370 | 13.074 |
| `spe_conv2d_dw_nc<32,5,5,2,2>` | F16 | 8x8x32 | 19,810.4 | 1.460 | 5.169 |

The new benchmark cases stayed within the 384 KiB worker shared-memory
budget. Raw JSON and console output are retained as
`.agents/test-artifacts/spine_kernel_ext_benchmark_new_20260824.json` and
`.agents/test-artifacts/benchmark_console_new_20260824.txt`; the regression
run for existing im2col and pool cases is retained alongside them.

## Depthwise RVV Scheduling Update (2026-08-25)

The eight `nb=32` F32/F16 3x3/5x5 stride-1/stride-2 depthwise instances now
process all 32 channels in one vector iteration on both supported vector
lengths. The VLEN=1024 schedule uses `e32,m1` for F32 and `e16,mf2` inputs
widening into `e32,m1` accumulators for F16, with eight output positions per
block. The VLEN=256 schedule uses `e32,m4` for F32 and `e16,m2` inputs widening
into `e32,m4` accumulators for F16, with two output positions per block. Four
VLEN=256 outputs caused whole-register spills with GCC, so the block helper is
kept out of line and the schedule is limited to two outputs. Smaller vector
lengths retain a dynamic channel-loop fallback.

The table compares Release builds from immediately before and after the
scheduling change on the K3 A100 worker. Each value is the median of seven
repetitions; baseline and optimized runs were adjacent, used the same matching
runtime, and had per-case worker-side kernel-time CV below 0.1%. CPU frequency
scaling was enabled. The benchmark executes 100,000 calls per repetition and
reports the worker-side interval divided by that call count.

| Kernel | Type | Shape | Baseline `kernel_ns` | Optimized `kernel_ns` | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F32 | 16x16x32 | 10,896.2 | 6,577.7 | 1.66x |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F16 | 16x16x32 | 27,379.6 | 9,193.8 | 2.98x |
| `spe_conv2d_dw_nc<32,3,3,2,2>` | F32 | 16x16x32 | 12,409.7 | 7,387.9 | 1.68x |
| `spe_conv2d_dw_nc<32,3,3,2,2>` | F16 | 16x16x32 | 30,487.4 | 9,718.5 | 3.14x |
| `spe_conv2d_dw_nc<32,5,5,1,1>` | F32 | 8x8x32 | 7,369.0 | 3,129.7 | 2.35x |
| `spe_conv2d_dw_nc<32,5,5,1,1>` | F16 | 8x8x32 | 18,948.4 | 4,836.7 | 3.92x |
| `spe_conv2d_dw_nc<32,5,5,2,2>` | F32 | 8x8x32 | 7,836.7 | 4,040.5 | 1.94x |
| `spe_conv2d_dw_nc<32,5,5,2,2>` | F16 | 8x8x32 | 19,986.2 | 5,795.7 | 3.45x |

The geometric-mean speedup is 2.52x and every instance improved. Correctness
passed all eight depthwise tests on QEMU with VLEN=256 and VLEN=1024 and on
the K3 A100 worker. The tests include 31- and 32-channel cases, odd and even
output widths, non-contiguous strides, bias and null bias, explicit clipping,
and a null epilogue. Release disassembly contains fused `vfmacc.vv` and
`vfwmacc.vv` accumulation, no separate `vfmul.vv`/`vfadd.vv` accumulation,
and no vector register spills.

The repeated depthwise benchmark command was:

```bash
LD_LIBRARY_PATH=. ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='rvv/spe_conv2d_dw_.*' \
  --benchmark_min_time=0.01s \
  --benchmark_repetitions=7 \
  --benchmark_report_aggregates_only=true \
  --benchmark_out=dwconv.json \
  --benchmark_out_format=json
```

## Explicit Padding ABI Validation (2026-08-24)

The weight-pack, direct-pack, specialized im2col, and common im2col kernels now
take a trailing `void *pad`. A null pointer preserves the historical zero-pad
behavior; codegen passes a typed zero value, while callers can provide any
dtype-compatible padding value. The redundant depthwise `ADD_BIAS` explicit
instances were removed; `ADD_BIAS_MINMAXCLIP` remains the supported fused
epilogue shape.

The RISC-V board run used the Release cross-build from commit `0d542c5f`.
All 22 RVV/scalar correctness tests passed, including four non-zero-pad tests
for mmt4d weight pack, direct weight pack, direct feature pack, and common
im2col. All five artifact-selection tests passed as well.

The following one-iteration smoke measurements were collected on the K3 A100
worker. They verify that the updated binaries execute on hardware; they are
not a replacement for the repeated measurements in the sections above.

| Kernel | Type | Shape | `kernel_ns` | `GB/s` | `GFLOP/s` |
| --- | --- | --- | ---: | ---: | ---: |
| `spe_im2col_2d_nc<7,7,2,2>` | F32 | 16x16x25 | 99,906 | 3.395 | - |
| `spe_im2col_2d_nc<7,7,2,2>` | F16 | 16x16x49 | 101,271 | 3.282 | - |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F32 | 16x16x32 | 10,850 | 6.960 | 13.590 |
| `spe_conv2d_dw_nc<32,3,3,1,1>` | F16 | 16x16x32 | 26,756 | 1.414 | 5.511 |
| `spe_pool2d_avg_nc<32,3,3,1,1>` | F32 | 16x16x32 | 26,983 | 2.751 | - |
| `spe_pool2d_avg_nc<32,3,3,1,1>` | F16 | 16x16x32 | 43,353 | 0.856 | - |

The deployment directory and binaries were temporary board artifacts and are
not part of the repository.

## IME2 Matrix-Engine MV (2026-08-27)

The fp16 `spe_mv` now has an `ime2` artifact (`spekernel_ext::ime2::spe_mv`)
selected ahead of the rvv artifact on vlen-1024 cores with the IME2 bit
(vector_info 128). The kernel walks K in 64-element chunks and processes rows
in groups of eight: one `vle16.v` loads the shared vector chunk (A operand)
and eight `vle16.v` load the per-row weight chunks (B operand), each feeding
one `vfwmadot` into that row's fp32 accumulator pair. Because
`vfwmadot vd, vs1, vs2` computes `C[i][j] += sum_k vs1[i][k]*vs2[j][k]` with
C row-major across the register pair, the chunk dot product lands on the
diagonal of C (lanes 9*i of the pair), and the row output is a lane-0
slide-add tree over the diagonal (a 4-lane slide aligns the odd register's
diagonal onto the even register's, then 9/18-lane slide-adds fold all eight
products into lane 0). K tails load zero-padded operands; M tails use a
single-row variant; cores with VLEN < 1024 fall back to a widening-FMA loop.

Instruction costs measured on the same worker before writing the kernel
(isolated dependent chains, ns per op): `vfwmadot` 0.50, `vfwmacc`
e16m1->e32m2 4.00, `vpack.vv` 2.51, `vle16.v` m1 streaming 4.38,
`vfredusum` e32m1 15.02 (latency; the reduction is serialised when chained
through a shared destination), `vrgather.vv` 32.01, `vslidedown.vi` e32m1
5.00, `vfadd.vv`/`vxor.vv` e32m1 1.11. Two hardware quirks drove the final
schedule: a group-lmul self-xor (`vxor.vv v8, v8, v8` at m8/m2) raises an
illegal instruction on the A100 (accumulators are zeroed with per-register
m1 self-xors), and a vfredusum-based epilogue serialises on the reduction
unit, costing more than the entire K loop; the slide-add epilogue replaced
it after a measured 4-8 us regression.

The measurements below were taken on an idle SpacemiT K3 board. Each value is the
median of seven repetitions of the same worker-side methodology as the
earlier MV rerun. The rvv rows are the unchanged widening-FMA kernels; the
ime2 rows are the matrix-engine kernel dispatched for fp16.

| Kernel | Shape | rvv `kernel_ns` | ime2 `kernel_ns` | Speedup |
| --- | --- | ---: | ---: | ---: |
| `spe_mv` | F16 K=64, M=256 | - | 11,518.6 | - |
| `spe_mv` | F16 K=128, M=256 | 18,514.6 | 13,559.5 | 1.37x |
| `spe_mv` | F16 K=256, M=256 | 24,585.2 | 17,619.3 | 1.40x |
| `spe_mv` | F16 K=257, M=256 | 29,340.4 | 21,218.5 | 1.38x |
| `spe_mv` | F16 K=259, M=256 | 29,404.4 | 21,228.5 | 1.39x |

F32 dispatch is unchanged (the fp32 `vfmadot` mnemonic is rejected by the
toolchain), so the rvv F32 rows serve as controls; their medians reproduced
the earlier documented values within noise. The remaining ime2 cost is
roughly one third weight streaming (K-proportional) and two thirds the
fixed per-group cost (accumulator zeroing, the three-slide-per-row diagonal
reduction, and the bias/convert store tail), which bounds further gains at
this M without a cheaper lane-shift primitive. Raw JSON is retained as
`.agents/test-artifacts/spine_kernel_ext_mv_ime2_20260827.json`.

Correctness: the seven-case MV unit test (now including the
`F16Ime2CoversRowGroupsAndChunkTails` case spanning two row groups and
K=64/65/192/259 chunk tails) passed on QEMU at VLEN=1024 (matrix-engine
path), QEMU at VLEN=256 (fallback path), and the K3 A100 worker.

The rerun command was:

```bash
LD_LIBRARY_PATH=/tmp:/usr/lib ./spacemit_spekernel_ext_perf_test \
  --benchmark_filter='spe_mv' \
  --benchmark_min_time=0.01s \
  --benchmark_repetitions=7 \
  --benchmark_report_aggregates_only=true \
  --benchmark_out=mv_bench_final.json \
  --benchmark_out_format=json
```

## IME2 Packed-Layout MV (2026-08-27)

The ime2 `spe_mv` template is now parameterised by the weight layout:
`spe_mv<T, nb, kb, epilogue_type, perm_inner>`, with explicit `perm_inner=false`
for IME2. `nb=kb=1` keeps the row-major [m][k]
weights of the kernel above; `nb=32, kb=8` consumes mmt4d-style packed
weights `[nc][kc][32][8]` (nc = ceil(m/32), kc = ceil(k/8), both tails
zero-padded by the packer). `SelectSpeMvNs` selects this layout for IME2
with `perm_inner=false`; specialization prepares matching weights and codegen
emits the explicit layout parameter. The measurements below exercise the 32/8
instantiations directly through the unit test and benchmark.

Design: one m1 load of the packed block is an 8x8 [row][k] tile, which is
exactly the vfwmadot B operand for eight output rows, so the broadcast
vector needs no repacking at all — only A row 0 carries the 8-element
segment (loaded with vl=8 under tail-undisturbed; the stale rows 1..7 are
never consumed). Lane 0..7 of each accumulator pair's even register is then
a group of eight finished outputs, eliminating the diagonal-extraction
epilogue entirely. Each 32-row block runs four vfwmadots per k block; the
tail is one vectorised bias+clip+narrow+store pass per block.

Two integration hazards found while validating, both worth remembering:
mixing a raw inline-asm block (which leaves e32 m1 vl=8 in the CSR) with
RVV intrinsics desyncs GCC 14.3's lazy vsetvli tracking and silently
miscompiles the following loads (the intrinsic tail therefore lives in a
noinline function); and the assembler rejects non-zero immediate offsets on
vector loads/stores, so block stores walk a pointer instead.

Same board and methodology as above; medians of seven repetitions. The
packed kernel reaches ~27 GB/s of weight streaming, i.e. it is bandwidth
bound (128 KiB of weights at K=256 in 4.87 us), so further compute-side
tuning has nothing left to win at this shape.

| Kernel | Shape | rvv `kernel_ns` | ime2 1/1 `kernel_ns` | ime2 packed `kernel_ns` | packed vs rvv | packed vs 1/1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `spe_mv` | F16 K=64, M=256 | - | 11,517.2 | 1,589.7 | - | 7.25x |
| `spe_mv` | F16 K=128, M=256 | 18,516.6 | 13,559.3 | 2,716.7 | 6.82x | 4.99x |
| `spe_mv` | F16 K=256, M=256 | 24,587.1 | 17,617.9 | 4,869.8 | 5.05x | 3.62x |
| `spe_mv` | F16 K=257, M=256 | 29,347.3 | 21,219.3 | 5,137.9 | 5.71x | 4.13x |
| `spe_mv` | F16 K=259, M=256 | 29,408.6 | 21,228.8 | 5,137.4 | 5.72x | 4.13x |

Correctness: the packed test case (row blocks with m=32/33/40/17, k tails
64/65/256/259, bias and clip) passes on QEMU at VLEN=1024 (matrix-engine
path), QEMU at VLEN=256 (scalar packed fallback), and the K3 A100 worker.
Raw JSON is retained as
`.agents/test-artifacts/spine_kernel_ext_mv_packed_20260827.json`.

## Resize2d RVV (2026-08-28)

`spe_resize2d_{linear,nearest}_nc` on the dominant real-world shapes: 2x
integer upsample (nearest runs asymmetric+floor, linear runs half_pixel),
0.5 downsample, and a 3x upsample (generic coordinate path). Each case also
runs the legacy spine-kernel `spe_resize_{nearest,linear}_nc` (its 2x
specialization uses hand-written asm fan-out) on the same shape as the
baseline. `GB/s` counts input + output bytes.

Optimization path (three measured rounds on the same shapes):

1. Exact-rational coordinate steppers (add/carry instead of a per-pixel
   hardware division) + wider blend vectors: linear −27%, nearest −3.5% —
   the division was NOT the bottleneck.
2. Input-driven fan-out for asymmetric+floor integer upsample (`o = s*i` on
   both axes: `src = dst/s` exactly, one load serves all s*s stores; edge
   blocks clip against the output block window): nearest up2 instruction
   count dropped 4x (qemu test time 2456→536 ms) but device time only
   −2.5% — the loop was memory-op bound, not instruction bound.
3. **LMUL finding**: on the A100 a vector instruction's cost tracks the
   LMUL, not the active `vl` — an m8 load of a 64-channel block pays the
   full m8 price. Switching the channel move from m8 to m2 (a 64-lane f32
   block fills m2 exactly) halved every nearest case; restructuring the
   fan-out with the channel chunk outermost (one `vle` serving s*s `vse`)
   then reached the write-bandwidth limit.

| Kernel | Shape | Baseline | Final | vs baseline | Legacy kernel | vs legacy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `spe_resize2d_nearest_nc` F32 | up2 16x16x64→32x32x64 | 38,083.5 | 8,107.7 | 4.70x | 11,899.0 | 1.47x |
| `spe_resize2d_nearest_nc` F16 | up2 16x16x128→32x32x128 | 38,085.2 | 8,187.4 | 4.65x | 260,218.0 | 31.79x |
| `spe_resize2d_nearest_nc` I8 | up2 16x16x256→32x32x256 | 38,055.2 | 8,182.4 | 4.65x | 11,901.5 | 1.45x |
| `spe_resize2d_nearest_nc` F32 | down0.5 32x32x64→16x16x64 | 9,871.6 | 4,919.6 | 2.01x | 101,085.0 | 20.55x |
| `spe_resize2d_nearest_nc` F16 | down0.5 32x32x128→16x16x128 | 9,869.0 | 5,027.1 | 1.96x | — | — |
| `spe_resize2d_nearest_nc` F16 | up3 8x8x128→24x24x128 | 22,330.3 | 10,962.7 | 2.04x | — | — |
| `spe_resize2d_linear_nc` F32 | up2 16x16x64→32x32x64 | 69,263.0 | 43,034.5 | 1.61x | 182,822.0 | 4.25x |
| `spe_resize2d_linear_nc` F16 | up2 16x16x128→32x32x128 | 98,343.3 | 65,311.5 | 1.51x | 365,646.0 | 5.60x |
| `spe_resize2d_linear_nc` F32 | down0.5 32x32x64→16x16x64 | 17,713.0 | 12,898.1 | 1.37x | 46,549.2 | 3.61x |
| `spe_resize2d_linear_nc` F16 | down0.5 32x32x128→16x16x128 | 24,984.4 | 20,118.9 | 1.24x | — | — |

(`kernel_ns` medians of five repetitions; the up3 case rides the s=3
fan-out. `GB/s` at the final numbers: nearest up2 40.0–40.4, nearest down0.5
65.2–66.6 — the up2 number exceeds the tile-copy ceiling because three
quarters of the working set is write-only and reads are 1:4 with writes.)

The nearest up2 shapes are at the write-bandwidth limit (256 KiB of stores
in ~8.1 µs ≈ 31.6 GB/s of stores, matching `spe_tile_cpy_nc`'s combined
33 GB/s). The legacy F16 nearest number is its per-channel scalar 2x path.
Linear remains ~3–4x above the memory floor (4 loads + 4 `vfmacc` per
output pixel); a 2x2-block formulation that shares the horizontal lerps
across output-row pairs is the identified follow-up.

## v2 Row-Table Window Kernels (2026-08-28)

`spe_conv2d_dw_nc` / `spe_pool2d_avg_nc` / `spe_pool2d_max_nc` (3x3
stride 1, whole-tile oh=16 call) split by what the KERNEL branches on —
interior (every tap of every output position valid) vs edge (null rows +
clipped W range at the image top-left corner) — times dtype and channel tail
(cin 32 full / 5 tail). The row table makes staging invisible at the kernel
boundary (a DDR-frame, DDR-line-buffer, and TCM-direct call is the same table
of row pointers), so the staging-side cost of the DDR paths is the separate
`spe_tile_cpy_nc` benchmark; the oh=1 line-buffer call shape is measured to
expose the per-call overhead the ABI adds today.

Optimization path (two measured rounds on the same shapes): the first RVV
form ran the edge path through a resolved tap array (dependent load chain:
stack `taps[t]` -> stack `w_offs[t]` -> data) and the pool interior without
load sharing — max f32 interior was 8.38 us vs the v1 kernel's 5.76. Replacing
the tap array with arithmetic kwi ranges (`TapLower`, khi unrolled, direct
addressing) took the edge cases down 14–40%, and adding the v1 pair-merge to
the pool interiors (union column loads shared across adjacent output columns
when `sw % dw == 0`) brought interior to v1 parity.

| Kernel | dtype | interior | edge | v1 whole-tile |
| --- | --- | ---: | ---: | ---: |
| `spe_pool2d_max_nc` | F32 full | 5,672 | 19,430 | 5,760 |
| `spe_pool2d_max_nc` | F16 full | 8,698 | 19,444 | 8,894 |
| `spe_pool2d_max_nc` | F32 tail5 | 9,540 | 20,642 | — |
| `spe_pool2d_max_nc` | F16 tail5 | 9,577 | 20,547 | — |
| `spe_pool2d_avg_nc` | F32 full | 24,582 | 40,780 | 24,382 |
| `spe_pool2d_avg_nc` | F16 full | 39,497 | 54,902 | 42,453 |
| `spe_pool2d_avg_nc` | F32 tail5 | 19,499 | 35,365 | — |
| `spe_pool2d_avg_nc` | F16 tail5 | 29,977 | 46,008 | — |
| `spe_conv2d_dw_nc` | F32 full | 6,188 | 25,768 | 6,036 |
| `spe_conv2d_dw_nc` | F16 full | 8,577 | 29,493 | 8,294 |
| `spe_conv2d_dw_nc` | F32 tail5 | 9,674 | 35,949 | — |
| `spe_conv2d_dw_nc` | F16 tail5 | 10,407 | 39,691 | — |

(`kernel_ns` on board 179, single repetition per case, `--benchmark_min_time=1x`;
interior F16 avg is 7% FASTER than v1 — the v1 kernel divides by a hardcoded
9.0f per pair while v2 shares one `vfdiv` per output column pair. The v1
whole-tile numbers come from the existing `spe_pool2d_*` / `spe_conv2d_dw_nc`
benchmarks on the same run.)

The oh=1 call shape (one output row per call — what the line-buffer lowering
emits today) costs 1,301 ns (max F32) / 1,724 ns (dw F32) per call for 16
output columns: 16 such calls cover the tile in ~20.8/27.6 us, 3.7x/4.5x the
whole-tile call. The ABI itself supports multi-row calls (`oh > 1` is pinned
by the row-table unit test for the future prefetch/multi-row shapes); the
multi-row call shape is the identified follow-up on the lowering side.

Edge remains 2.5–4x interior: the boundary window runs runtime-bounded kwi
loops (no full unroll, no cross-output load sharing) and pays the tap-validity
arithmetic per output position. Only boundary tiles hit it, and v1 had no edge
path at all — it computed padding zeros as data (avg divisor and dwconv FMA
included them), which is the semantic bug the v2 ABI fixes.

## Reproduction

Configure and build the isolated target:

```bash
cmake -S . -B build/rv64/Release \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/linux_riscv64.toolchain.cmake \
  -DSPACEMIT_EP_BUILD_TESTS=ON \
  -DSPACEMIT_EP_BUILD_BENCHMARKS=ON
cmake --build build/rv64/Release \
  --target spacemit_spekernel_ext_perf_test -j20
```

Deploy the executable and the matching `libspert.so.1`, then run:

```bash
LD_LIBRARY_PATH=. ./spacemit_spekernel_ext_perf_test \
  --benchmark_min_time=0.2s \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true \
  --benchmark_out=spine_kernel_ext_benchmark.json \
  --benchmark_out_format=json
```

## Runtime-geometry im2col: patch extraction vs the rest (2026-09-20)

`spe_im2col_2d_nc_common` is the lowering fallback for dilated convolutions and
for geometries outside the fixed-template inventory. Its rvv body picks one of
two orders from the runtime geometry, and the two point in opposite directions;
this section is the evidence behind the artifact selector riding rvv anyway.

**Patch extraction** (kernel == stride, unit dilation, no padding, single group,
tile inside the plane) is the case with structure to exploit: the windows tile
the input, so the kernel walks the SOURCE sequentially -- one tap row after
another, the source pointer advancing one `kw*group_channels` run per step --
instead of revisiting `kh` strided rows for every output pixel.

**Everything else** (dilation, overlapping windows, padding, split channel views)
has nothing to restructure and degenerates into per-run copies.

K3 #178, Release, one SPERT compute worker, idle board (no unrelated compute),
`--benchmark_min_time=0.3s --benchmark_repetitions=3`, aggregate mean `kernel_ns`
converted to microseconds. Scalar/rvv pairs were measured back-to-back inside one
process. Input side fixed at 64 pixels with ~32 bytes per pixel, so every row
below moves 262144 B per call and the K sweep isolates the tap-row length
(`K * 32` bytes): the three dtypes are directly comparable.

```bash
./spacemit_spekernel_ext_perf_test --benchmark_filter='spe_im2col' \
  --benchmark_min_time=0.3s --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true
```

Patch extraction (`spe_im2col_patch_*`), scalar -> rvv:

| K == S | f32 us | f16 us | i8 us |
|---|---:|---:|---:|
| 4 | 54.865 -> 37.399 (**1.47x**) | 57.188 -> 37.400 (**1.53x**) | 60.553 -> 37.388 (**1.62x**) |
| 8 | 26.667 -> 17.849 (**1.49x**) | 27.313 -> 17.848 (**1.53x**) | 28.570 -> 17.844 (**1.60x**) |
| 16 | 12.290 -> 8.057 (**1.53x**) | 12.947 -> 8.056 (**1.61x**) | 13.488 -> 8.056 (**1.67x**) |
| 32 | 4.756 -> 2.849 (**1.67x**) | 5.077 -> 2.849 (**1.78x**) | 5.335 -> 2.844 (**1.88x**) |

The margin grows with K because the runs get longer: at K=32 a 1024-byte run is
exactly one e8m8 vector op, so the loop is as close to a pure copy as the layout
allows. At K=4 the same bytes arrive as 128-byte runs eight times as often, and
per-run loop overhead dominates -- which is also why the win shrinks there.

The rest of the geometry space (`spe_im2col_common_*`), where rvv trails:

| Geometry | Scalar us | RVV us | Scalar / RVV |
|---|---:|---:|---:|
| `3x3s1d2/i8` (dilated taps, per-tap gather) | 99.400 | 109.328 | 0.909 |
| `2x2s1/f32` (dense, coalesced) | 2781.848 | 2823.343 | 0.983 |
| `3x3s1dw2/f16` (dilated columns) | 9968.420 | 11086.0 | 0.899 |
| `3x3s1_split/i8` (gc=64) | 101.151 | 110.624 | 0.914 |
| `3x3s1_split4/i8` (gc=4) | 103.996 | 113.737 | 0.915 |

Two choices were measured rather than assumed here. The interior coalesced runs
go through the inline `CopyChannels` loop (one e8m8/e32m8 op per run at
VLEN=1024) and not through `spekernel::rvv::spe_memcpy`: the latter's small-size
path drops to an m2 tail loop (256 B per iteration), which cost 14% on the dense
f32 case (0.858 vs 0.983) and ~1% on the others. And the per-tap geometries stay
8-10% behind the reference, whose per-run libc `memcpy` is a hair better tuned
than a vector loop with the same trip count.

The artifact selector is dtype-keyed and cannot split by geometry, so riding rvv
is one net call: models dominated by `K == S` stems gain 1.5-1.9x on those
operators, models that only run dilated convolutions trail by ~10%. Re-measure
before changing it -- `SpineKernelArtifactsTest.CommonIm2colResolvesToRvvWhereCarried`
is the tripwire.

## ConvTranspose floating kernels

`spacemit_spekernel_ext_convtranspose_perf_test` measures the shipped scalar and
RVV exports independently. Each case checks its output against the scalar
reference before entering the timed loop. Names identify architecture, stage,
geometry, dtype and channel count. Col2im includes full-tap and streamed-tap
forms for K2S2/K3S3/K4S4/K8S8/K1X4S1X1/K1X8S1X8, FP32/FP16, C=3/64. Weight
packing is measured separately for the same geometry matrix. Nine-argument
byte-memref public `spekernel::spe_pack` (8x8) LHS packing and extension
finalization are separate stages.
Matrix compute uses public kernels and is covered by the TileCompiler operator
benchmark; this extension executable has no private matrix stage. Col2im timing
excludes accumulator clearing; the timed loop intentionally repeats legal
partial additions. Benchmarks run on one caller thread and allocate outside
the measured kernel loop.

```bash
<build-dir>/test/benchmark/spine_kernel_ext/spacemit_spekernel_ext_convtranspose_perf_test \
  --benchmark_filter='ConvTranspose/(Col2imFull|Col2imStream|WeightPack)/K2S2/FP16/C64$' \
  --benchmark_min_time=0.1s --benchmark_out=<run-dir>/convtranspose-kernels.json \
  --benchmark_out_format=json
```

Run every geometry/dtype case on a freshly deployed, otherwise idle K3. Record
board, actual worker VLEN, compiler/build, selected symbols and absolute stage latency,
then compute scalar/RVV ratios. QEMU validates execution only; its timings must
not be reported as K3 performance. No hardware speedup is claimed here before
those measurements. See the [ABI contract](../okf-helper/references/convtranspose.md).

Direct invocation on a K3 Linux X100 CPU measures VLEN256 kernels. A100
TileCompiler execution uses SPERT compute workers with VLEN1024. Record the
worker's vlenb CSR when attributing lower-pipeline cost; do not compare an
X100 direct-kernel timing with an A100 full-operator timing as equivalent
stages. IME2 pack/matrix measurements must execute in an A100 worker with
valid full-row padding and neutral NONE epilogue storage.
