# Model benchmarks

Current backend selection uses provider option `SPACEMIT_EP_IMPL_BACKEND`.
Commands and removed environment switches recorded below are historical evidence
for those measurements. Historical DefaultImpl measurements refer to the
implementation now selected by `default_legacy`; use that value or `tile_compiler`
explicitly when reproducing those comparisons.
New comparisons use `default` and `tile_compiler` and record the selected
backend with each result.


This catalog records whole-model AOT coverage, reproducible artifacts and K3
DefaultImpl/EPC measurements. Compilation, execution, numerical validation and
performance are separate statuses. Publishing a bundle does not certify its
numerical accuracy. Only the exact model hash, precision and worker grid listed
here are covered. Bundles recorded for earlier formats require recompilation
with the current schema-version-1 compiler before loading them in the current
runtime.

## Unified classification layout: 2026-11-18

The five migrated model families use the [modelzoo layout](../modelzoo_management.md)
under `classification/{model_name}/{fp16|fp32|int8}/`. Each precision directory
contains its existing ONNX model, NPY cases, and `epc_model_k3_t1` and
`epc_model_k3_t4` bundles.

| Model | FP16 cases | FP32 cases | INT8 cases | K3 bundles |
| --- | ---: | ---: | ---: | --- |
| resnet50 | 5 | 5 | 12 | Reused the matching catalog bundles |
| resnet18 | 5 | 5 | 7 | Reused the matching catalog bundles |
| efficientnet_v1_b0 | 5 | 5 input-only | 7 | Newly compiled, write-only K3 run |
| efficientnet_v1_b1 | 5 | 5 input-only | 7 | Newly compiled, write-only K3 run |
| efficientnet_v2_s | 5 | 5 input-only | 2 | Newly compiled, write-only K3 run |

Existing FP16 and INT8 references were converted from TensorProto while
preserving tensor bytes. ResNet FP32 uses the hash-matched catalog's CPU
references. EfficientNet FP32 reuses matched FP16 input tensors. The new
layout keeps the source ONNX byte-for-byte and leaves prior measurement
identities intact. No numerical results or performance are claimed for this
migration.

The migration record and K3 write-only logs are under
`modelzoo/epc_models/_benchmarks/modelzoo-npy-20261118/`. The record gives each
source ONNX hash, input/output schema, source case and tensor hashes, bundle
paths and bundle checksum-list hashes.

## Classification case comparisons: 2026-11-18

All 85 cases now have a reference output. The 15 new references cover FP32
for the three EfficientNet models and use x86 ONNX Runtime 1.31.1
`CPUExecutionProvider`, with one intra-op and one inter-op thread. The 70
pre-existing references and all inputs retain their previous bytes.

The table shows passed cases over the number compared. FP32 uses
`atol=rtol=1e-4`, FP16 uses `atol=rtol=0.01`, and INT8 uses cosine
`>=0.999`. The x86 column uses `onnx_test_runner` with ONNX CPU. The K3
columns use the saved EfficientNet outputs from the published bundles and
fresh `epc_test_runner` runs with rebuilt ResNet bundles.

| Model | x86 ONNX CPU | K3 EPC t1 | K3 EPC t4 |
| --- | ---: | ---: | ---: |
| resnet50 | 20/22 | 18/22 | 18/22 |
| resnet18 | 17/17 | 17/17 | 17/17 |
| efficientnet_v1_b0 | 8/17 | 5/17 | 5/17 |
| efficientnet_v1_b1 | 6/17 | 5/17 | 5/17 |
| efficientnet_v2_s | 8/12 | 8/12 | 8/12 |

x86 passed 59/85 comparisons and K3 EPC passed 106/170. All 25 x86 FP32
comparisons and all 50 K3 FP32 comparisons passed. All cases were compared.

The 12 published ResNet bundles refer to kernel symbols removed by
`8de47605`, and current K3 loader attempts reported undefined symbols. The
table uses temporary bundles rebuilt from the same published ONNX models
with the current compiler. Their checksums, matching K3 runtime, logs, raw
outputs and reference provenance are recorded under
`modelzoo/epc_models/_benchmarks/modelzoo-numerical-20261118/`. The published
legacy bundles retain their original artifact identities.

## Full classification rollout: 2026-11-18

The classification inventory covers 37 model families and 94 standard
precision variants. The rollout converted or retained 211 existing cases and
prepared 218 more, for 429 NPY cases with complete references. New cases use
same-hash official inputs, shape- and dtype-compatible inputs from the same
model family, or deterministic static inputs. The last category covers 40
cases and is intended for tensor-level regression checks. x86 ONNX Runtime
1.31.1 CPU generated 220 missing output files. The ONNX files, existing
TensorProto data and existing NPY references retain their original hashes.

The canonical classification tree contains 426 NPY cases for 91 variants.
The original `emotion_lstm` and `emotion_lstm_ordinary` directories rejected
writes. Their three complete NPY variants are under `read-only-datasets/`
in the rollout evidence directory. The three separate ResNet50 batch exports
remain at their family root as specified in the [layout guide](../modelzoo_management.md).

| Precision | x86 ONNX CPU passed / compared | K3 EPC t1+t4 passed / compared |
| --- | ---: | ---: |
| FP32 | 146 / 146 | 194 / 210 |
| FP16 | 105 / 138 | 114 / 200 |
| INT8 | 101 / 144 | 106 / 218 |
| Dynamic quantization | 1 / 1 | 0 / 0 |
| Total | 353 / 429 | 414 / 628 |

FP32 uses `atol=rtol=1e-4`, FP16 uses `atol=rtol=0.01`, and quantized
floating outputs use cosine `>=0.999`. Integer outputs require exact equality.
The K3 results cover 67 variants and 134 t1/t4 bundles. The rollout published
104 new bundles, replaced 12 incompatible legacy ResNet bundles, and
retained the 18 matching EfficientNet bundles. The 12 replaced bundles are
archived with their original checksum lists.

Of 188 planned K3 bundles, 52 did not compile, including both DenseNet121
INT8 configurations that timed out. LightGlue FP16 compiled with reversed
input order relative to ONNX. Its two bundles are held in the evidence
directory because the shared case cannot be consumed in ONNX order.
A diagnostic rerun in bundle input order reached cosine 0.999996 and failed
the FP16 elementwise criterion for both worker counts. Those diagnostics are
outside the 628 shared-case comparisons. The two V100 FP32 exports declare
an output batch of 64, while their executed output batch is one. The
references retain the observed shape.

The source and tensor hashes, staged and published paths, compatibility
status, numeric reports, runtime artifacts, and raw outputs are archived in
`modelzoo/epc_models/_benchmarks/classification-modelzoo-20261118/`.

## Historical benchmark layout

Development-side root: `/share/nfs_share/modelzoo/epc_models`.
K3 root: `/mnt_ai_ws3/modelzoo/epc_models`.

```text
{model_name}/
  {fp16|fp32|q8}/
    1/                       # model.json, model.so, weights.safetensors, sources
    4/
    8/
    checker/
      case_0/input_0.npy
      case_0/output_0.npy     # independent CPU reference
      case_1/ ... case_4/
      official_reference/    # preserved original suite outputs
      provenance.json
      SHA256SUMS
_benchmarks/
  fccbb5b7-20261009/           # matching runtime, commands, logs, raw samples
```

Each bundle also contains `SHA256SUMS`. A directory's identity below is the
SHA256 of its `SHA256SUMS` bytes: lexicographically sorted relative file paths,
lines formatted as `<sha256><two spaces><relative path><LF>`, excluding
`SHA256SUMS` itself. Run `sha256sum -c SHA256SUMS` inside that directory to
verify its contents. Keep model files out of `checker/` and write checker
outputs elsewhere. Source ONNX files remain in their original model directories.

## ViT-B/16 INT8 acceptance and reference update: 2026-11-17

ViT-B/16 INT8 is accepted for the requested K3, eight-worker configuration using
the ImageNet 1K task-accuracy result and compatibility with the current `default`
PIR backend. This model-specific reference policy was explicitly approved;
other models and precisions retain their existing reference policies. It does
not assert equivalence to the previous ORT CPU references.

Source revision: `ea365247a0fdf34b554110be71ad428b5aa1a778`, EP `2.1.0-a0`,
official ORT `1.31.1`. The unchanged source model is
`classification/vit_b_16/int8/vit_b_16.q.onnx` under `/share/nfs_share/modelzoo`,
SHA256 `4cde1b1996138da68319a3256275b3236d1cb796906e50eed2d7ace10cd993c8`.
Its input is F32 `[1,3,224,224]` and output `1706` is F32 `[1,1000]`.

Both backends processed the same 1,000-image subset of the shared ImageNet Test
set: one image from each of 1,000 classes, selected at evenly spaced positions
in the sorted 5,000-image source. Preprocessing uses RGB, PIL bilinear resize
to short edge 256, center crop 224, and normalization
`(input - [123.675,116.28,103.53]) / [58.395,57.12,57.375]`.

| Backend | EP workers / contexts | Top-1 | Top-5 | Tool mean ms/image |
| --- | --- | ---: | ---: | ---: |
| TileCompiler, x86-cross-compiled RV64 EPC | 8 / 1 | 798/1000 (79.8%) | 945/1000 (94.5%) | 20.2989 |
| `default`, current PIR implementation | 8 / 1 | 798/1000 (79.8%) | 945/1000 (94.5%) | 33.8071 |

Both processes exited 0. These are diagnostic ImageNet-tool means, including
the respective EPC/ORT wrapper copies and allocations, excluding data loading
and session initialization. There was no separate warmup or repeated timing
cohort; these values are separate from the catalog's 300-call benchmark protocol.
Matching aggregate accuracy does not establish per-image or logit equivalence.
The ImageNet ONNX tool permits CPU fallback; that evaluation was not profiled.

The six existing `classification/vit_b_16/int8/test_case_*/output_0.pb` files now
contain outputs generated independently by `default` with eight EP workers,
ORT intra/inter-op threads 1 and one context. All six input TensorProto files
and the source ONNX are unchanged. Outputs retain name `1706`, F32 dtype and
shape `[1,1000]`. These six cases contain five distinct input payloads.
`reference_provenance.json` records the generator, runtime hashes, original/new
output identities, archive location and commands. The directory's sorted
`SHA256SUMS` identity is
`4605a81fc40220bc66928d04e07935334e71bb91db8f3eb0086685ac350606f5`.

Post-publication K3 checks passed:

- TileCompiler grid 8, using NPY data decoded from the published TensorProtos:
  `samples=6, compared=6, failed=0, unchecked=0`, cosine 1 and maximum absolute
  error 0 for every output. The outputs are also byte-identical to `default`.
- `onnx_test_runner` on the actual published modelzoo directory, `default`,
  eight EP workers, `session.disable_cpu_ep_fallback=1`, `atol=rtol=0`:
  6/6 succeeded, six completed runs, no failures or model errors, exit 0.

The prior modelzoo outputs and their unchanged model/inputs were archived before
replacement. Original reference generator details were not recorded in that
suite; the new provenance identifies `default` explicitly. Prior CPU comparison
failures remain historical evidence and were not relabeled as passes. This
reference update neither changes quantization arithmetic nor resolves the
separate HP block CPU-reference differences.

Durable evidence and recoverable previous/published payloads:
`/share/nfs_share/modelzoo/epc_models/_benchmarks/vitb16-default-reference-20261117-ea365247`.
It includes the exact RV64 bundle/runtime, ImageNet identities/logs, reference
generation and post-publication checks, and archived CPU-comparison evidence.
The final checks cover eight workers only; no new 1/4-worker validation or
FP16/FP32 reference replacement is claimed. No ViT bundle was published into the
catalog's model directory as part of this reference-only update.

## Current measurements: 2026-10-09

Implementation revision: `fccbb5b7477c326951bf0aa40cfee285dc01605f`, EP
`2.1.0-a0`, ORT `1.24.2+spacemit.a1`, RV64 GCC `14.3.0` from the SpacemiT
`v1.1.2` toolchain. Fresh host compiler and RV64 runtime builds were deployed;
each of the 27 bundles was independently compiled for `spacemit-k3` and its
1/4/8-worker grid. No compiler or kernel changes were made for this catalog.

| Model shard | K3 board | GP clock (CPU 0–7) | AI clock (CPU 8–15) |
| --- | --- | --- | --- |
| resnet50 | 10.3.91.175 | 2.2 GHz | 1.8 GHz |
| resnext50 | 10.3.91.175 | 2.2 GHz | 1.8 GHz |
| resnet18 | 10.3.91.178 | 1.8 GHz | 1.8 GHz |

Backends for a configuration run serially on the same board. Cross-model
absolute latency comparisons also include the GP-clock difference. Per-second
load/clock logs and sampled live-thread affinity are retained with the evidence.
An earlier ResNeXt50 shard on 10.3.91.179 overlapped a foreign Python compute
job. Its entire shard was excluded and preserved; ResNeXt50 was rerun on
10.3.91.175 with monitoring expanded to all sustained foreign CPU workloads.
ResNet50/ResNet18 logs were independently audited for the same omission.
The launcher uses `taskset -c 0-7`; the SPERT runtime places compute workers on
the AI cores. `SPERT_STACK_BYTES=131072`, `OMP_NUM_THREADS=1`.

Measurement protocol:

- One context, preallocated IO, identical `checker/case_0` input bytes; 10 warmups
  and 100 timed calls per process, three independent processes per backend and
  configuration. Backend order alternates by round. No timing samples discarded.
- DefaultImpl uses ORT `Session::Run`, EP workers 1/4/8, ORT intra/inter-op
  threads 1, and `SPACEMIT_EP_DISABLE_TILE_COMPILER=1` in both the process
  environment and provider options. Separate ORT profiles record partitioning.
- EPC uses standalone `RunContext::Run`; model loading, compilation, input
  preparation and output serialization are outside both timing boundaries.
  Each API's execution overhead is included.
- Tables report pooled median milliseconds over 300 calls and the latency ratio
  `Default / EPC`. Mean, linearly interpolated p90, per-round medians and raw
  samples are in `summary.json` / the process logs. Ratios have a hierarchical
  paired round/sample-ordinal bootstrap: 10,000 draws, seed 20261009, 95% intervals
  in `summary.json`. A ratio is diagnostic when numerical validation fails.
- Five distinct official-suite inputs per model/precision are used for checking.
  FP32 reuses the FP16 suite's input bytes because the FP32 suite lacks these
  cases and the exact IO contracts agree. CPU references are independently
  generated from each exact ONNX with x86 Python ORT `1.29.0`, intra/inter-op 1.
  Original suite outputs are retained separately and are not the primary oracle.
- Fixed criteria: FP32 `atol=rtol=1e-4`; FP16 `atol=rtol=0.01`; q8 cosine
  `>=0.999` (`--atol nan --rtol nan`). Outputs must be finite. Failures are
  preserved; references and tolerances are not changed to obtain a pass.
  These five cases do not establish ImageNet Top-1/Top-5 accuracy.

Complete evidence: `/share/nfs_share/modelzoo/epc_models/_benchmarks/fccbb5b7-20261009`.

Runtime/library identities are in `runtime-sha256.json`; compiler identities
and toolchain version are in `build-metadata.json`.

### Latency (ms)

`†` denotes a failed numerical check or observed initialization crash; the
recorded timings describe completed processes, not a validated model result.

#### fp16

| Model | Default 1 | EPC 1 | Ratio | Default 4 | EPC 4 | Ratio | Default 8 | EPC 8 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 | 37.290† | 33.659† | 1.11×† | 14.821† | 12.539† | 1.18×† | 11.304† | 9.069† | 1.25×† |
| resnext50 | 55.138† | 53.186† | 1.04×† | 41.294† | 19.887† | 2.08×† | 40.432† | 12.545† | 3.22×† |
| resnet18 | 19.663† | 18.039† | 1.09×† | 6.813† | 6.057† | 1.12×† | 4.224† | 4.007† | 1.05×† |

#### fp32

| Model | Default 1 | EPC 1 | Ratio | Default 4 | EPC 4 | Ratio | Default 8 | EPC 8 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 | 316.879 | 265.816 | 1.19× | 119.706 | 95.587 | 1.25× | 83.968 | 46.300 | 1.81× |
| resnext50 | 578.532 | 395.854 | 1.46× | 267.859 | 117.469 | 2.28× | 215.390 | 75.467 | 2.85× |
| resnet18 | 175.773 | 125.913 | 1.40× | 63.816 | 45.725 | 1.40× | 41.914 | 19.466 | 2.15× |

#### q8

| Model | Default 1 | EPC 1 | Ratio | Default 4 | EPC 4 | Ratio | Default 8 | EPC 8 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 | 20.892† | 20.053 | 1.04×† | 7.776† | 6.968 | 1.12×† | 5.472 | 4.538 | 1.21× |
| resnext50 | 45.750† | 47.250 | 0.97×† | 34.221 | 14.200 | 2.41× | 33.301† | 8.848 | 3.76×† |
| resnet18 | 8.036† | 7.485 | 1.07×† | 2.996† | 2.628 | 1.14×† | 2.142 | 1.710 | 1.25× |

### Numerical and runtime status

Each cell gives checker results for 1 / 4 / 8 workers (`P` = all five cases
pass, `F` = comparison failed, `S` = SIGSEGV). Compiler success is 27/27.
All 162 planned timing processes completed (16,200 timed calls); every saved
final timing output is finite. The 54 matrix checker attempts contain
30 passes, 14 numerical failures and 10 SIGSEGV exits. Initial diagnostics
and the excluded shard remain separate from these counts.

| Model | Precision | Default checker | EPC checker |
| --- | --- | --- | --- |
| resnet50 | fp16 | F / S / F | F / F / F |
| resnet50 | fp32 | P / P / P | P / P / P |
| resnet50 | q8 | S / S / P | P / P / P |
| resnext50 | fp16 | S / F / S | F / F / F |
| resnext50 | fp32 | P / P / P | P / P / P |
| resnext50 | q8 | S / P / S | P / P / P |
| resnet18 | fp16 | S / F / F | F / F / F |
| resnet18 | fp32 | P / P / P | P / P / P |
| resnet18 | q8 | S / S / P | P / P / P |

DefaultImpl FP16 and q8 initialization is unstable: the initial FP16 checker attempts for
all three models exited with SIGSEGV, and the complete matrix retained further
checker failures. GDB on ResNet50 reached
`SpineGemmDispatchMMT4D::Dispatch` → IME2 `spe_pack<2,2,32,8,false,false>`;
a tail-row `vle16.v` read from the scalar padding address crossed its storage
boundary. The fault identifies a Default packing contract hazard. Successful timing processes do not repair or dismiss
that defect. Original failures and GDB registers are in the evidence directory.

FP16 comparisons against the x86 CPU oracle fail the fixed elementwise policy.
The supplemental ResNet18 FP16 check using the board's C++ CPU backend also
fails 5/5 cases (cosine 0.999994–0.999995), while EPC has cosine
0.999993–0.999995. Architecture, ORT-version and arithmetic differences remain
unresolved; this observation is not proof that every EPC discrepancy is harmless.
The original references remain unchanged. See per-case checker logs and
`summary.json` for all models, maximum errors and nonfinite counts.

### Source models and hashes

All nine variants have FLOAT32 `input_0 [1,3,224,224]` and FLOAT32 `[1,1000]`
output. Output names are `495` (resnet50), `output` (resnext50), and `191`
(resnet18). Precision labels describe graph computation/weights, not IO.
`q8` selects the existing `.q.onnx` model without graph edits.

Paths below are relative to `/share/nfs_share/modelzoo/classification/`.

| Model path | ONNX SHA256 |
| --- | --- |
| `resnet50/resnet50.fp16.onnx` | `d6e8a02931d2439e7e30c58a1b183116908e0b0044fb519aae0d64d22709a4bd` |
| `resnet50/resnet50.onnx` | `7dbd8d7d2b555e3266d8395763294e19de8188ef7b191fb15ee844549d77ad52` |
| `resnet50/resnet50.q.onnx` | `0cf334440461f068a88d297596a3a871808d57fb8b3d5cbf2f19857b1bb34db6` |
| `resnext50/resnext50.fp16.onnx` | `d6247eb7ed5dff02f733d0f8930f32b5e1dd653f8ac3513026ae817e065e83d1` |
| `resnext50/resnext50.onnx` | `ea29cf65c032a8008bbfac8d859459c1f1301f26fbf7163177b48ad1d198dc35` |
| `resnext50/resnext50.q.onnx` | `2ab66ab3571609fca0dfe8d676b5cfa3490776fb6a724a32c3abb2ece0764776` |
| `resnet18/resnet18.fp16.onnx` | `708287662ff07b88feeed296fd2c8d0869161672cfb5c94567c892e56b987201` |
| `resnet18/resnet18.onnx` | `906462b0c50ea86941af0de89eff5b6de39273deda46dc9bba7c29bb4b5005d7` |
| `resnet18/resnet18.q.onnx` | `d89ec8681bde11ec74dca85bc00de37deeedd521f8d20bca476dd57d9b66902f` |

### Published artifact identities

Paths below are relative to `/share/nfs_share/modelzoo/epc_models/`. Every
listed checker has five cases and a provenance record. Bundle hashes cover
manifest, shared object, weights and retained generated sources.

| Directory | Directory SHA256 |
| --- | --- |
| `resnet50/fp16/1/` | `2fdce7470bed4662441c280d07c07c65e98e486035a2dd1ffbc22f68fa08c5f0` |
| `resnet50/fp16/4/` | `b10a91b25310b666ae709d622a5874e04c07a771ebecf09d3052e2b4e3338a1b` |
| `resnet50/fp16/8/` | `f1873c3220ad7dd631e0abc034bb02656e3547926c4d097d7f2e176901b921f2` |
| `resnet50/fp16/checker/` | `d8f2d13da71dab231dd6f2de219cde9a5150859a1fe8257d65eca4ef9bd243ba` |
| `resnet50/fp32/1/` | `9883eddc4905bb2123091497c8a9cc942cb29b824d561a5c89ab1edc364fd6f0` |
| `resnet50/fp32/4/` | `d0d668b0be86cde3c6174bca424e7497fa89eea2741c5c5c402ccba80236b3de` |
| `resnet50/fp32/8/` | `c7eacd7e1d860c12b5226fa1cb7dd55e87a0da3b2290196796154ed1b36dc937` |
| `resnet50/fp32/checker/` | `4fcf15a7ab4247ce2d9556be3891820f54f96e7d14d8e1919fb28f5361131daa` |
| `resnet50/q8/1/` | `7d34869b8fb2bbb437c14277421a2ac0753366630d84e1b4ff526dfa3ea729e6` |
| `resnet50/q8/4/` | `c3ce32c36df5a0415f0d3b358fa7886cf1b3f2a7dd88e5ab6343f5d2390adbe1` |
| `resnet50/q8/8/` | `6d07c3bbbe0105f9c314c20275262584c56ee8548852960970e127bfd9595001` |
| `resnet50/q8/checker/` | `55d4e433885da20fc02962c4c804f003d56ca3d6f219349e1830371acd377aa7` |
| `resnext50/fp16/1/` | `c17fd92bd164d365faf8e78ffc364ec7cc3c3ccd1ca76c7ceca44cda2d48406d` |
| `resnext50/fp16/4/` | `7bfed50b3aa341a1a97c935db8de3f61ec970b7f1c8eccd7d73b8f9e57ed14e4` |
| `resnext50/fp16/8/` | `a8304331818fc8c7ff41e6c71754161b3165e17f6005d03ef2d78f8b4da5c914` |
| `resnext50/fp16/checker/` | `524c21b7357b90e26dec48677e237d6a1314c5fd86e2fd3fa254d63e36cbd605` |
| `resnext50/fp32/1/` | `e22ce65a01236359fee2329d97bf52a1c57bc122e701b509e4df21a98ba8b40e` |
| `resnext50/fp32/4/` | `badc86066f65eb363cd721b56c7a4cf14236e51c40fb87f54a8cd2d26e08e417` |
| `resnext50/fp32/8/` | `8002eb6d4fc3d3159ccd3b3fb817d7c9a36d9c0d58f523ab73e699190bc98d79` |
| `resnext50/fp32/checker/` | `db46b718936ff7026fa2bf028726494827a988ae107e02597a25023015e25162` |
| `resnext50/q8/1/` | `79c837ecd3bef3786f70c9a71c376499b6ace2211a144813604910a4e3414ba4` |
| `resnext50/q8/4/` | `781700f018d7a9838a8fd24b76d10562e5a2a80462bbe1fa189853284f0ef1d5` |
| `resnext50/q8/8/` | `fda757540ed3884bf1c65e0424dfacd7bd12048963fd5cb9c2b6284d15bf512f` |
| `resnext50/q8/checker/` | `a676d69e9ae3a6d17cff22260a34018882722e9f2aebe5e0276676cf6957772e` |
| `resnet18/fp16/1/` | `7a15e2576c5f23865453160213a2743154876da273c3891dbc9146296efac2b0` |
| `resnet18/fp16/4/` | `55329857939bc0a36dffce4ea7e98f616fd1fffa104956bd59a407cf8133ff06` |
| `resnet18/fp16/8/` | `6bb17eb46a6de4353484aa985ae5be3cf8cb105cfe407c00884dff9fcde8f179` |
| `resnet18/fp16/checker/` | `54503211adafdd44f06385e697c803064475e5c9affd4ea3827c7ebf8230766a` |
| `resnet18/fp32/1/` | `58f08581dd9dedc1c5487f25f9c0505887b1a66a871134f2b9453e06ec092702` |
| `resnet18/fp32/4/` | `5fabf011e87cadf1162b6670dfed2881c307490da914385c037a2c6193000d24` |
| `resnet18/fp32/8/` | `5934020afc8b86e0973a0a4c4231bed4bbfb21c0de986d7c38c1bc36f75ec508` |
| `resnet18/fp32/checker/` | `e6901d9213570ba997bde7275ee85b148bcb22ab8b874bc50f28c1c58f7b3bdb` |
| `resnet18/q8/1/` | `e1c3be68a39334ab9ebac72504d757effd33da000f9c727f7e08a5c779c1280d` |
| `resnet18/q8/4/` | `745f6e7b974a325548dcb9cd4889119f81ecf889fd0fe112b294d7e7101533fc` |
| `resnet18/q8/8/` | `bb5117775bc646093f44837645b35a21c16a626a6f62564f05153a5a4a27b8b4` |
| `resnet18/q8/checker/` | `bab1fd98b579b01ab5d3853b8b0cf349d26d68b3013dc6653f306fe0f9c59190` |

### Reproduction

Build/deploy matching tools and libraries according to
[the AOT guide](spine_epc_runtime.md) and the build-verify skill. Verify the
catalog hashes before running. Example on K3 for ResNet50 FP32 / four workers:

```bash
CATALOG=/mnt_ai_ws3/modelzoo/epc_models
EVIDENCE="$CATALOG/_benchmarks/fccbb5b7-20261009"
MODEL=/mnt_ai_ws3/modelzoo/classification/resnet50/resnet50.onnx
BUNDLE="$CATALOG/resnet50/fp32/4"
CASES="$CATALOG/resnet50/fp32/checker"
export LD_LIBRARY_PATH="$EVIDENCE/runtime/bin"
export SPACEMIT_EP_DISABLE_TILE_COMPILER=1
export SPERT_STACK_BYTES=131072 OMP_NUM_THREADS=1

(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
(cd "$CASES" && sha256sum -c SHA256SUMS)
"$EVIDENCE/runtime/bin/epc_model_checker" --epc_model "$BUNDLE" \
  --dataset "$CASES" --context 1 --atol 0.0001 --rtol 0.0001
"$EVIDENCE/runtime/bin/epc_model_checker" --onnx_model "$MODEL" --spacemit \
  --dataset "$CASES" --context 1 -x 1 --atol 0.0001 --rtol 0.0001 \
  --attr 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_DISABLE_TILE_COMPILER|1'
```

For timing, convert `case_0/input_0.npy` to contiguous raw bytes without casting.
Set `INPUT_DIR` and `RESULT_DIR` to writable task directories, and repeat each
command in three independent processes with alternating backend order:

```bash
: "${INPUT_DIR:?Set the directory containing input_0.bin}"
: "${RESULT_DIR:?Set a writable result directory outside the dataset}"
mkdir -p "$RESULT_DIR/default" "$RESULT_DIR/epc"
taskset -c 0-7 "$EVIDENCE/runtime/bin/ort_perf" "$MODEL" default 4 \
  "$INPUT_DIR" "$RESULT_DIR/default/output" 100 10 0
taskset -c 0-7 "$EVIDENCE/runtime/bin/epc_perf" --model "$BUNDLE" \
  --contexts 1 --runs 100 --warmup 10 \
  --input "input_0=$INPUT_DIR/input_0.bin" --output-dir "$RESULT_DIR/epc"
```

The archived runner sources and build commands specify per-call sample capture;
`epc_model_runner` (formerly `epc_test_runner`) provides runtime-only execution. Verify an idle board
and matching clocks before each comparison and monitor for foreign workload.
Compilation on the host uses an output directory outside the checker dataset:

```bash
: "${HOST_BUILD:?Set the host build directory}"
: "${MODEL:?Set the host ONNX model path}"
: "${NEW_BUNDLE:?Set a new output directory}"
"$HOST_BUILD/tools/epc_cli/epc_cli" --model "$MODEL" \
  --output "$NEW_BUNDLE" --threads 4 --core-arch spacemit-k3 \
  --ccpkg-dir "$HOST_BUILD/ccpkg" --keep-source
```

## Other known AOT coverage

The first current-revision matrix above covers only the requested three model
families and three precisions. The following models have historical AOT
compilation/execution evidence and await the same current-revision 1/4/8-worker
checker and performance protocol. They are not claimed numerically validated
by this catalog, and their older bundles are not published as current bundles.

The 2026-09-24 report compared Default **2.0.7** with EPC **2.1.0**, using
synthetic input, one warmup, three process means and no numerical validation.
Its 38 compiled variants, exact model paths/hashes and historical 1/4/8 results
are retained in the evidence's `history-20260924/` (`models.json`, `report.md`,
`formal_results.json`). Do not merge those values into the current tables.

| Model | Historically compiled precision | Current catalog status |
| --- | --- | --- |
| arcface_mobilefacenet | q8 | Revalidation pending |
| efficientnet_v1_b0 | fp16, q8 | Revalidation pending |
| efficientnet_v1_b1 | fp16, q8 | Revalidation pending |
| efficientnet_v2_s | fp16, q8 | Revalidation pending |
| inception_v3 | fp16, q8 | Revalidation pending |
| lightglue | fp16 | Revalidation pending |
| mobilenet_v1 | fp16, q8 | Revalidation pending |
| mobilenet_v2 | fp16, q8 | Revalidation pending |
| mobilenet_v3_large | fp16 | Revalidation pending |
| mobilenet_v3_small | fp16 | Revalidation pending |
| squeezenet1.0 | fp16, q8 | Revalidation pending |
| vit_b_16 | fp16, q8 | INT8: eight-worker ImageNet 1K accepted; six default-reference cases pass (2026-11-17). FP16: revalidation pending |
| yolov5m | fp16, q8 | Revalidation pending |
| yolov5n | fp16, q8 | Revalidation pending |
| yolov5s | fp16, q8 | Revalidation pending |
| yolov8m | fp16, q8 | Revalidation pending |
| yolov8n | fp16, q8 | Revalidation pending |
| yolov8s | fp16, q8 | Revalidation pending |
| swin-tiny_16xb64_in1k | fp16 | Later AOT execution evidence; paired Default matrix pending |

LightGlue refers to `lightglue_for_superpoint_512_depth9_qkvsplit.fp16.onnx`;
ArcFace refers to `arcface_mobilefacenet_cut.q.onnx`. Their external model
identities are in the historical inventory. Swin Tiny has separate recent AOT
regression evidence, archived under `history-attention-20261009/`; it has no
current Default/EPC paired matrix here. Its source is
`/share/nfs_share/modelzoo/classification/swin-tiny_16xb64_in1k/swin-tiny_16xb64_in1k.fp16.onnx`,
SHA256 `1dc2a8e8e87e6d77cc3aa596af9292201b93eeab0182b868564c72bcc9187a8e`
(recorded in `swin-source-aot-summary.json`). Swin Small frontend support alone is
not evidence of AOT support. SqueezeNet 1.1 failed historical compilation and
is excluded from the AOT-supported inventory.

## Updating this catalog

Use the project [epc-model-maintenance skill](../../.agents/skills/epc-model-maintenance/SKILL.md)
for recurring benchmark, bundle and checker-case updates. It defines scope,
artifact identity, measurement validity and publication handling; the checker
skill remains authoritative for CLI and numerical semantics.

For a performance refresh, record exact source model paths/hashes, IO contracts
and independent checker provenance. Compile separate 1/4/8 bundles with the recorded
revision and preserve runtime hashes, board/clocks, commands, raw samples and
all failures. Publish complete directories only after checking transferred file
hashes. Keep validation failures visible beside timing results. Archive the
previous measurement and update its directory identities when replacing a
bundle or checker; never mix measurements from different artifact hashes.
