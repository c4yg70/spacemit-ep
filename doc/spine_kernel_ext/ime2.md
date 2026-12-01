# IME2 extension kernels

`spe_conv2d_direct_pack<T,MB,KB>` exports FP16 M16K8 and INT8 M16K16 on
IME2 VLENB128. Both use typed IME2 `spe_pack_v2` and `spe_pack_slide_v2` for
readable image rows. RVV fill handles fully padded rows and leading full M
blocks. All three calls consume the same scalar padding value, including M/K
tails. See the [direct feature pack contract](../okf-helper/references/nn.md#spe_conv2d_direct_pack).

`spe_mv<T,nb,kb,epilogue_type,perm_inner>` exposes FP16 NONE/MINMAXCLIP
specializations with `perm_inner=false`: `(nb,kb)=(1,1)` for row-major or
`(32,8)` for packed `[nc,kc,nb,kb]`. Runtime arguments and arithmetic are unchanged.
The four-argument template has been removed; callers must pass `false` explicitly.
See [OKF MV](../okf-helper/references/nn.md#spe_mv) for the layout contract.
