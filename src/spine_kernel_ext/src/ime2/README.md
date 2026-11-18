# IME2 extension kernels

`spe_conv2d_direct_pack<T,MB,KB>` exports FP16 M16K8 and int8 M16K16.
Both reuse public IME2 pack/pack_slide for valid image rows and RVV fill for
invalid rows. The scalar padding value is expanded to a full channel row
before calling the public pack kernels, including M/K tails.

See [OKF direct feature pack](../../../../doc/okf-helper/references/nn.md#spe_conv2d_direct_pack)
for the layout and padding contract. The RVV copy unit test compares both
IME2 types against scalar on a SPERT compute worker.

`spe_mv<T,nb,kb,epilogue_type,perm_inner>` exposes FP16 NONE/MINMAXCLIP
specializations with `perm_inner=false`: `(nb,kb)=(1,1)` for row-major or
`(32,8)` for packed `[nc,kc,nb,kb]`. Runtime arguments and arithmetic are unchanged.
The four-argument template has been removed; callers must pass `false` explicitly.
See [OKF MV](../../../../doc/okf-helper/references/nn.md#spe_mv) for the layout contract.
