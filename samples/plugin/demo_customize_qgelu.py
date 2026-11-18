#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Track 1 (custom operator) plugin demo.

Loads libcustom_plugin.so into the SpacemiT EP and runs test_files/ln_qgelu.onnx.
That model contains QuantizedGELU in the custom domain `spacemit.custom`:

    input -> LayerNormalization -> Q -> QuantizedGELU(spacemit.custom) -> DQ -> output

A Track 1 op lives in a custom domain, so two things are required:

  1. ORT side: register the op schema so ORT's graph validator accepts the
     `spacemit.custom` node. The plugin .so exports RegisterCustomOps, so we
     call SessionOptions.register_custom_ops_library(plugin).

  2. EP side: set SPACEMIT_EP_PLUGIN_LIB so the EP loads the plugin and
     registers the actual compute implementation.
"""

import argparse
import os

import numpy as np
import onnxruntime as ort

import onnxruntime_ep_spacemit

EP = onnxruntime_ep_spacemit.get_ep_name()
PLUGIN_KEY = "SPACEMIT_EP_PLUGIN_LIB"


def main():
    ap = argparse.ArgumentParser(description="Track 1 custom-operator plugin demo")
    ap.add_argument("--model", default="./ln_qgelu.onnx")
    ap.add_argument("--plugin", default="./libcustom_plugin.so")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for path in (args.model, args.plugin):
        if not os.path.exists(path):
            raise SystemExit(f"File not found: {path}")

    print(f"[track1] model={args.model}")
    print(f"[track1] plugin={args.plugin}")

    so = ort.SessionOptions()
    so.register_custom_ops_library(args.plugin)

    ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
    devices = [device for device in ort.get_ep_devices() if device.ep_name == EP]
    if not devices:
        raise RuntimeError(f"{EP} reported no usable device")
    so.add_provider_for_devices(devices[:1], {PLUGIN_KEY: args.plugin, "SPACEMIT_EP_IMPL_BACKEND": "default_legacy"})
    sess = ort.InferenceSession(args.model, sess_options=so)
    if EP not in sess.get_providers():
        raise RuntimeError(f"{EP} not active: {sess.get_providers()}")

    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((1, 128, 256)).astype(np.float32)
    out = sess.run(None, {"input": x})[0]

    print(
        f"[track1] output: shape={out.shape} dtype={out.dtype} "
        f"mean={out.mean():.6f} std={out.std():.6f} "
        f"min={out.min():.6f} max={out.max():.6f}"
    )

    ok = tuple(out.shape) == (1, 128, 256) and not np.isnan(out).any() and not np.isinf(out).any() and np.any(out != 0)
    print(f"[track1] {'PASS' if ok else 'FAIL'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
