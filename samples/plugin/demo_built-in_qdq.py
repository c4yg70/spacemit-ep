#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Track 2 (dispatch overlay) plugin demo.

Loads libcustom_plugin.so into the SpacemiT EP and runs test_files/qdq_blk.onnx.
That model is a QDQ pipeline over LayerNormalization + Gelu (both built-in op
types), so the plugin overlays replace the EP built-in compute only.
"""

import argparse
import os

import numpy as np
import onnxruntime as ort

import onnxruntime_ep_spacemit

EP = onnxruntime_ep_spacemit.get_ep_name()
PLUGIN_KEY = "SPACEMIT_EP_PLUGIN_LIB"


def cosine(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def run_spacemit(model, plugin, feeds):
    so = ort.SessionOptions()
    devices = [device for device in ort.get_ep_devices() if device.ep_name == EP]
    if not devices:
        raise RuntimeError(f"{EP} reported no usable device")
    so.add_provider_for_devices(devices[:1], {PLUGIN_KEY: plugin, "SPACEMIT_EP_IMPL_BACKEND": "default_legacy"})
    sess = ort.InferenceSession(model, sess_options=so)
    if EP not in sess.get_providers():
        raise RuntimeError(f"{EP} not active: {sess.get_providers()}")
    return sess.run(None, feeds)[0]


def run_cpu(model, feeds):
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def main():
    ap = argparse.ArgumentParser(description="Track 2 dispatch-overlay plugin demo")
    ap.add_argument("--model", default="./qdq_blk.onnx")
    ap.add_argument("--plugin", default="./libcustom_plugin.so")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.99)
    args = ap.parse_args()

    if not -1.0 <= args.threshold <= 1.0:
        ap.error("--threshold must be between -1.0 and 1.0")

    for path in (args.model, args.plugin):
        if not os.path.exists(path):
            raise SystemExit(f"File not found: {path}")

    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((1, 128, 256)).astype(np.float32)
    feeds = {"input": x}

    print(f"[track2] model={args.model}")
    print(f"[track2] plugin={args.plugin}")

    ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
    out = run_spacemit(args.model, args.plugin, feeds)
    print(f"[track2] SpacemiT EP output: shape={out.shape} dtype={out.dtype} mean={out.mean():.6f} std={out.std():.6f}")
    if np.isnan(out).any():
        raise RuntimeError("output contains NaN")

    ref = run_cpu(args.model, feeds)
    cos = cosine(out, ref)
    print(f"[track2] cosine(SpacemiT, CPU) = {cos:.6f}")

    ok = cos >= args.threshold
    print(f"[track2] {'PASS' if ok else 'FAIL'} (threshold={args.threshold})")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
