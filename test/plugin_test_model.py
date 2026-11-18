#!/usr/bin/env python3
"""Generate the ONNX test models for plugin-system validation.

Two models, both with input shape [1, 128, 256]:

  qdq_blk.onnx   QDQ block exercising the Track 2 dispatch overlays (LayerNorm,
                 Gelu) inside a quantize/dequantize pipeline with a residual Add:

      input ─▶ Q ─▶ DQ ─┬─▶ LayerNormalization ─▶ Q ─▶ DQ ─▶ Gelu ─▶ Q ─▶ DQ ─▶ Add ─▶ Q ─▶ output
                        └────────────────────── skip ───────────────────────────▶┘

                 The Add's second operand is the DQ-after-input tensor (a skip
                 connection bypassing the LayerNorm/Gelu branch).

  ln_qgelu.onnx  LayerNorm feeding the Track 1 custom QuantizedGELU op:

      input ─▶ LayerNormalization ─▶ Q ─▶ QuantizedGELU(spacemit.custom) ─▶ DQ ─▶ output

Usage:
  python3 plugin_test_model.py [out_dir]      # default out_dir: test_files
"""

import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

# Common input shape for both models.
B, S, D = 1, 128, 256
SHAPE = [B, S, D]


# ── helpers ────────────────────────────────────────────────────────────────

def f32(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def const_f32(name, shape, val=1.0):
    data = np.full(shape, val, dtype=np.float32)
    return helper.make_tensor(name, TensorProto.FLOAT, shape, data.flatten().tolist())


def const_i8(name, shape, val=0):
    data = np.full(shape, val, dtype=np.int8)
    return helper.make_tensor(name, TensorProto.INT8, shape, data.flatten().tolist())


def base_opsets():
    return [
        helper.make_opsetid("", 20),  # ai.onnx >= 20 for Gelu
        helper.make_opsetid("spacemit.custom", 1),
    ]


# ── Model 1: QDQ block with residual Add ─────────────────────────────────────

def make_qdq_blk():
    """qdq_blk.onnx — Q/DQ pipeline over LayerNorm + Gelu with a residual Add."""
    ln_scale = const_f32("ln_scale", [D])
    ln_bias = const_f32("ln_bias", [D], 0.0)

    q_scale = const_f32("q_scale", [], 0.05)  # scalar
    q_zp = const_i8("q_zp", [], 0)

    nodes = [
        # input ─▶ Q ─▶ DQ  (this DQ output feeds both the LN branch and the skip)
        helper.make_node("QuantizeLinear", ["input", "q_scale", "q_zp"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "q_scale", "q_zp"], ["in_dq"]),

        # ─▶ LayerNormalization ─▶ Q ─▶ DQ
        helper.make_node("LayerNormalization", ["in_dq", "ln_scale", "ln_bias"],
                         ["ln_out"], axis=-1, epsilon=1e-5),
        helper.make_node("QuantizeLinear", ["ln_out", "q_scale", "q_zp"], ["ln_q"]),
        helper.make_node("DequantizeLinear", ["ln_q", "q_scale", "q_zp"], ["ln_dq"]),

        # ─▶ Gelu ─▶ Q ─▶ DQ
        helper.make_node("Gelu", ["ln_dq"], ["gelu_out"]),
        helper.make_node("QuantizeLinear", ["gelu_out", "q_scale", "q_zp"], ["gelu_q"]),
        helper.make_node("DequantizeLinear", ["gelu_q", "q_scale", "q_zp"], ["gelu_dq"]),

        # ─▶ Add (residual: gelu_dq + in_dq skip) ─▶ Q ─▶ output
        helper.make_node("Add", ["gelu_dq", "in_dq"], ["add_out"]),
        helper.make_node("QuantizeLinear", ["add_out", "q_scale", "q_zp"], ["out_q"]),
        helper.make_node("DequantizeLinear", ["out_q", "q_scale", "q_zp"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes,
        "qdq_blk",
        [f32("input", SHAPE)],
        [f32("output", SHAPE)],
        [ln_scale, ln_bias, q_scale, q_zp],
    )
    return helper.make_model(graph, producer_name="spacemit-ep-test",
                             opset_imports=[helper.make_opsetid("", 20)])


# ── Model 2: LayerNorm ─▶ QuantizedGELU custom op ────────────────────────────

def make_ln_qgelu():
    """ln_qgelu.onnx — LayerNorm ─▶ Q ─▶ QuantizedGELU (spacemit.custom) ─▶ DQ."""
    ln_scale = const_f32("ln_scale", [D])
    ln_bias = const_f32("ln_bias", [D], 0.0)

    q_scale = const_f32("q_scale", [], 0.05)
    q_zp = const_i8("q_zp", [], 0)

    nodes = [
        helper.make_node("LayerNormalization", ["input", "ln_scale", "ln_bias"],
                         ["ln_out"], axis=-1, epsilon=1e-5),
        helper.make_node("QuantizeLinear", ["ln_out", "q_scale", "q_zp"], ["ln_q"]),
        # Track 1 custom op: INT8 in/out, quant params as attributes.
        helper.make_node("QuantizedGELU", ["ln_q"], ["qgelu_q"],
                         domain="spacemit.custom",
                         input_scale=0.05, input_zero_point=0,
                         output_scale=0.05, output_zero_point=0),
        helper.make_node("DequantizeLinear", ["qgelu_q", "q_scale", "q_zp"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes,
        "ln_qgelu",
        [f32("input", SHAPE)],
        [f32("output", SHAPE)],
        [ln_scale, ln_bias, q_scale, q_zp],
    )
    # The custom QuantizedGELU output type is not known to the ONNX checker, so
    # this model is saved without shape inference / checking.
    return helper.make_model(graph, producer_name="spacemit-ep-test",
                             opset_imports=base_opsets())


# ── main ──────────────────────────────────────────────────────────────────────

MODELS = {
    "qdq_blk.onnx": (make_qdq_blk, True),
    "ln_qgelu.onnx": (make_ln_qgelu, False),  # no shape inference for custom op
}

if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "test_files"
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating test models in {out_dir}/")
    for fname, (fn, do_check) in MODELS.items():
        path = os.path.join(out_dir, fname)
        model = fn()
        if do_check:
            model = onnx.shape_inference.infer_shapes(model)
            onnx.checker.check_model(model)
        onnx.save(model, path)
        print(f"  {fname}  ({os.path.getsize(path) / 1024:.1f} KB)")
