#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Generate the real-ONNX EPC bias regression with analytic reference outputs.

The zero weights make the expected output equal to the original FP32 bias.
Its INT32 quantized encoding is out of range, but output QDQ represents it
exactly without saturation. ORT bias requantization must not corrupt it before
TileCompiler sees the graph. SpineGraph-only tests bypass that transformation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    model_path = args.model.resolve()
    dataset = args.dataset.resolve()
    if model_path.exists() or dataset.exists():
        parser.error("model and dataset paths must be new")
    if dataset == model_path or dataset in model_path.parents:
        parser.error("keep the model outside the dataset directory")

    bias = np.array([-3.0, 5.0], dtype=np.float32)
    constants = {
        "x_scale": np.array(2.0**-20, dtype=np.float32),
        "x_zp": np.array(0, dtype=np.int8),
        "w": np.zeros((2, 3, 1, 1), dtype=np.int8),
        "w_scale": np.array([2.0**-20, 2.0**-21], dtype=np.float32),
        "w_zp": np.zeros(2, dtype=np.int8),
        "bias": bias,
        "y_scale": np.array(0.25, dtype=np.float32),
        "y_zp": np.array(0, dtype=np.int8),
    }
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "x_scale", "x_zp"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w", "w_scale", "w_zp"], ["w_dq"], axis=0),
        helper.make_node("Conv", ["x_dq", "w_dq", "bias"], ["conv"], kernel_shape=[1, 1]),
        helper.make_node("QuantizeLinear", ["conv", "y_scale", "y_zp"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "y_scale", "y_zp"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "epc_preserves_real_bias",
        [helper.make_tensor_value_info("x", TensorProto.INT8, [1, 3, 2, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2, 5])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, model_path)

    case = dataset / "case_000"
    case.mkdir(parents=True)
    np.save(case / "input_0.npy", np.arange(-15, 15, dtype=np.int8).reshape(1, 3, 2, 5))
    expected = np.broadcast_to(bias.reshape(1, 2, 1, 1), (1, 2, 2, 5)).copy()
    np.save(case / "output_0.npy", expected)
    (dataset / "source.json").write_text(json.dumps({
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "reference": "Analytic: zero weights, bias exactly representable by output QDQ",
        "bias": bias.tolist(),
        "atol": 0,
        "rtol": 0,
    }, indent=2) + "\n")
    print(f"Generated {model_path} and {dataset}")


if __name__ == "__main__":
    main()
