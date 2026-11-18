#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Detect COCO objects with a full YOLO EPC bundle that includes YOLODecode."""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np


COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def preprocess(image, input_hw, dtype):
    """Centered letterbox, BGR -> RGB, [0, 1] NCHW; return inverse geometry."""
    height, width = input_hw
    source_h, source_w = image.shape[:2]
    ratio = min(width / source_w, height / source_h)
    resized_w = max(1, round(source_w * ratio))
    resized_h = max(1, round(source_h * ratio))
    left, top = (width - resized_w) // 2, (height - resized_h) // 2
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, height - resized_h - top,
                                left, width - resized_w - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor, dtype=dtype), ratio, (left, top)


def postprocess(output, ratio, pad, image_hw, confidence, iou, max_det):
    """Decode-free postprocessing of [1, 84, N]: pixel xywh + 80 probabilities."""
    if output.ndim != 3 or output.shape[:2] != (1, 84):
        raise ValueError("expected decoded COCO output [1, 84, N]; use a model with YOLODecode")
    if output.dtype not in (np.float16, np.float32) or not np.isfinite(output).all():
        raise ValueError("model output must contain finite float16/float32 values")
    rows = output[0].T.astype(np.float32)
    probabilities = rows[:, 4:]
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("expected class probabilities in [0, 1], not raw logits")
    classes = probabilities.argmax(axis=1)
    scores = probabilities.max(axis=1)
    valid = (scores > confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    rows, scores, classes = rows[valid], scores[valid], classes[valid]
    # OpenCV NMS uses top-left xywh. Suppress only boxes of the same class.
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = []
    for class_id in np.unique(classes):
        indices = np.flatnonzero(classes == class_id)
        selected = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(),
                                   confidence, iou)
        keep.extend(indices[np.asarray(selected, dtype=np.int64).reshape(-1)])
    keep = np.asarray(keep, dtype=np.int64)
    keep = keep[np.argsort(-scores[keep], kind="stable")[:max_det]]
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    boxes[:, 2:] += boxes[:, :2]  # xywh -> xyxy, then undo letterbox.
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_hw[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_hw[0])
    visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[visible], scores[visible], classes[visible]


def draw_detections(image, boxes, scores, classes):
    for box, score, class_id in zip(boxes, scores, classes):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        color = tuple(int(x) for x in ((37 * class_id + 80) % 256,
                                      (17 * class_id + 160) % 256,
                                      (29 * class_id + 220) % 256))
        label = f"{COCO_NAMES[class_id]} {score:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_x = max(0, min(x1, image.shape[1] - text_w - 2))
        text_y = min(image.shape[0] - 1, max(y1, text_h + baseline + 2))
        cv2.rectangle(image, (text_x, text_y - text_h - baseline - 2),
                      (text_x + text_w + 2, text_y), color, -1)
        cv2.putText(image, label, (text_x + 1, text_y - baseline - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        print(f"{label}: [{x1}, {y1}, {x2}, {y2}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="EPC bundle directory (includes YOLODecode)")
    parser.add_argument("--image", required=True, type=Path, help="Input image read with cv2.imread")
    parser.add_argument("--output", required=True, type=Path, help="Annotated output image, e.g. result.jpg")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="Per-class NMS IoU threshold (default: 0.45)")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections (default: 300)")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1 or args.max_det < 1:
        parser.error("conf/iou must be in [0, 1] and max-det must be positive")
    if args.image.resolve() == args.output.resolve():
        parser.error("output must differ from the input image")
    # Delay loading the runtime so --help works without an installed EPC wheel.
    import spacemit_epc

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"cannot read image: {args.image}")
    started = time.perf_counter()
    with spacemit_epc.InferenceSession(args.model) as session:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("expected one image input and one decoded output")
        desc = inputs[0]
        if (len(desc.shape) != 4 or desc.shape[:2] != (1, 3)
                or min(desc.shape[2:]) <= 0 or desc.dtype not in (np.float16, np.float32)):
            raise ValueError("expected a static [1, 3, H, W] float16/float32 image input")
        if len(outputs[0].shape) != 3 or outputs[0].shape[:2] != (1, 84):
            raise ValueError("expected decoded COCO output [1, 84, N]; use a model with YOLODecode")
        load_ms = (time.perf_counter() - started) * 1000
        tensor, ratio, pad = preprocess(image, desc.shape[2:], desc.dtype)
        started = time.perf_counter()
        output = session.run(None, {desc.name: tensor})[0]
        inference_ms = (time.perf_counter() - started) * 1000
        print(f"Input {desc.shape} {desc.dtype}; output {output.shape} {output.dtype}; grid={session.grid_size}")
    boxes, scores, classes = postprocess(output, ratio, pad, image.shape[:2],
                                        args.conf, args.iou, args.max_det)
    draw_detections(image, boxes, scores, classes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), image):
        raise RuntimeError(f"cannot write output image: {args.output}")
    print(f"Load: {load_ms:.2f} ms; inference (one call, including IO copies): {inference_ms:.2f} ms")
    print(f"Saved {args.output}: {len(boxes)} detections")


if __name__ == "__main__":
    main()
