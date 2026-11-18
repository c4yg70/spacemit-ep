#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Prepare unnormalized float32 NPY inputs and aligned ImageNet text lists."""
import argparse
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def collect_images(directory):
    classes = sorted(path for path in directory.iterdir() if path.is_dir())
    if not classes or len(classes) > 1000:
        raise ValueError("dataset_dir must contain 1 to 1000 class directories")
    samples = []
    for label, folder in enumerate(classes):
        images = sorted(path for path in folder.rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"class directory has no images: {folder}")
        samples.extend((path, label) for path in images)
    return samples


def preprocess(path, size, color_format, tf_preprocess):
    # Preserve the old profiles' resize/crop policies; normalization belongs to
    # epc_imagenet_test's --mean/--scale, not to dataset preparation.
    resize = int(size / 0.875)
    if tf_preprocess:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode image: {path}")
        if color_format == "rgb":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        new_width = resize if height > width else int(resize * width / height)
        new_height = int(resize * height / width) if height > width else resize
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        left, top = (new_width - size) // 2, (new_height - size) // 2
        image = image[top:top + size, left:left + size]
    else:
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        new_width = resize if width <= height else int(resize * width / height)
        new_height = int(resize * height / width) if width <= height else resize
        image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        left, top = round((new_width - size) / 2), round((new_height - size) / 2)
        image = np.asarray(image.crop((left, top, left + size, top + size)))
        if color_format == "bgr":
            image = image[:, :, ::-1]
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


def prepare(args):
    source = args.dataset_dir.resolve()
    output = args.output_dir.resolve()
    if output == source or source in output.parents:
        raise ValueError("output_dir must be outside dataset_dir")
    if output.exists():
        raise ValueError(f"output_dir already exists: {output}")
    samples = collect_images(source)
    if args.subset is not None:
        count = min(args.subset, len(samples))
        samples = [samples[i * len(samples) // count] for i in range(count)]
    output.mkdir(parents=True)
    names, labels = [], []
    for index, (path, label) in enumerate(samples):
        tensor = preprocess(path, args.size, args.color_format, args.tf_preprocess)
        name = f"imagenet_{index:06d}_cls_{label}.npy"
        np.save(output / name, tensor, allow_pickle=False)
        names.append(name)
        labels.append(str(label))
    # Publish lists only after all selected tensors have been written.
    (output / "img_list.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (output / "img_label.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"Prepared {len(samples)} images in {output}: f32 [1,3,{args.size},{args.size}], "
          f"{args.color_format}, {'tf' if args.tf_preprocess else 'pt'}, no mean/scale")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", required=True, type=Path,
                        help="ImageFolder-style root: one directory per class, sorted by name")
    parser.add_argument("--output_dir", required=True, type=Path,
                        help="New output directory, for example pt_224 or tf_224")
    parser.add_argument("--subset", type=positive_int,
                        help="Select up to N evenly spaced images from the sorted dataset")
    parser.add_argument("--size", type=positive_int, default=224, help="Output height/width (default: 224)")
    parser.add_argument("--color_format", choices=("rgb", "bgr"), default="rgb")
    parser.add_argument("--tf_preprocess", action="store_true",
                        help="OpenCV area resize and floor center crop; default: PIL bilinear and rounded crop")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
