import argparse
from pathlib import Path
import sys
import time


TENSOR_DTYPES = {
    "tensor(float)": "float32",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(int16)": "int16",
    "tensor(uint16)": "uint16",
    "tensor(int32)": "int32",
    "tensor(uint32)": "uint32",
    "tensor(int64)": "int64",
    "tensor(uint64)": "uint64",
}


def positive_integer(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        prog="onnxruntime_ep_demo", description="Run an ONNX model with SpacemiT EP.",
        allow_abbrev=False,
    )
    parser.add_argument("--model", required=True, metavar="FILE", help="ONNX model")
    parser.add_argument("--options", action="append", default=[], metavar="'KEY|VALUE ...'",
                        help="SpacemiT EP options (repeatable)")
    parser.add_argument("-x", dest="intra_threads", type=positive_integer, default=1,
                        metavar="N", help="ORT intra-op threads (default 1)")
    parser.add_argument("--runs", type=positive_integer, default=1, metavar="N",
                        help="Timed runs after warmup (default 1)")
    parser.add_argument("--name", help="Model name for logging and profiling (default model stem)")
    parser.add_argument("--profile_prefix", metavar="PATH",
                        help="Prefix for the ORT profile and optimized model")
    parser.add_argument("--log_level", type=int, choices=range(-1, 5), default=-1,
                        help="ORT log severity (default -1)")
    args = parser.parse_args()
    if not args.model:
        parser.error("--model is required")
    attrs = {}
    for group in args.options:
        for pair in group.split():
            fields = pair.split("|")
            if len(fields) != 2 or not all(fields):
                parser.error(f"Invalid provider option: {pair}")
            key, value = fields
            if key in attrs:
                parser.error(f"Duplicate provider option: {key}")
            attrs[key] = value
    args.attrs = attrs
    args.name = args.name or Path(args.model).stem
    return args


def run_demo(args):
    import numpy as np
    import onnxruntime as ort
    import onnxruntime_ep_spacemit

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.intra_threads
    options.log_severity_level = args.log_level
    if args.profile_prefix:
        prefix = args.profile_prefix + args.name
        options.profile_file_prefix = prefix
        options.optimized_model_filepath = prefix + "_opt.onnx"
        options.enable_profiling = True

    args.attrs.setdefault("SPACEMIT_EP_INTRA_THREAD_NUM", "1")
    ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
    devices = [device for device in ort.get_ep_devices() if device.ep_name == onnxruntime_ep_spacemit.get_ep_name()]
    if not devices:
        raise RuntimeError("SpacemiT EP reported no usable device")
    options.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    options.add_provider_for_devices(devices[:1], args.attrs)

    print(f"run demo [{args.name}]")
    start = time.perf_counter()
    session = ort.InferenceSession(args.model, sess_options=options)
    print(f"init time cost: {(time.perf_counter() - start) * 1000} ms.")

    inputs = {}
    for item in session.get_inputs():
        dtype = TENSOR_DTYPES.get(item.type)
        if dtype is None:
            raise ValueError(f"Unsupported input type: {item.type}")
        make_input = np.zeros if dtype in {"int64", "int32", "uint64", "uint32"} else np.ones
        inputs[item.name] = make_input(item.shape, dtype=dtype)

    start = time.perf_counter()
    session.run(None, inputs)
    print(f"warmup time cost: {(time.perf_counter() - start) * 1000} ms.")

    durations = []
    for i in range(args.runs):
        start = time.perf_counter()
        session.run(None, inputs)
        durations.append((time.perf_counter() - start) * 1000)
        if i % 10 == 0:
            print(f"inference time cost: {durations[-1]} ms.")
    if len(durations) >= 5:
        durations.sort()
        average = sum(durations[1:-1]) / (len(durations) - 2)
        print(f"inference time cost avg: {average} ms. min: {durations[0]} ms. max: {durations[-1]} ms.")


if __name__ == "__main__":
    try:
        run_demo(parse_args())
    except Exception as error:
        print(f"onnxruntime_ep_demo: {error}", file=sys.stderr)
        sys.exit(2)
