#!/usr/bin/env python3
"""Run a PaddleLT_new layercase in PHI dygraph or CINN mode with MCTX range markers for mcTracer."""

import argparse
import ctypes
import importlib.util
import os
import sys

os.environ.setdefault("MIN_GRAPH_SIZE", "0")
os.environ.setdefault("FLAGS_cinn_debug", "1")
os.environ.setdefault("FLAGS_prim_forward_blacklist", "pd_op.dropout")

import numpy as np
import paddle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PADDLELT_DIR = os.path.dirname(SCRIPT_DIR)


def load_case(case_path):
    abs_path = case_path if os.path.isabs(case_path) else os.path.join(PADDLELT_DIR, case_path)
    spec = importlib.util.spec_from_file_location("layercase_mod", abs_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, abs_path


def load_mctx():
    maca = os.environ.get("MACA_PATH", "/opt/maca")
    lib_path = os.path.join(maca, "lib", "libmcToolsExt.so")
    if not os.path.exists(lib_path):
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        lib.mctxRangePushA.argtypes = [ctypes.c_char_p]
        lib.mctxRangePop.argtypes = []
        return lib
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Profile PaddleLT_new subgraph under MetaX mcTracer (PHI dygraph vs CINN)"
    )
    parser.add_argument("--mode", choices=["dy", "cinn"], required=True)
    parser.add_argument(
        "--case",
        default="layercase/sublayer1000/Det_cases/rcnn_enhance_faster_rcnn_enhance_3x_coco/SIR_107.py",
        help="Relative path under PaddleLT_new to layercase file",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    paddle.set_device(f"metax_gpu:{args.device_id}")
    paddle.seed(33)
    np.random.seed(33)

    mod, abs_path = load_case(args.case)
    case_stem = os.path.splitext(os.path.basename(abs_path))[0]
    net = mod.LayerCase()
    net.eval()
    inputs = mod.create_tensor_inputs()

    if args.mode == "dy":
        fn = net
    else:
        build_strategy = paddle.static.BuildStrategy()
        build_strategy.build_cinn_pass = True
        fn = paddle.jit.to_static(
            net,
            build_strategy=build_strategy,
            full_graph=True,
            backend="CINN",
        )

    # Warmup outside MCTX region so CINN JIT compilation is excluded from steady-state trace
    with paddle.no_grad():
        for _ in range(args.warmup):
            out = fn(*inputs)
    paddle.device.synchronize()

    mctx = load_mctx()
    with paddle.no_grad():
        for i in range(args.iters):
            tag = f"{case_stem}_{args.mode}_eval_iter{i}".encode("utf-8")
            if mctx is not None:
                mctx.mctxRangePushA(tag)
            out = fn(*inputs)
            paddle.device.synchronize()
            if mctx is not None:
                mctx.mctxRangePop()

    val = float(out) if hasattr(out, "numel") and int(out.numel()) == 1 else str(type(out))
    print(f"TRACE_DONE case={args.case} mode={args.mode} out={val}")


if __name__ == "__main__":
    main()
