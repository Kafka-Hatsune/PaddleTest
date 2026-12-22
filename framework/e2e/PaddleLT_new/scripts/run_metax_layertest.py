#!/usr/bin/env python3
"""CLI runner for PaddleLT_new single-case precision/performance tests on MetaX C500."""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PADDLELT_DIR = os.path.dirname(SCRIPT_DIR)


def configure_defaults(mode, device_id):
    defaults = {
        "MIN_GRAPH_SIZE": "0",
        "FLAGS_cinn_debug": "1",
        "FLAGS_prim_forward_blacklist": "pd_op.dropout",
        "PLT_SET_DEVICE": "metax_gpu",
        "PLT_DEVICE_ID": str(device_id),
        "CUDA_VISIBLE_DEVICES": str(device_id),
        "PLT_GET_NV_MEMORY": "False",
        "PLT_BM_DB": "non-db",
        "PLT_BM_EMAIL": "False",
        "PLT_BM_PLOT": "False",
        "PLT_SAVE_GT": "False",
        "PLT_GT_UPLOAD_URL": "None",
        "PLT_GT_DOWNLOAD_URL": "None",
        "PLT_BM_REPEAT": "1000",
        "TIMEIT_NUM": "1",
        "PLT_BM_STATIS": "trimmean",
        "PLT_BM_ERROR_CHECK": "True",
        "PLT_PERF_CONTENT": "layer",
        "PLT_PERF_MODE": "unit-python",
        "PLT_BM_MODE": "baseline",
        "PLT_MD5": "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a",
        "FRAMEWORK": "paddle",
        "USE_PADDLE_MODEL": "None",
        "CASE_TYPE": "layercase",
        "CASE_DIR": "sublayer1000",
        "MULTI_WORKER": "0",
        "MULTI_DOUBLE_CHECK": "True",
        "PLT_SPEC_USE_MULTI": "False",
        "PLT_SAVE_SPEC": "False",
    }
    if mode == "precision":
        defaults.update(
            {
                "FLAGS_cublas_allow_tf32": "false",
                "FLAGS_cudnn_allow_tf32": "false",
                "FLAGS_cudnn_deterministic": "true",
                "MCBLAS_TF32_OVERRIDE": "0",
                "MCDNN_TF32_OVERRIDE": "0",
                "MCDNN_USE_DETERMINISTIC_ALGO": "1",
                "ENABLE_BLAS_DETERMINISTIC_MODE": "1",
            }
        )
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def main():
    parser = argparse.ArgumentParser(description="Run PaddleLT_new case on MetaX C500")
    parser.add_argument(
        "--mode",
        choices=["precision", "performance"],
        default="precision",
        help="Run precision or 3-way performance benchmark",
    )
    parser.add_argument(
        "--case",
        default="layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_s_416_coco/SIR_285.py",
        help="Relative path under PaddleLT_new to layercase python file",
    )
    parser.add_argument(
        "--testing",
        default="",
        help="Optional testing yaml path relative to PaddleLT_new",
    )
    parser.add_argument("--device-id", type=int, default=0, help="MetaX device id")
    args = parser.parse_args()

    configure_defaults(args.mode, args.device_id)
    os.chdir(PADDLELT_DIR)
    if PADDLELT_DIR not in sys.path:
        sys.path.insert(0, PADDLELT_DIR)

    from layertest import LayerTest

    testing = args.testing
    if not testing:
        testing = (
            "yaml/dy^dy2stcinn_eval_inputspec.yml"
            if args.mode == "precision"
            else "yaml/dy^dy2stcinn_eval-dy2st^dy2stcinn_eval_benchmark.yml"
        )

    title = args.case.replace(".py", "").replace("/", "^")
    single_test = LayerTest(
        title=title,
        layerfile=args.case,
        testing=testing,
        device_place_id=args.device_id,
    )
    if args.mode == "precision":
        single_test._case_run()
    else:
        perf_dict, exc = single_test._perf_case_run()
        print(f"PERF_SUMMARY: case={args.case} perf={perf_dict} exc={exc}")
        if exc != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
