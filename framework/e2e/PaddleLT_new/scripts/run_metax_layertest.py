#!/usr/bin/env python3
"""CLI runner for PaddleLT_new single-case precision/performance tests on MetaX C500."""

import argparse
import os
import sys
import numpy as np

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


def _to_numpy(val):
    import paddle

    if isinstance(val, paddle.Tensor):
        return val.numpy()
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, np.generic):
        return np.asarray(val)
    return None


def _compute_diffs(actual, desired):
    if actual.size == 0 or desired.size == 0 or actual.shape != desired.shape:
        return 0.0, 0.0
    if actual.dtype == np.bool_ or desired.dtype == np.bool_:
        diff = np.logical_xor(actual.astype(np.bool_), desired.astype(np.bool_)).astype(np.float64)
        max_abs = float(np.max(diff))
        return max_abs, max_abs

    if np.iscomplexobj(actual) or np.iscomplexobj(desired):
        a = actual.astype(np.complex128)
        b = desired.astype(np.complex128)
        same_special = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & np.isinf(b) & (a == b))
    else:
        a = actual.astype(np.float64)
        b = desired.astype(np.float64)
        same_special = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b)))

    abs_diff = np.where(same_special, 0.0, np.abs(a - b))
    max_abs = float(np.max(abs_diff))

    denom = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_diff = np.where(
            abs_diff == 0.0,
            0.0,
            np.where(denom > 0.0, abs_diff / denom, np.inf),
        )
    max_rel = float(np.max(rel_diff))
    return max_abs, max_rel


def _format_array_values(arr, max_print_elems):
    flat = arr.ravel()
    if flat.size == 0:
        return "[]"
    if flat.size <= max_print_elems:
        return np.array2string(flat, precision=7, separator=", ", max_line_width=200)
    head = np.array2string(flat[:5], precision=7, separator=", ", max_line_width=200)
    if arr.dtype == np.bool_:
        return f"flat[:5]={head}, true_count={int(np.sum(flat))}/{flat.size}"
    if np.iscomplexobj(arr):
        return f"flat[:5]={head}, max_abs={float(np.max(np.abs(flat))):.7g}"
    arr_f64 = flat.astype(np.float64)
    return (
        f"flat[:5]={head}, "
        f"sum={float(np.sum(arr_f64)):.7g}, "
        f"mean={float(np.mean(arr_f64)):.7g}, "
        f"max_abs={float(np.max(np.abs(arr_f64))):.7g}"
    )


def _log_precision_outputs(result, expect, res_name, exp_name, logger, delta, rtol, max_print_elems, path=""):
    if expect is None or result is None:
        return

    exp_arr = _to_numpy(expect)
    res_arr = _to_numpy(result)
    if exp_arr is not None and res_arr is not None:
        max_abs, max_rel = _compute_diffs(res_arr, exp_arr)
        tag = path or "out"
        pad = max(len(exp_name), len(res_name))
        ok = exp_arr.shape == res_arr.shape and exp_arr.dtype == res_arr.dtype and np.allclose(
            res_arr, exp_arr, atol=delta, rtol=rtol, equal_nan=True
        )
        logger.info(
            "[PRECISION_DETAIL] output=%s | shape=%s | dtype=%s | numel=%d",
            tag,
            tuple(exp_arr.shape),
            exp_arr.dtype,
            exp_arr.size,
        )
        logger.info(
            "  %-*s : %s",
            pad,
            exp_name,
            _format_array_values(exp_arr, max_print_elems),
        )
        logger.info(
            "  %-*s : %s",
            pad,
            res_name,
            _format_array_values(res_arr, max_print_elems),
        )
        logger.info(
            "  max_abs_diff=%.6e (atol=%g) | max_rel_diff=%.6e (rtol=%g) | status=%s",
            max_abs,
            delta,
            max_rel,
            rtol,
            "PASS" if ok else "FAIL",
        )
        return

    if isinstance(expect, dict) and isinstance(result, dict):
        if "multi_result" in result:
            for i, logit_dict in enumerate(result["multi_result"]):
                sub = f"{path}.multi_result[{i}]" if path else f"multi_result[{i}]"
                _log_precision_outputs(
                    logit_dict, expect, res_name, exp_name, logger, delta, rtol, max_print_elems, path=sub
                )
        else:
            for k in expect:
                if k in result:
                    sub = f"{path}[{k}]" if path else str(k)
                    _log_precision_outputs(
                        result[k], expect[k], res_name, exp_name, logger, delta, rtol, max_print_elems, path=sub
                    )
        return

    if isinstance(expect, (list, tuple)):
        if res_arr is not None:
            if len(expect) > 0:
                sub = f"{path}[0]" if path else "out[0]"
                _log_precision_outputs(
                    result, expect[0], res_name, exp_name, logger, delta, rtol, max_print_elems, path=sub
                )
        elif isinstance(result, (list, tuple)):
            for i, (rv, ev) in enumerate(zip(result, expect)):
                sub = f"{path}[{i}]" if path else f"out[{i}]"
                _log_precision_outputs(
                    rv, ev, res_name, exp_name, logger, delta, rtol, max_print_elems, path=sub
                )
        return

    if isinstance(expect, (bool, int, float)):
        tag = path or "out"
        pad = max(len(exp_name), len(res_name))
        logger.info("[PRECISION_DETAIL] output=%s | scalar (%s)", tag, type(expect).__name__)
        logger.info("  %-*s : %r", pad, exp_name, expect)
        logger.info("  %-*s : %r", pad, res_name, result)


def _install_precision_value_logger(layertest_mod, max_print_elems):
    """Wrap layertest.base_compare locally without modifying PaddleTest core files."""
    orig_base_compare = layertest_mod.base_compare

    def wrapped_base_compare(result, expect, res_name, exp_name, logger, delta=1e-10, rtol=1e-10, exc_dict=None):
        ret = orig_base_compare(
            result=result,
            expect=expect,
            res_name=res_name,
            exp_name=exp_name,
            logger=logger,
            delta=delta,
            rtol=rtol,
            exc_dict=exc_dict,
        )
        _log_precision_outputs(
            result=result,
            expect=expect,
            res_name=res_name,
            exp_name=exp_name,
            logger=logger,
            delta=delta,
            rtol=rtol,
            max_print_elems=max_print_elems,
        )
        return ret

    layertest_mod.base_compare = wrapped_base_compare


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
    parser.add_argument(
        "--max-print-elems",
        type=int,
        default=8,
        help="Print full tensor values when numel <= N; otherwise print head samples + summary stats",
    )
    args = parser.parse_args()

    configure_defaults(args.mode, args.device_id)
    os.chdir(PADDLELT_DIR)
    if PADDLELT_DIR not in sys.path:
        sys.path.insert(0, PADDLELT_DIR)

    import layertest

    if args.mode == "precision":
        _install_precision_value_logger(layertest, max_print_elems=args.max_print_elems)

    testing = args.testing
    if not testing:
        testing = (
            "yaml/dy^dy2stcinn_eval_inputspec.yml"
            if args.mode == "precision"
            else "yaml/dy^dy2stcinn_eval-dy2st^dy2stcinn_eval_benchmark.yml"
        )

    title = args.case.replace(".py", "").replace("/", "^")
    single_test = layertest.LayerTest(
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
