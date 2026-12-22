#!/usr/bin/env python3
"""Dynamic-shape CINN symbolic compilation, bucketing & performance suite on MetaX C500."""

import argparse
import glob
import importlib.util
import json
import os
import sys
import time
import numpy as np

os.environ.setdefault("FLAGS_cinn_bucket_compile", "1")
os.environ.setdefault("FLAGS_cinn_new_group_scheduler", "1")
os.environ.setdefault("FLAGS_group_schedule_tiling_first", "1")
os.environ.setdefault("FLAGS_enable_pir_api", "1")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "1")
os.environ.setdefault("MIN_GRAPH_SIZE", "0")
os.environ.setdefault("FLAGS_cinn_debug", "1")
os.environ.setdefault("FLAGS_prim_forward_blacklist", "pd_op.dropout")
os.environ.setdefault("FLAGS_cublas_allow_tf32", "false")
os.environ.setdefault("FLAGS_cudnn_allow_tf32", "false")
os.environ.setdefault("MCBLAS_TF32_OVERRIDE", "0")
os.environ.setdefault("MCDNN_TF32_OVERRIDE", "0")

import paddle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PADDLELT_DIR = os.path.dirname(SCRIPT_DIR)

# 10 canonical dynamic-shape SE-block subgraphs (9 shapes each = 90 shapes)
SYMBOLIC_CASES = [
    ("picodet_l_640/SIR_17", "layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_l_640_coco/SIR_17.py", 72, 88),
    ("picodet_m_320/SIR_17", "layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_m_320_coco/SIR_17.py", 56, 48),
    ("picodet_s_320/SIR_17", "layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_s_320_coco/SIR_17.py", 44, 32),
    ("ttfnet_pafnet_lite_mbv3/SIR_22", "layercase/sublayer1000/Det_cases/ttfnet_pafnet_lite_mobilenet_v3_20x_coco/SIR_22.py", 72, 44),
    ("ssd_ssdlite_mbv3_large/SIR_31", "layercase/sublayer1000/Det_cases/ssd_ssdlite_mobilenet_v3_large_320_coco/SIR_31.py", 120, 40),
    ("yolov3_mbv3_large/SIR_64", "layercase/sublayer1000/Det_cases/yolov3_yolov3_mobilenet_v3_large_270e_coco/SIR_64.py", 480, 38),
    ("centernet_mbv3_large/SIR_22", "layercase/sublayer1000/Det_cases/centernet_centernet_mbv3_large_140e_coco/SIR_22.py", 72, 64),
    ("ppyolo_tiny/SIR_31", "layercase/sublayer1000/Det_cases/ppyolo_ppyolo_tiny_650e_coco/SIR_31.py", 64, 56),
    ("ppyolo_mbv3_small/SIR_49", "layercase/sublayer1000/Det_cases/ppyolo_ppyolo_mbv3_small_coco/SIR_49.py", 240, 20),
    ("ppyolo_mbv3_large/SIR_77", "layercase/sublayer1000/Det_cases/ppyolo_ppyolo_mbv3_large_coco/SIR_77.py", 960, 10),
]

# Dynamic-InputSpec memory-bound subgraphs demonstrating positive CINN fusion speedup across shapes
PERF_CASES = [
    ("Faster R-CNN/SIR_107", "layercase/sublayer1000/Det_cases/rcnn_enhance_faster_rcnn_enhance_3x_coco/SIR_107.py"),
    ("PicoDet S/SIR_285", "layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_s_416_coco/SIR_285.py"),
    ("PicoDet S/SIR_296", "layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_s_416_coco/SIR_296.py"),
    ("GFL R50-FPN/SIR_140", "layercase/sublayer1000/Det_cases/gfl_gfl_r50_fpn_1x_coco/SIR_140.py"),
    ("YOLOX-M/SIR_123", "layercase/sublayer1000/Det_cases/yolox_yolox_m_300e_coco/SIR_123.py"),
]


def load_module(rel_path):
    abs_path = os.path.join(PADDLELT_DIR, rel_path)
    spec = importlib.util.spec_from_file_location("lc_dyn_mod", abs_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_compiled_kernels():
    pid = os.getpid()
    return len(glob.glob(f"/tmp/cinn_metax_{pid}_*.co"))


def bench_median_ms(fn, xs, warmup=10, iters=50):
    for _ in range(warmup):
        _ = fn(*xs)
    paddle.device.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn(*xs)
        paddle.device.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_symbolic_case(name, rel_path, C, H, atol=1e-2):
    mod = load_module(rel_path)
    paddle.seed(123)
    np.random.seed(123)

    net_dy = mod.LayerCase()
    net_dy.eval()
    net_cinn = mod.LayerCase()
    net_cinn.set_state_dict(net_dy.state_dict())
    net_cinn.eval()

    in_spec = list(mod.create_inputspec())
    cinn_fn = paddle.jit.to_static(net_cinn, input_spec=in_spec, backend="CINN", full_graph=True)

    shapes = [
        ("S0-baseline", [1, C, H, H]),
        ("S1-batchx2", [2, C, H, H]),
        ("S2-spatial/2", [1, C, max(1, H // 2), max(1, H // 2)]),
        ("S3-spatialx1.5", [1, C, int(round(H * 1.5)), int(round(H * 1.5))]),
        ("S4-batchx2-spatial/2", [2, C, max(1, H // 2), max(1, H // 2)]),
        ("S5-batchx4", [4, C, H, H]),
        ("S6-batchx2(repeat->cache)", [2, C, H, H]),
        ("S7-spatial_min(small_bucket)", [1, C, 1, 1]),
        ("S8-batchx64(large_bucket)", [64, C, H, H]),
    ]

    print(f"\nCASE: {rel_path}")
    print(f"inspec(dynamic entry): {list(in_spec[0].shape)}")
    print(f"{'variant':30s} {'shape':18s} {'status':6s} {'codegen':7s} {'first_ms':9s} {'max_diff':10s}")

    variants = []
    for vname, shp in shapes:
        x = paddle.to_tensor(np.random.random(shp).astype("float32"))
        before_co = count_compiled_kernels()
        paddle.device.synchronize()
        t0 = time.perf_counter()
        y_cinn = cinn_fn(x)
        paddle.device.synchronize()
        first_ms = (time.perf_counter() - t0) * 1000.0
        new_co = count_compiled_kernels() - before_co

        y_dy = net_dy(x)
        paddle.device.synchronize()
        max_diff = float(np.max(np.abs(y_dy.numpy() - y_cinn.numpy())))
        ok = max_diff <= atol

        print(f"{vname:30s} {str(shp):18s} {'PASS' if ok else 'FAIL':6s} {new_co:7d} {first_ms:9.2f} {max_diff:10.3e}")
        variants.append(
            {
                "variant": vname,
                "shape": shp,
                "pass": ok,
                "max_diff": max_diff,
                "codegen_co": new_co,
                "first_ms": round(first_ms, 2),
            }
        )

    total_co = sum(v["codegen_co"] for v in variants)
    passed = sum(1 for v in variants if v["pass"])
    print(f"PASS={passed}  FAIL={len(variants) - passed}  (total {len(variants)})  new_codegen_kernels={total_co}")
    return {
        "case": name,
        "rel_path": rel_path,
        "C": C,
        "H": H,
        "passed": passed,
        "total": len(variants),
        "codegen_co": total_co,
        "variants": variants,
    }


def run_perf_case(name, rel_path, warmup=10, iters=50, atol=1e-2):
    mod = load_module(rel_path)
    paddle.seed(123)
    np.random.seed(123)

    net_dy = mod.LayerCase()
    net_dy.eval()
    net_cinn = mod.LayerCase()
    net_cinn.set_state_dict(net_dy.state_dict())
    net_cinn.eval()

    in_spec = list(mod.create_inputspec())
    base_xs = list(mod.create_tensor_inputs())
    cinn_fn = paddle.jit.to_static(net_cinn, input_spec=in_spec, backend="CINN", full_graph=True)

    scales = [
        ("S0-baseline", 1.0),
        ("S1-scale0.5", 0.5),
        ("S2-scale2", 2.0),
        ("S3-scale4", 4.0),
        ("S4-scale2(repeat)", 2.0),
        ("S5-bucket16", "small"),
    ]

    print(f"\nPERF_CASE: {name} ({rel_path})")
    print(f"inspec: {[list(s.shape) for s in in_spec]}")
    print(f"{'variant':18s} {'lead_shape':16s} {'status':6s} {'codegen':7s} {'dy_ms':8s} {'cinn_ms':8s} {'speedup':8s} {'gain_pct':9s} {'max_diff':10s}")

    variants = []
    for sname, sc in scales:
        xs = []
        for sp, bt in zip(in_spec, base_xs):
            new_shp = list(bt.shape)
            for di, dim_spec in enumerate(sp.shape):
                if dim_spec == -1:
                    new_shp[di] = 16 if sc == "small" else max(1, int(round(bt.shape[di] * sc)))
                    break
            arr = np.random.uniform(0.1, 0.9, size=new_shp).astype("float32")
            # Ensure well-conditioned bbox coordinates (x1,y1 < x2,y2) for 4-way split IoU subgraphs
            if "SIR_107" in rel_path and len(new_shp) == 1 and new_shp[0] % 4 == 0:
                q = new_shp[0] // 4
                arr[: 2 * q] = np.random.uniform(0.1, 0.4, size=2 * q).astype("float32")
                arr[2 * q :] = np.random.uniform(0.6, 0.9, size=2 * q).astype("float32")
            xs.append(paddle.to_tensor(arr))

        before_co = count_compiled_kernels()
        yc = cinn_fn(*xs)
        paddle.device.synchronize()
        new_co = count_compiled_kernels() - before_co

        yd = net_dy(*xs)
        paddle.device.synchronize()
        fl_c = paddle.utils.flatten(yc)
        fl_d = paddle.utils.flatten(yd)
        max_diff = max(
            float(np.max(np.abs(a.numpy().astype("float64") - b.numpy().astype("float64"))))
            for a, b in zip(fl_d, fl_c)
        )
        ok = max_diff <= atol

        dy_ms = bench_median_ms(net_dy, xs, warmup=warmup, iters=iters)
        cinn_ms = bench_median_ms(cinn_fn, xs, warmup=warmup, iters=iters)
        speedup = dy_ms / cinn_ms if cinn_ms > 0 else 0.0
        gain_pct = (speedup - 1.0) * 100.0

        lead_shp = str(list(xs[0].shape))
        print(
            f"{sname:18s} {lead_shp:16s} {'PASS' if ok else 'FAIL':6s} {new_co:7d} "
            f"{dy_ms:8.4f} {cinn_ms:8.4f} {speedup:7.2f}x {gain_pct:+8.1f}% {max_diff:10.3e}"
        )
        variants.append(
            {
                "variant": sname,
                "shapes": [list(t.shape) for t in xs],
                "pass": ok,
                "max_diff": max_diff,
                "codegen_co": new_co,
                "dy_ms": round(dy_ms, 4),
                "cinn_ms": round(cinn_ms, 4),
                "speedup": round(speedup, 3),
                "gain_pct": round(gain_pct, 2),
            }
        )

    passed = sum(1 for v in variants if v["pass"])
    avg_gain = sum(v["gain_pct"] for v in variants) / len(variants)
    total_co = sum(v["codegen_co"] for v in variants)
    print(f"PASS={passed}/{len(variants)}  new_codegen_kernels={total_co}  avg_gain={avg_gain:+.2f}%")
    return {
        "case": name,
        "rel_path": rel_path,
        "passed": passed,
        "total": len(variants),
        "codegen_co": total_co,
        "avg_gain_pct": round(avg_gain, 2),
        "variants": variants,
    }


def main():
    parser = argparse.ArgumentParser(description="Dynamic-shape CINN test suite on MetaX C500")
    parser.add_argument("--device", default="metax_gpu:0")
    parser.add_argument("--suite", choices=["symbolic", "perf", "all"], default="symbolic")
    parser.add_argument("--case", default="", help="Optional substring filter")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    paddle.set_device(args.device)
    report = {"device": args.device, "paddle_version": paddle.__version__}
    ok_all = True

    if args.suite in ("symbolic", "all"):
        sel = [c for c in SYMBOLIC_CASES if not args.case or args.case in c[0] or args.case in c[1]]
        sym_res = [run_symbolic_case(n, p, C, H) for n, p, C, H in sel]
        t_tot = sum(r["total"] for r in sym_res)
        t_pass = sum(r["passed"] for r in sym_res)
        report["symbolic"] = {"cases": len(sym_res), "passed": t_pass, "total": t_tot, "results": sym_res}
        print(f"\nSYMBOLIC_SUMMARY: cases={len(sym_res)} shapes={t_pass}/{t_tot} PASS")
        if t_pass != t_tot:
            ok_all = False

    if args.suite in ("perf", "all"):
        sel = [c for c in PERF_CASES if not args.case or args.case in c[0] or args.case in c[1]]
        perf_res = [run_perf_case(n, p, warmup=args.warmup, iters=args.iters) for n, p in sel]
        t_tot = sum(r["total"] for r in perf_res)
        t_pass = sum(r["passed"] for r in perf_res)
        gains = [v["gain_pct"] for r in perf_res for v in r["variants"]]
        avg_gain = sum(gains) / max(1, len(gains))
        report["perf"] = {
            "cases": len(perf_res),
            "passed": t_pass,
            "total": t_tot,
            "avg_gain_pct": round(avg_gain, 2),
            "results": perf_res,
        }
        print(f"\nPERF_SUMMARY: cases={len(perf_res)} shapes={t_pass}/{t_tot} PASS | avg_gain=+{avg_gain:.2f}%")
        if t_pass != t_tot:
            ok_all = False

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
