#!/usr/bin/env python3
"""PIR ShapeDialect symbolization & MetaX CINN generated kernel source probe."""

import argparse
import glob
import importlib.util
import os
import shutil
import numpy as np

os.environ.setdefault("FLAGS_cinn_bucket_compile", "1")
os.environ.setdefault("FLAGS_cinn_new_group_scheduler", "1")
os.environ.setdefault("FLAGS_group_schedule_tiling_first", "1")
os.environ.setdefault("FLAGS_enable_pir_api", "1")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "1")
os.environ.setdefault("MIN_GRAPH_SIZE", "0")
os.environ.setdefault("FLAGS_cinn_debug", "1")
os.environ.setdefault("FLAGS_prim_forward_blacklist", "pd_op.dropout")

import paddle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PADDLELT_DIR = os.path.dirname(SCRIPT_DIR)


def main():
    parser = argparse.ArgumentParser(description="Probe PIR ShapeDialect & CINN dynamic kernel source on MetaX")
    parser.add_argument(
        "case",
        nargs="?",
        default="layercase/sublayer1000/Det_cases/picodet_legacy_model_picodet_l_640_coco/SIR_17.py",
        help="Path to PaddleLT layercase python file",
    )
    parser.add_argument("--device", default="metax_gpu:0")
    parser.add_argument(
        "--save-cu",
        default="",
        help="Optional path to concatenate generated MetaX CINN .cu sources",
    )
    args = parser.parse_args()

    case_path = args.case if os.path.isabs(args.case) else os.path.join(PADDLELT_DIR, args.case)
    paddle.set_device(args.device)
    paddle.seed(123)
    np.random.seed(123)

    spec = importlib.util.spec_from_file_location("lc_probe_mod", case_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    net = mod.LayerCase()
    net.eval()
    in_spec = list(mod.create_inputspec())
    cinn_fn = paddle.jit.to_static(net, input_spec=in_spec, backend="CINN", full_graph=True)

    inputs = mod.create_tensor_inputs()
    out = cinn_fn(*inputs)
    paddle.device.synchronize()
    print(f"IR_PROBE_OK: case={args.case} input_spec={[list(s.shape) for s in in_spec]} out_shape={list(out.shape)}")

    if args.save_cu:
        pid = os.getpid()
        cu_files = sorted(glob.glob(f"/tmp/cinn_metax_{pid}_*.cu"))
        if cu_files:
            with open(args.save_cu, "w", encoding="utf-8") as fout:
                for cf in cu_files:
                    fout.write(f"// === {os.path.basename(cf)} ===\n")
                    with open(cf, "r", encoding="utf-8", errors="replace") as fin:
                        fout.write(fin.read())
                    fout.write("\n")
            print(f"SAVED_METAX_CU: {args.save_cu} (from {len(cu_files)} generated .cu files)")
        elif os.environ.get("FLAGS_cinn_source_code_save_path") and os.path.exists(
            os.environ["FLAGS_cinn_source_code_save_path"]
        ):
            shutil.copyfile(os.environ["FLAGS_cinn_source_code_save_path"], args.save_cu)
            print(f"SAVED_CINN_CU: {args.save_cu}")


if __name__ == "__main__":
    main()
