#!/usr/bin/env python3
"""
TriCalNet Main Benchmark Runner (7 Benchmarks x 4 Horizons = 28 Settings).
Evaluates TriCalNet (full model) and optional ablation / uncalibrated dual-gate
controls under strictly matched capacity and fixed seed (default: 2021).
"""
import argparse
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_ROOT = ROOT / "logs" / "tricalnet_benchmark"

VARIANTS = OrderedDict([
    (
        "TriCalNet",
        "--act_type gelu --use_cadc 1 --cadc_beta_init 0.75 "
        "--corr_prior_tau 2.0 --stream_balance 1 --head_res_rank 16 "
        "--use_hams_tf 1 --hal_alpha 0.35 --hal_delta 0.5 --freq_loss_w 7.0 "
        "--res_lr_scale 0.1 --res_wd 1e-3 --grad_clip 0.10",
    ),
    (
        "Uncalibrated",
        "--act_type relu --use_cadc 0 --corr_prior_tau 0.0 --stream_balance 0 "
        "--head_res_rank 0 --use_hams_tf 0 --freq_loss_w 0.0 --grad_clip 0.0",
    ),
])

BENCHMARK_CONFIGS = OrderedDict([
    (
        "ETTh1",
        {
            "data": "ETTh1",
            "data_path": "ETTh1.csv",
            "enc_in": 7,
            "horizons": {
                96: dict(d_model=128, t_ff=512, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.2, embed_dropout=0.0, patience=10, train_epochs=30, batch_size=128, learning_rate=0.0005),
                192: dict(d_model=128, t_ff=1024, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.3, embed_dropout=0.0, patience=5, train_epochs=30, batch_size=128, learning_rate=0.0005),
                336: dict(d_model=128, t_ff=1024, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.4, embed_dropout=0.0, patience=5, train_epochs=30, batch_size=128, learning_rate=0.0005),
                720: dict(d_model=64, t_ff=128, c_ff=7, t_dropout=0.1, c_dropout=0.0, head_dropout=0.2, embed_dropout=0.0, patience=10, train_epochs=30, batch_size=128, learning_rate=0.0005),
            },
        },
    ),
    (
        "ETTh2",
        {
            "data": "ETTh2",
            "data_path": "ETTh2.csv",
            "enc_in": 7,
            "horizons": {
                96: dict(d_model=1024, t_ff=128, c_ff=7, t_dropout=0.6, c_dropout=0.0, head_dropout=0.5, embed_dropout=0.2, patience=5, train_epochs=30, batch_size=16, learning_rate=0.0001),
                192: dict(d_model=1024, t_ff=128, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.6, embed_dropout=0.2, patience=10, train_epochs=30, batch_size=16, learning_rate=0.0001),
                336: dict(d_model=336, t_ff=256, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.4, embed_dropout=0.0, patience=5, train_epochs=30, batch_size=128, learning_rate=0.0001),
                720: dict(d_model=512, t_ff=128, c_ff=7, t_dropout=0.0, c_dropout=0.0, head_dropout=0.3, embed_dropout=0.0, patience=3, train_epochs=30, batch_size=128, learning_rate=0.0001),
            },
        },
    ),
    (
        "ETTm1",
        {
            "data": "ETTm1",
            "data_path": "ETTm1.csv",
            "enc_in": 7,
            "horizons": {
                96: dict(d_model=512, t_ff=256, c_ff=21, t_dropout=0.0, c_dropout=0.0, head_dropout=0.5, embed_dropout=0.2, patience=5, train_epochs=30, batch_size=32, learning_rate=0.0001),
                192: dict(d_model=512, t_ff=1024, c_ff=7, t_dropout=0.4, c_dropout=0.1, head_dropout=0.6, embed_dropout=0.2, patience=100, train_epochs=30, batch_size=32, learning_rate=0.0001),
                336: dict(d_model=512, t_ff=512, c_ff=7, t_dropout=0.3, c_dropout=0.1, head_dropout=0.6, embed_dropout=0.2, patience=100, train_epochs=30, batch_size=32, learning_rate=0.0002),
                720: dict(d_model=512, t_ff=1024, c_ff=7, t_dropout=0.4, c_dropout=0.1, head_dropout=0.6, embed_dropout=0.2, patience=100, train_epochs=30, batch_size=32, learning_rate=0.0001),
            },
        },
    ),
    (
        "ETTm2",
        {
            "data": "ETTm2",
            "data_path": "ETTm2.csv",
            "enc_in": 7,
            "horizons": {
                96: dict(d_model=512, t_ff=256, c_ff=32, t_dropout=0.0, c_dropout=0.0, head_dropout=0.6, embed_dropout=0.1, patience=3, train_epochs=20, batch_size=32, learning_rate=0.0001),
                192: dict(d_model=512, t_ff=128, c_ff=14, t_dropout=0.0, c_dropout=0.0, head_dropout=0.7, embed_dropout=0.0, patience=100, train_epochs=20, batch_size=32, learning_rate=0.0001),
                336: dict(d_model=512, t_ff=256, c_ff=32, t_dropout=0.0, c_dropout=0.0, head_dropout=0.6, embed_dropout=0.1, patience=100, train_epochs=30, batch_size=32, learning_rate=0.0001),
                720: dict(d_model=512, t_ff=256, c_ff=7, t_dropout=0.2, c_dropout=0.1, head_dropout=0.4, embed_dropout=0.2, patience=100, train_epochs=15, batch_size=32, learning_rate=0.0001),
            },
        },
    ),
    (
        "Weather",
        {
            "data": "custom",
            "data_path": "weather.csv",
            "enc_in": 21,
            "horizons": {
                96: dict(d_model=256, t_ff=256, c_ff=42, t_dropout=0.0, c_dropout=0.0, head_dropout=0.2, embed_dropout=0.0, patience=10, train_epochs=20, batch_size=32, learning_rate=0.0005),
                192: dict(d_model=256, t_ff=128, c_ff=42, t_dropout=0.2, c_dropout=0.0, head_dropout=0.3, embed_dropout=0.0, patience=3, train_epochs=10, batch_size=32, learning_rate=0.0005),
                336: dict(d_model=256, t_ff=128, c_ff=42, t_dropout=0.2, c_dropout=0.0, head_dropout=0.4, embed_dropout=0.0, patience=3, train_epochs=10, batch_size=32, learning_rate=0.0005),
                720: dict(d_model=512, t_ff=256, c_ff=48, t_dropout=0.0, c_dropout=0.2, head_dropout=0.4, embed_dropout=0.1, patience=10, train_epochs=30, batch_size=32, learning_rate=0.0002),
            },
        },
    ),
    (
        "Electricity",
        {
            "data": "custom",
            "data_path": "electricity.csv",
            "enc_in": 321,
            "horizons": {
                96: dict(d_model=2048, t_ff=512, c_ff=32, t_dropout=0.2, c_dropout=0.1, head_dropout=0.2, embed_dropout=0.2, patience=3, train_epochs=30, batch_size=16, learning_rate=0.0002),
                192: dict(d_model=2048, t_ff=512, c_ff=24, t_dropout=0.2, c_dropout=0.1, head_dropout=0.3, embed_dropout=0.1, patience=100, train_epochs=30, batch_size=16, learning_rate=0.0001),
                336: dict(d_model=2048, t_ff=512, c_ff=7, t_dropout=0.2, c_dropout=0.1, head_dropout=0.3, embed_dropout=0.1, patience=100, train_epochs=30, batch_size=16, learning_rate=0.0001),
                720: dict(d_model=2048, t_ff=512, c_ff=24, t_dropout=0.2, c_dropout=0.1, head_dropout=0.6, embed_dropout=0.2, patience=100, train_epochs=30, batch_size=32, learning_rate=0.0002),
            },
        },
    ),
    (
        "Traffic",
        {
            "data": "custom",
            "data_path": "traffic.csv",
            "enc_in": 862,
            "horizons": {
                96: dict(d_model=2048, t_ff=400, c_ff=64, t_dropout=0.1, c_dropout=0.1, head_dropout=0.7, embed_dropout=0.1, patience=2, train_epochs=30, batch_size=16, learning_rate=0.0001),
                192: dict(d_model=2048, t_ff=336, c_ff=64, t_dropout=0.2, c_dropout=0.1, head_dropout=0.7, embed_dropout=0.2, patience=100, train_epochs=30, batch_size=16, learning_rate=0.0001),
                336: dict(d_model=2048, t_ff=336, c_ff=48, t_dropout=0.3, c_dropout=0.1, head_dropout=0.7, embed_dropout=0.3, patience=100, train_epochs=30, batch_size=16, learning_rate=0.0001),
                720: dict(d_model=2048, t_ff=336, c_ff=48, t_dropout=0.3, c_dropout=0.1, head_dropout=0.7, embed_dropout=0.3, patience=100, train_epochs=30, batch_size=16, learning_rate=0.0001),
            },
        },
    ),
])


def parse_metrics(log_path: Path):
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(
        r"SUMMARY_METRICS:\s*vali_mse=([0-9.eE+-]+)\s+test_mse=([0-9.eE+-]+)\s+test_mae=([0-9.eE+-]+)",
        text,
    )
    if not matches:
        return None
    v, mse, mae = map(float, matches[-1])
    return {"vali_mse": v, "mse": mse, "mae": mae}


def build_command(ds: str, pred: int, variant: str, seed: int, root_path: str, ckpt_dir: Path):
    dcfg = BENCHMARK_CONFIGS[ds]
    hcfg = dcfg["horizons"][pred]
    cmd = [
        sys.executable, "-u", "run.py",
        "--seed", str(seed),
        "--is_training", "1",
        "--root_path", root_path,
        "--data_path", dcfg["data_path"],
        "--model_id", f"{ds}_96_{pred}",
        "--model", "TriCalNet",
        "--data", dcfg["data"],
        "--features", "M",
        "--seq_len", "96",
        "--pred_len", str(pred),
        "--enc_in", str(dcfg["enc_in"]),
        "--d_model", str(hcfg["d_model"]),
        "--t_ff", str(hcfg["t_ff"]),
        "--c_ff", str(hcfg["c_ff"]),
        "--t_dropout", str(hcfg["t_dropout"]),
        "--c_dropout", str(hcfg["c_dropout"]),
        "--head_dropout", str(hcfg["head_dropout"]),
        "--embed_dropout", str(hcfg["embed_dropout"]),
        "--patience", str(hcfg["patience"]),
        "--train_epochs", str(hcfg["train_epochs"]),
        "--batch_size", str(hcfg["batch_size"]),
        "--learning_rate", str(hcfg["learning_rate"]),
        "--des", variant,
        "--itr", "1",
        "--num_workers", "0",
        "--fast_log", "1",
        "--skip_save_artifacts", "1",
        "--checkpoints", str(ckpt_dir),
    ]
    cmd.extend(shlex.split(VARIANTS[variant]))
    return cmd


def write_summary(datasets, horizons, variants, seed):
    out_md = LOG_ROOT / f"BENCHMARK_SUMMARY_s{seed}.md"
    lines = [
        f"# TriCalNet Main Benchmark Summary (L=96, Seed={seed})",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Dataset | " + " | ".join(f"{v} (MSE / MAE)" for v in variants) + " |",
        "| :---: | " + " | ".join(":---:" for _ in variants) + " |",
    ]
    for ds in datasets:
        cells = [f"**{ds}**"]
        for v in variants:
            mses, maes = [], []
            for h in horizons:
                m = parse_metrics(LOG_ROOT / f"s{seed}" / f"{ds}_{h}_{v}.log")
                if m is not None:
                    mses.append(m["mse"])
                    maes.append(m["mae"])
            if len(mses) == len(horizons):
                cells.append(f"`{sum(mses)/len(mses):.4f} / {sum(maes)/len(maes):.4f}`")
            else:
                cells.append(f"pending ({len(mses)}/{len(horizons)})")
        lines.append("| " + " | ".join(cells) + " |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main():
    parser = argparse.ArgumentParser(description="TriCalNet 7-Benchmark x 4-Horizon Runner")
    parser.add_argument("--datasets", type=str, default="ETTh1,ETTh2,ETTm1,ETTm2,Weather,Electricity,Traffic")
    parser.add_argument("--horizons", type=str, default="96,192,336,720")
    parser.add_argument("--variants", type=str, default="TriCalNet", help="TriCalNet or TriCalNet,Uncalibrated")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--root_path", type=str, default="./dataset/")
    parser.add_argument("--force", action="store_true", help="re-run completed tasks")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    log_dir = LOG_ROOT / f"s{args.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(tempfile.gettempdir()) / "tricalnet_ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        for h in horizons:
            for v in variants:
                lp = log_dir / f"{ds}_{h}_{v}.log"
                if (not args.force) and parse_metrics(lp) is not None:
                    print(f"[SKIP] {ds} H={h} {v}")
                    continue
                ckpt_dir = ckpt_root / f"s{args.seed}_{ds}_{h}_{v}"
                if ckpt_dir.exists():
                    shutil.rmtree(ckpt_dir, ignore_errors=True)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                cmd = build_command(ds, h, v, args.seed, args.root_path, ckpt_dir)
                with open(lp, "w", encoding="utf-8") as fh:
                    rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                m = parse_metrics(lp)
                dt = time.time() - t0
                if rc == 0 and m is not None:
                    print(f"[DONE] {ds:11s} H={h:<3d} {v:12s} | MSE={m['mse']:.4f} MAE={m['mae']:.4f} | {dt:.1f}s")
                else:
                    print(f"[FAIL] {ds:11s} H={h:<3d} {v:12s} | rc={rc} | log={lp}")
                write_summary(datasets, horizons, variants, args.seed)

    summary_path = write_summary(datasets, horizons, variants, args.seed)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
