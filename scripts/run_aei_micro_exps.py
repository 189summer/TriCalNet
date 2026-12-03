#!/usr/bin/env python3
"""
AEI Review-Defense Micro-Experiments Orchestrator for TriCalNet.

Strict isolation guarantees:
  - Logs:        ./logs/aei_micro_exp/
  - Checkpoints: ./checkpoints_aei_micro/
  - Never modifies ./logs/tricalnet_benchmark/ or ./checkpoints/
  - Hyperparameters strictly imported from run_benchmark.py (BENCHMARK_CONFIGS, VARIANTS)
"""
import argparse
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run_benchmark import BENCHMARK_CONFIGS, VARIANTS  # noqa: E402
from data_provider.data_factory import data_provider  # noqa: E402
from models import TriCalNet  # noqa: E402
from run import build_parser  # noqa: E402

LOG_ROOT = ROOT / "logs" / "aei_micro_exp"
CKPT_ROOT = ROOT / "checkpoints_aei_micro"

EXP1_TASKS = [
    ("ETTh1", 96),
    ("Weather", 96),
    ("Electricity", 720),
]

EXP2_TASKS = [
    ("ETTh1", 96),
    ("ETTh1", 336),
    ("ETTh2", 96),
    ("ETTh2", 336),
    ("Weather", 96),
    ("Weather", 336),
]

NORM_VARIANTS = OrderedDict([
    ("RevIN", "--norm_type revin"),
    ("Dish-TS", "--norm_type dishts"),
    (
        "SAN",
        "--norm_type san --san_period_len 24 --san_hidden 512 "
        "--san_pretrain_epochs 5 --san_station_lr 1e-4 --san_joint_train 1 --san_aux_loss_w 0.5",
    ),
    ("CADC", "--norm_type cadc"),
])


def parse_log(log_path: Path):
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(
        r"SUMMARY_METRICS:\s*vali_mse=([0-9.eE+-]+)\s+test_mse=([0-9.eE+-]+)\s+test_mae=([0-9.eE+-]+)",
        text,
    )
    if not matches:
        return None
    vali_mse, test_mse, test_mae = map(float, matches[-1])

    best_ep_match = re.findall(r"Best Epoch:\s*(\d+)", text)
    best_epoch = int(best_ep_match[-1]) if best_ep_match else -1

    epochs = []
    for m in re.finditer(
        r"Epoch:\s*(\d+),\s*Steps:\s*\d+\s*\|\s*Train Loss:\s*([0-9.eE+-]+)\s+"
        r"Vali Loss:\s*([0-9.eE+-]+)\s+Test Loss:\s*([0-9.eE+-]+)",
        text,
    ):
        epochs.append(
            {
                "epoch": int(m.group(1)),
                "train": float(m.group(2)),
                "vali": float(m.group(3)),
                "test": float(m.group(4)),
            }
        )

    if best_epoch == -1 and epochs:
        best_row = min(epochs, key=lambda r: r["vali"])
        best_epoch = best_row["epoch"]

    return {
        "best_epoch": best_epoch,
        "vali_mse": vali_mse,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "epochs": epochs,
    }


def build_base_cmd(ds: str, pred_len: int, variant_flags: str, extra_flags: list, des: str, ckpt_dir: Path, seed: int = 2021):
    dcfg = BENCHMARK_CONFIGS[ds]
    hcfg = dcfg["horizons"][pred_len]
    cmd = [
        sys.executable, "-u", "run.py",
        "--seed", str(seed),
        "--is_training", "1",
        "--root_path", "./dataset/",
        "--data_path", dcfg["data_path"],
        "--model_id", f"{ds}_96_{pred_len}",
        "--model", "TriCalNet",
        "--data", dcfg["data"],
        "--features", "M",
        "--seq_len", "96",
        "--pred_len", str(pred_len),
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
        "--des", des,
        "--itr", "1",
        "--num_workers", "0",
        "--fast_log", "1",
        "--skip_save_artifacts", "1",
        "--checkpoints", str(ckpt_dir),
    ]
    cmd.extend(shlex.split(variant_flags))
    cmd.extend(extra_flags)
    return cmd


def run_parallel_jobs(jobs, gpu_ids, force=False):
    """Run jobs across dedicated GPUs (1 active job per GPU)."""
    q = queue.Queue()
    for job in jobs:
        q.put(job)

    results = []
    lock = threading.Lock()

    def worker(gpu_id):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            tag = job["tag"]
            log_path = job["log_path"]
            ckpt_dir = job["ckpt_dir"]
            require_ckpt = job.get("require_ckpt", False)
            cmd = job["cmd"]

            cached = parse_log(log_path)
            has_ckpt = (not require_ckpt) or (len(list(ckpt_dir.rglob("checkpoint.pth"))) > 0)
            if (not force) and cached is not None and has_ckpt:
                print(
                    f"[SKIP GPU{gpu_id}] {tag:42s} | Ep={cached['best_epoch']:2d} "
                    f"Vali={cached['vali_mse']:.6f} Test={cached['test_mse']:.4f}/{cached['test_mae']:.4f}",
                    flush=True,
                )
                with lock:
                    results.append((tag, 0, cached))
                q.task_done()
                continue

            log_path.parent.mkdir(parents=True, exist_ok=True)
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            t0 = time.time()
            print(f"[START GPU{gpu_id}] {tag}", flush=True)
            with open(log_path, "w", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            parsed = parse_log(log_path)
            if rc == 0 and parsed is not None:
                print(
                    f"[DONE  GPU{gpu_id}] {tag:42s} | {dt:6.1f}s | Ep={parsed['best_epoch']:2d} "
                    f"Vali={parsed['vali_mse']:.6f} Test={parsed['test_mse']:.4f}/{parsed['test_mae']:.4f}",
                    flush=True,
                )
            else:
                print(f"[FAIL  GPU{gpu_id}] {tag:42s} | rc={rc} | {dt:6.1f}s | log={log_path}", flush=True)
            with lock:
                results.append((tag, rc, parsed))
            q.task_done()

    threads = [threading.Thread(target=worker, args=(gid,), daemon=True) for gid in gpu_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    failed = [r for r in results if r[1] != 0 or r[2] is None]
    if failed:
        raise RuntimeError(f"{len(failed)} jobs failed: {[f[0] for f in failed]}")
    return results


def run_exp1(gpu_ids, force=False, subset="all"):
    exp1_log = LOG_ROOT / "exp1"
    exp1_ckpt = CKPT_ROOT / "exp1"
    jobs = []
    for ds, h in EXP1_TASKS:
        if subset == "light" and ds == "Electricity":
            continue
        if subset == "heavy" and ds != "Electricity":
            continue
        for model_name in ["TriCalNet", "Uncalibrated"]:
            for det_val, val_label in [(0, "TSLib"), (1, "DetFull")]:
                tag = f"{ds}_H{h}_{model_name}_{val_label}"
                lp = exp1_log / f"{tag}.log"
                cdir = exp1_ckpt / tag
                extra = [
                    "--deterministic_val", str(det_val),
                    "--log_test_per_epoch", "1",
                ]
                cmd = build_base_cmd(ds, h, VARIANTS[model_name], extra, des=f"Exp1_{model_name}_{val_label}", ckpt_dir=cdir)
                jobs.append({"tag": tag, "log_path": lp, "ckpt_dir": cdir, "cmd": cmd, "require_ckpt": False})
    print(f"=== Running Experiment 1 ({subset}): {len(jobs)} jobs on GPUs {gpu_ids} ===", flush=True)
    run_parallel_jobs(jobs, gpu_ids, force=force)


def run_exp2(gpu_ids, force=False):
    exp2_log = LOG_ROOT / "exp2"
    exp2_ckpt = CKPT_ROOT / "exp2"
    jobs = []
    for ds, h in EXP2_TASKS:
        for norm_name, norm_flags in NORM_VARIANTS.items():
            safe_norm = norm_name.replace("-", "")
            tag = f"{ds}_H{h}_{safe_norm}"
            lp = exp2_log / f"{tag}.log"
            cdir = exp2_ckpt / tag
            extra = ["--deterministic_val", "0"] + shlex.split(norm_flags)
            cmd = build_base_cmd(ds, h, VARIANTS["TriCalNet"], extra, des=f"Exp2_{safe_norm}", ckpt_dir=cdir)
            need_ckpt = (ds, h) in {("ETTh1", 336), ("Weather", 96)}
            jobs.append({"tag": tag, "log_path": lp, "ckpt_dir": cdir, "cmd": cmd, "require_ckpt": need_ckpt})
    print(f"=== Running Experiment 2: {len(jobs)} jobs on GPUs {gpu_ids} ===", flush=True)
    run_parallel_jobs(jobs, gpu_ids, force=force)


def eval_high_drift(gpu_id=0):
    """Zero-retraining High-Drift (Top 25%) stratified evaluation on ETTh1 H=336 and Weather H=96."""
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    targets = [("ETTh1", 336), ("Weather", 96)]
    out_data = OrderedDict()

    for ds, h in targets:
        dcfg = BENCHMARK_CONFIGS[ds]
        hcfg = dcfg["horizons"][h]
        key = f"{ds}_H{h}"
        out_data[key] = OrderedDict()
        print(f"=== High-Drift Stratified Evaluation: {ds} (H={h}) ===", flush=True)

        # Build test dataset once using standard protocol (shuffle=False, drop_last=True matching exp.test)
        base_argv = [
            "--model_id", f"{ds}_96_{h}",
            "--data", dcfg["data"],
            "--root_path", str(ROOT / "dataset") + "/",
            "--data_path", dcfg["data_path"],
            "--features", "M",
            "--seq_len", "96",
            "--pred_len", str(h),
            "--enc_in", str(dcfg["enc_in"]),
            "--d_model", str(hcfg["d_model"]),
            "--t_ff", str(hcfg["t_ff"]),
            "--c_ff", str(hcfg["c_ff"]),
            "--t_dropout", str(hcfg["t_dropout"]),
            "--c_dropout", str(hcfg["c_dropout"]),
            "--head_dropout", str(hcfg["head_dropout"]),
            "--embed_dropout", str(hcfg["embed_dropout"]),
            "--batch_size", str(hcfg["batch_size"]),
        ] + shlex.split(VARIANTS["TriCalNet"])

        parser = build_parser()
        base_args = parser.parse_args(base_argv)
        test_data, _ = data_provider(base_args, flag="test")

        # Extract exact same windows as exp.test(shuffle=False, drop_last=True)
        n = len(test_data)
        bs = hcfg["batch_size"]
        num_batches = n // bs
        dx = torch.as_tensor(np.ascontiguousarray(test_data.data_x, dtype=np.float32), device=device)
        dy = dx if (test_data.data_y is test_data.data_x) else torch.as_tensor(
            np.ascontiguousarray(test_data.data_y, dtype=np.float32), device=device
        )
        x_off = torch.arange(96, device=device, dtype=torch.long)
        y_off = torch.arange(96, 96 + h, device=device, dtype=torch.long)
        idx_all = torch.arange(num_batches * bs, device=device).view(num_batches, bs)

        hists_list, trues_list = [], []
        for i in range(num_batches):
            idx = idx_all[i].unsqueeze(1)
            hists_list.append(dx[idx + x_off].cpu().numpy())
            trues_list.append(dy[idx + y_off].cpu().numpy())
        hists = np.concatenate(hists_list, axis=0)  # (N_eval, L, C)
        trues = np.concatenate(trues_list, axis=0)  # (N_eval, H, C)

        # Lookback-to-future window mean shift: |y_bar_future - x_bar_lookback| averaged over channels
        drift_score = np.abs(trues.mean(axis=1) - hists.mean(axis=1)).mean(axis=-1)  # (N_eval,)
        q75 = float(np.quantile(drift_score, 0.75))
        high_mask = drift_score >= q75
        reg_mask = drift_score < q75

        out_data[key]["meta"] = {
            "total_windows": int(len(drift_score)),
            "high_drift_windows": int(high_mask.sum()),
            "regular_windows": int(reg_mask.sum()),
            "q75_threshold": q75,
        }
        out_data[key]["models"] = OrderedDict()

        for norm_name, norm_flags in NORM_VARIANTS.items():
            safe_norm = norm_name.replace("-", "")
            cdir = CKPT_ROOT / "exp2" / f"{ds}_H{h}_{safe_norm}"
            pths = sorted(cdir.rglob("checkpoint.pth"))
            if not pths:
                raise FileNotFoundError(f"Missing checkpoint for {ds} H={h} {norm_name} under {cdir}")
            ckpt_path = pths[0]

            m_args = parser.parse_args(base_argv + shlex.split(norm_flags))
            model = TriCalNet.Model(m_args).float().to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()

            preds_list = []
            with torch.no_grad():
                for i in range(num_batches):
                    idx = idx_all[i].unsqueeze(1)
                    bx = dx[idx + x_off]
                    out = model(bx)[:, -h:, :]
                    preds_list.append(out.cpu().numpy())
            preds = np.concatenate(preds_list, axis=0)

            err2 = (preds - trues) ** 2
            erra = np.abs(preds - trues)

            res = {
                "All": {"mse": float(err2.mean()), "mae": float(erra.mean())},
                "High-Drift": {"mse": float(err2[high_mask].mean()), "mae": float(erra[high_mask].mean())},
                "Regular": {"mse": float(err2[reg_mask].mean()), "mae": float(erra[reg_mask].mean())},
            }
            out_data[key]["models"][norm_name] = res
            print(
                f"  {norm_name:8s} | All: {res['All']['mse']:.4f}/{res['All']['mae']:.4f} | "
                f"High-Drift (Top25%): {res['High-Drift']['mse']:.4f}/{res['High-Drift']['mae']:.4f} | "
                f"Regular (75%): {res['Regular']['mse']:.4f}/{res['Regular']['mae']:.4f}",
                flush=True,
            )

    out_json = LOG_ROOT / "exp2_high_drift.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Saved High-Drift JSON to {out_json}", flush=True)
    return out_data


def write_exp1_report():
    exp1_log = LOG_ROOT / "exp1"
    lines = [
        "# Experiment 1: Validation Loading Protocol Sensitivity Check (`TSLib` vs `DetFull`)",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Precision: FP32 | `seq_len=96` | `seed=2021`",
        "",
        "- **`TSLib` (`deterministic_val=0`)**: Default TSLib / XLinear validation protocol (`shuffle=True, drop_last=True`).",
        "- **`DetFull` (`deterministic_val=1`)**: Deterministic full-validation protocol (`shuffle=False, drop_last=False`, exact element-weighted MSE in `float64`).",
        "- **Strict Model Selection**: Early stopping and checkpoint selection strictly follow validation MSE (`vali_loss`); test MSE is logged purely for post-hoc diagnostics and never influences selection.",
        "",
        "## 1. Paired A/B Comparison (`TSLib` vs `DetFull`)",
        "",
        "| Dataset | H | Model | Val_Mode | Best_Epoch | Best_Vali_MSE | Test_MSE | Test_MAE | ΔTest_MSE (DetFull − TSLib) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    parsed_cache = {}
    for ds, h in EXP1_TASKS:
        for model_name, disp_model in [("TriCalNet", "TriCalNet"), ("Uncalibrated", "Uncalibrated (XLinear*)")]:
            m_tslib = parse_log(exp1_log / f"{ds}_H{h}_{model_name}_TSLib.log")
            m_det = parse_log(exp1_log / f"{ds}_H{h}_{model_name}_DetFull.log")
            parsed_cache[(ds, h, model_name, "TSLib")] = m_tslib
            parsed_cache[(ds, h, model_name, "DetFull")] = m_det

            if m_tslib is None or m_det is None:
                continue

            delta_mse = m_det["test_mse"] - m_tslib["test_mse"]
            delta_pct = (delta_mse / m_tslib["test_mse"]) * 100.0
            lines.append(
                f"| {ds} | {h} | {disp_model} | TSLib | {m_tslib['best_epoch']} | "
                f"{m_tslib['vali_mse']:.6f} | {m_tslib['test_mse']:.4f} | {m_tslib['test_mae']:.4f} | — |"
            )
            lines.append(
                f"| {ds} | {h} | {disp_model} | DetFull | {m_det['best_epoch']} | "
                f"{m_det['vali_mse']:.6f} | {m_det['test_mse']:.4f} | {m_det['test_mae']:.4f} | "
                f"{delta_mse:+.4f} ({delta_pct:+.2f}%) |"
            )

    lines.extend([
        "",
        "## 2. `Electricity (H=720)` Epoch 1–15 Trajectory in `DetFull` Mode",
        "",
        "### 2.1 TriCalNet (`DetFull` vs `TSLib` Reference)",
        "",
        "| Epoch | Train Loss (DetFull) | Vali MSE (DetFull) | Test MSE (DetFull) | Vali MSE (TSLib) | Test MSE (TSLib) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    m_tri_det = parsed_cache.get(("Electricity", 720, "TriCalNet", "DetFull"))
    m_tri_ts = parsed_cache.get(("Electricity", 720, "TriCalNet", "TSLib"))
    if m_tri_det and m_tri_ts:
        ts_by_ep = {r["epoch"]: r for r in m_tri_ts["epochs"]}
        for r in m_tri_det["epochs"][:15]:
            ep = r["epoch"]
            ts_r = ts_by_ep.get(ep, {})
            det_mark = " ★" if ep == m_tri_det["best_epoch"] else ""
            ts_mark = " ★" if ep == m_tri_ts["best_epoch"] else ""
            lines.append(
                f"| {ep} | {r['train']:.6f} | {r['vali']:.6f}{det_mark} | {r['test']:.6f} | "
                f"{ts_r.get('vali', float('nan')):.6f}{ts_mark} | {ts_r.get('test', float('nan')):.6f} |"
            )

        # Also note Epochs 16-30 summary (min vali & final epoch 30)
        lines.append("")
        e30_det = m_tri_det["epochs"][-1]
        e30_ts = m_tri_ts["epochs"][-1]
        lines.append(
            f"- **TriCalNet `DetFull`**: Best Vali at **Epoch {m_tri_det['best_epoch']}** "
            f"(Vali MSE = `{m_tri_det['vali_mse']:.6f}`, Test MSE = `{m_tri_det['test_mse']:.4f}`); "
            f"Epoch {e30_det['epoch']} Vali MSE = `{e30_det['vali']:.6f}`, Diagnostic Test MSE = `{e30_det['test']:.4f}`."
        )
        lines.append(
            f"- **TriCalNet `TSLib`**: Best Vali at **Epoch {m_tri_ts['best_epoch']}** "
            f"(Vali MSE = `{m_tri_ts['vali_mse']:.6f}`, Test MSE = `{m_tri_ts['test_mse']:.4f}`); "
            f"Epoch {e30_ts['epoch']} Vali MSE = `{e30_ts['vali']:.6f}`, Diagnostic Test MSE = `{e30_ts['test']:.4f}`."
        )

    lines.extend([
        "",
        "### 2.2 Uncalibrated (XLinear*) (`DetFull` Epochs 1–15)",
        "",
        "| Epoch | Train Loss (DetFull) | Vali MSE (DetFull) | Test MSE (DetFull) | Vali MSE (TSLib) | Test MSE (TSLib) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    m_unc_det = parsed_cache.get(("Electricity", 720, "Uncalibrated", "DetFull"))
    m_unc_ts = parsed_cache.get(("Electricity", 720, "Uncalibrated", "TSLib"))
    if m_unc_det and m_unc_ts:
        ts_by_ep = {r["epoch"]: r for r in m_unc_ts["epochs"]}
        for r in m_unc_det["epochs"][:15]:
            ep = r["epoch"]
            ts_r = ts_by_ep.get(ep, {})
            det_mark = " ★" if ep == m_unc_det["best_epoch"] else ""
            ts_mark = " ★" if ep == m_unc_ts["best_epoch"] else ""
            lines.append(
                f"| {ep} | {r['train']:.6f} | {r['vali']:.6f}{det_mark} | {r['test']:.6f} | "
                f"{ts_r.get('vali', float('nan')):.6f}{ts_mark} | {ts_r.get('test', float('nan')):.6f} |"
            )

    lines.append("")
    lines.append("*(★ denotes the strictly validation-selected best checkpoint epoch.)*")
    out_md = LOG_ROOT / "exp1_val_protocol_summary.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Experiment 1 summary: {out_md}", flush=True)
    return out_md


def write_exp2_report():
    exp2_log = LOG_ROOT / "exp2"
    hd_json = LOG_ROOT / "exp2_high_drift.json"
    hd_data = json.loads(hd_json.read_text(encoding="utf-8")) if hd_json.exists() else {}

    # Exact parameter counts directly from instantiated modules
    def count_params(mod):
        return sum(p.numel() for p in mod.parameters() if p.requires_grad)

    p_cadc_7 = count_params(TriCalNet.CausalAsymmetricCalibrator(7))
    p_cadc_21 = count_params(TriCalNet.CausalAsymmetricCalibrator(21))
    p_dish_7 = count_params(TriCalNet.DishTSCalibrator(96, 7))
    p_dish_21 = count_params(TriCalNet.DishTSCalibrator(96, 21))
    p_san_7_96 = count_params(TriCalNet.SANCalibrator(96, 96, 7, period_len=24, hidden_dim=512))
    p_san_21_96 = count_params(TriCalNet.SANCalibrator(96, 96, 21, period_len=24, hidden_dim=512))
    p_san_7_336 = count_params(TriCalNet.SANCalibrator(96, 336, 7, period_len=24, hidden_dim=512))
    p_san_21_336 = count_params(TriCalNet.SANCalibrator(96, 336, 21, period_len=24, hidden_dim=512))

    lines = [
        "# Experiment 2: Controlled Replacement Comparison of Non-Stationary Normalizers (Table 7 Extension)",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Backbone: TriCalNet (PGB-Block + HAMS-TF + Grouped Adam) | FP32 | `seq_len=96` | `seed=2021` | `deterministic_val=0`",
        "",
        "## Implementation Notes",
        "- **RevIN**: Standard parameter-free reversible instance normalization (`0` trainable params; affine RevIN = `2C` noted in parameter table for reference), matching the Table 7 RevIN control.",
        "- **Dish-TS (AAAI 2023)**: Faithful CONET dual-cone normalization with independent channel-wise linear projections `reduce_mlayer` (`C x L x 2`) predicting `phil` and `phih`, initialized to exact mean-pooling (`1 / L`, official `avg` init) with `eps=1e-5` variance and sign-preserving affine inversion guards.",
        "- **SAN (NeurIPS 2023)**: Faithful `Statistics_prediction` slice-level adaptive normalization partitioning `L=96` into 4 slices of `P=24` (`H=96 -> 4` slices, `H=336 -> 14` slices) with the official channel-shared dual-branch MLP (`hidden=512`, `2C` channel weights). **Training protocol**: 5-epoch warmup of the statistics predictor (`lr=1e-4`, strictly selecting the best warmup state on validation slice-statistics MSE), followed by end-to-end joint fine-tuning with the TriCalNet backbone under HAMS-TF + auxiliary slice-statistics MSE (`weight=0.5`, SAN group LR capped at `1e-4`).",
        "- **CADC (Ours)**: Causal-Asymmetric Distribution Calibrator with channel-wise learnable causal decay (`beta_init=0.75`) and bounded asymmetric output calibration (`kappa=0.2`), strictly `5C` scalar parameters.",
        "",
        "## 1. Exact Trainable Parameter Count of Boundary Normalizers (`L=96`)",
        "",
        "| Normalizer | Formula | Params (`C=7, H=96`) | Params (`C=7, H=336`) | Params (`C=21, H=96`) | Params (`C=21, H=336`) | Ratio vs. CADC (`C=7 / C=21`, `H=96`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **RevIN** (standard / affine) | `0` (`2C` w/ affine) | `0` (`14`) | `0` (`14`) | `0` (`42`) | `0` (`42`) | `0×` (`0.40×`) |",
        f"| **Dish-TS** (CONET) | `2(L+1)C` | `{p_dish_7:,}` | `{p_dish_7:,}` | `{p_dish_21:,}` | `{p_dish_21:,}` | `{p_dish_7/p_cadc_7:.1f}×` / `{p_dish_21/p_cadc_21:.1f}×` |",
        f"| **SAN** (`P=24, hid=512`) | `2((M+L+2N)h + 2h + N) + 2C` | `{p_san_7_96:,}` | `{p_san_7_336:,}` | `{p_san_21_96:,}` | `{p_san_21_336:,}` | `{p_san_7_96/p_cadc_7:.1f}×` / `{p_san_21_96/p_cadc_21:.1f}×` |",
        f"| **CADC (Ours)** | `5C` | **`{p_cadc_7}`** | **`{p_cadc_7}`** | **`{p_cadc_21}`** | **`{p_cadc_21}`** | **`1.0×` / `1.0×`** |",
        "",
        "## 2. Full 6-Setting Controlled Replacement Results (MSE / MAE)",
        "",
        "| Normalizer | ETTh1 (96) | ETTh1 (336) | ETTh2 (96) | ETTh2 (336) | Weather (96) | Weather (336) | **6-Task Avg. (MSE / MAE)** | **Δ vs. CADC (MSE / MAE)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    metrics_table = OrderedDict()
    for norm_name in NORM_VARIANTS:
        safe_norm = norm_name.replace("-", "")
        metrics_table[norm_name] = OrderedDict()
        for ds, h in EXP2_TASKS:
            m = parse_log(exp2_log / f"{ds}_H{h}_{safe_norm}.log")
            metrics_table[norm_name][(ds, h)] = m

    # Find best MSE and MAE per task and overall average
    cadc_mses = [metrics_table["CADC"][k]["test_mse"] for k in EXP2_TASKS if metrics_table["CADC"][k]]
    cadc_maes = [metrics_table["CADC"][k]["test_mae"] for k in EXP2_TASKS if metrics_table["CADC"][k]]
    cadc_avg_mse = sum(cadc_mses) / len(cadc_mses) if cadc_mses else float("nan")
    cadc_avg_mae = sum(cadc_maes) / len(cadc_maes) if cadc_maes else float("nan")

    best_task_mse = {}
    best_task_mae = {}
    for k in EXP2_TASKS:
        vals_mse = [metrics_table[n][k]["test_mse"] for n in NORM_VARIANTS if metrics_table[n][k]]
        vals_mae = [metrics_table[n][k]["test_mae"] for n in NORM_VARIANTS if metrics_table[n][k]]
        best_task_mse[k] = min(vals_mse) if vals_mse else float("inf")
        best_task_mae[k] = min(vals_mae) if vals_mae else float("inf")

    # Compute per-normalizer averages so bolding is strictly objective
    avg_by_norm = {}
    for norm_name in NORM_VARIANTS:
        ms = [metrics_table[norm_name][k]["test_mse"] for k in EXP2_TASKS if metrics_table[norm_name][k]]
        ma = [metrics_table[norm_name][k]["test_mae"] for k in EXP2_TASKS if metrics_table[norm_name][k]]
        if len(ms) == len(EXP2_TASKS):
            avg_by_norm[norm_name] = (sum(ms) / len(ms), sum(ma) / len(ma))
    best_avg_mse = min(v[0] for v in avg_by_norm.values()) if avg_by_norm else float("inf")
    best_avg_mae = min(v[1] for v in avg_by_norm.values()) if avg_by_norm else float("inf")

    for norm_name in NORM_VARIANTS:
        row_cells = [f"**{norm_name}**" if norm_name == "CADC" else norm_name]
        mses, maes = [], []
        for k in EXP2_TASKS:
            m = metrics_table[norm_name][k]
            if m is None:
                row_cells.append("pending")
                continue
            mses.append(m["test_mse"])
            maes.append(m["test_mae"])
            mse_s = f"**{m['test_mse']:.4f}**" if abs(m["test_mse"] - best_task_mse[k]) < 1e-7 else f"{m['test_mse']:.4f}"
            mae_s = f"**{m['test_mae']:.4f}**" if abs(m["test_mae"] - best_task_mae[k]) < 1e-7 else f"{m['test_mae']:.4f}"
            row_cells.append(f"{mse_s} / {mae_s}")

        if len(mses) == len(EXP2_TASKS):
            avg_mse, avg_mae = avg_by_norm[norm_name]
            amse_s = f"**{avg_mse:.4f}**" if abs(avg_mse - best_avg_mse) < 1e-7 else f"{avg_mse:.4f}"
            amae_s = f"**{avg_mae:.4f}**" if abs(avg_mae - best_avg_mae) < 1e-7 else f"{avg_mae:.4f}"
            row_cells.append(f"{amse_s} / {amae_s}")
            if norm_name == "CADC":
                row_cells.append("—")
            else:
                dmse = (avg_mse - cadc_avg_mse) / cadc_avg_mse * 100.0
                dmae = (avg_mae - cadc_avg_mae) / cadc_avg_mae * 100.0
                row_cells.append(f"{dmse:+.2f}% / {dmae:+.2f}%")
        else:
            row_cells.extend(["pending", "pending"])
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "## 3. High-Drift (Top 25%) Stratified Test Evaluation (Zero Additional Training)",
        "",
        "Test windows are partitioned by lookback-to-future mean shift $|\\bar{y}_{\\text{future}} - \\bar{x}_{\\text{lookback}}|$ averaged across variates: **High-Drift** = Top 25% ($\\ge Q_{0.75}$), **Regular** = Remaining 75% ($< Q_{0.75}$).",
        "",
        "| Dataset (H) | Normalizer | High-Drift (Top 25%) MSE | High-Drift (Top 25%) MAE | Regular (75%) MSE | Regular (75%) MAE | All Test MSE | All Test MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for key, disp in [("ETTh1_H336", "ETTh1 (H=336)"), ("Weather_H96", "Weather (H=96)")]:
        if key not in hd_data:
            continue
        models_map = hd_data[key]["models"]
        best_hd_mse = min(v["High-Drift"]["mse"] for v in models_map.values())
        best_hd_mae = min(v["High-Drift"]["mae"] for v in models_map.values())
        for norm_name in NORM_VARIANTS:
            r = models_map[norm_name]
            hd_mse = r["High-Drift"]["mse"]
            hd_mae = r["High-Drift"]["mae"]
            hd_mse_s = f"**{hd_mse:.4f}**" if abs(hd_mse - best_hd_mse) < 1e-7 else f"{hd_mse:.4f}"
            hd_mae_s = f"**{hd_mae:.4f}**" if abs(hd_mae - best_hd_mae) < 1e-7 else f"{hd_mae:.4f}"
            lines.append(
                f"| {disp} | {'**' + norm_name + '**' if norm_name == 'CADC' else norm_name} | "
                f"{hd_mse_s} | {hd_mae_s} | "
                f"{r['Regular']['mse']:.4f} | {r['Regular']['mae']:.4f} | "
                f"{r['All']['mse']:.4f} | {r['All']['mae']:.4f} |"
            )

    if hd_data:
        lines.append("")
        for key, disp in [("ETTh1_H336", "ETTh1 (H=336)"), ("Weather_H96", "Weather (H=96)")]:
            if key in hd_data:
                meta = hd_data[key]["meta"]
                lines.append(
                    f"- **{disp} Window Counts**: Total = `{meta['total_windows']}`, "
                    f"High-Drift (Top 25%, drift $\\ge {meta['q75_threshold']:.4f}$) = `{meta['high_drift_windows']}`, "
                    f"Regular (75%) = `{meta['regular_windows']}`."
                )

    out_md = LOG_ROOT / "exp2_norm_dishts_san_summary.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Experiment 2 summary: {out_md}", flush=True)
    return out_md


def main():
    parser = argparse.ArgumentParser(description="AEI Review-Defense Micro-Experiments Orchestrator")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["exp1_light", "exp1_heavy", "exp1", "exp2", "eval_high_drift", "report", "all"],
    )
    parser.add_argument("--gpus", type=str, default="0,1,2,3")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.stage == "exp1_light":
        run_exp1(gpu_ids, force=args.force, subset="light")
    elif args.stage == "exp1_heavy":
        run_exp1(gpu_ids, force=args.force, subset="heavy")
    elif args.stage == "exp1":
        run_exp1(gpu_ids, force=args.force, subset="all")
        write_exp1_report()
    elif args.stage == "exp2":
        run_exp2(gpu_ids, force=args.force)
        eval_high_drift(gpu_id=gpu_ids[0])
        write_exp2_report()
    elif args.stage == "eval_high_drift":
        eval_high_drift(gpu_id=gpu_ids[0])
    elif args.stage == "report":
        write_exp1_report()
        write_exp2_report()
    elif args.stage == "all":
        run_exp1(gpu_ids, force=args.force, subset="all")
        write_exp1_report()
        run_exp2(gpu_ids, force=args.force)
        eval_high_drift(gpu_id=gpu_ids[0])
        write_exp2_report()


if __name__ == "__main__":
    main()
