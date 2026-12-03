# TriCalNet: Tri-Level Calibrated Dual-Stream Network for Non-Stationary Multivariate Time Series Forecasting

Official PyTorch implementation of **TriCalNet** (*"TriCalNet: Tri-level calibrated dual-stream network for non-stationary multivariate time series forecasting"*).

## Overview

TriCalNet resolves three coupled structural mismatches in lightweight dual-gating linear forecasters—non-stationary boundary drift, dual-stream representation and magnitude imbalance, and pure time-domain supervision bias—through three cohesive components:

- **CADC (`CausalAsymmetricCalibrator`)**: Couples channel-wise learnable causal exponential encoding with bounded $\tanh$-gated asymmetric recalibration using only $5C$ scalar parameters.
- **PGB-Block (`PriorGuidedBalancedBlock`)**: Combines a parameter-free intra-window cosine correlation prior, smooth GELU dual gating (`SmoothGatingUnit`) with learnable dual-stream magnitude rebalancing, and a zero-initialized low-rank residual head bound to the exact dropout mask of the linear head.
- **HAMS-TF (`HAMSTFLoss`)**: Pairs horizon-adaptive robust temporal supervision with three-scale orthonormal Fourier complex-spectrum alignment exclusively during training, incurring **zero test-time FFT overhead**.

---

## 1. Repository Structure

```text
TriCalNet/
├── run.py                            # Single-task training & evaluation entry point
├── run_benchmark.py                  # Full 7-benchmark x 4-horizon benchmark runner
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
├── models/
│   └── TriCalNet.py                  # CADC, PGB-Block, SmoothGatingUnit, TriCalNet Model
├── exp/
│   ├── exp_basic.py                  # Base experiment interface
│   └── exp_tricalnet.py              # HAMSTFLoss, grouped Adam, training & evaluation loop
├── data_provider/
│   ├── data_factory.py               # Dataset factory
│   └── data_loader.py                # Chronological splits & train-only z-score scaling
├── utils/
│   ├── masking.py, metrics.py, timefeatures.py, tools.py
└── scripts/
    └── run_tricalnet_main.sh         # One-command 7-benchmark reproduction script
```

---

## 2. Environment Setup

```bash
conda create -n tricalnet python=3.10 -y
conda activate tricalnet
pip install -r requirements.txt
```

All main experiments in the paper were executed in FP32 precision with PyTorch 2.6.0 (`seed = 2021`).

---

## 3. Dataset Preparation

Download the seven standard multivariate LTSF benchmarks from public repositories ([Time-Series-Library](https://github.com/thuml/Time-Series-Library) / [ETDataset](https://github.com/zhouhaoyi/ETDataset)) and place the CSV files under `./dataset/`:

```text
./dataset/
├── ETTh1.csv
├── ETTh2.csv
├── ETTm1.csv
├── ETTm2.csv
├── weather.csv
├── electricity.csv
└── traffic.csv
```

---

## 4. Global Fixed Module Hyperparameters

TriCalNet uses a single fixed set of module hyperparameters across all seven benchmarks and four horizons (`L = 96`, `H in {96, 192, 336, 720}`):

| TriCalNet Module | Hyperparameters / Default CLI Flags |
| --- | --- |
| **CADC** | `--use_cadc 1 --cadc_beta_init 0.75` ($\kappa=0.2$) |
| **PGB-Block** | `--act_type gelu --corr_prior_tau 2.0 --stream_balance 1 --head_res_rank 16` |
| **HAMS-TF** | `--use_hams_tf 1 --hal_alpha 0.35 --hal_delta 0.5 --freq_loss_w 7.0` |
| **Grouped Adam** | `--res_lr_scale 0.1 --res_wd 1e-3 --grad_clip 0.10` |

---

## 5. Reproducing the Main Experiments

### Full 7-Benchmark x 4-Horizon Suite (28 Settings)

```bash
# Run TriCalNet across all 7 benchmarks x 4 horizons (seed=2021)
bash scripts/run_tricalnet_main.sh

# Run a single benchmark (e.g., ETTh1)
bash scripts/run_tricalnet_main.sh ETTh1

# Run custom subset or compare against uncalibrated dual-gate control
python -u run_benchmark.py --datasets ETTh1,Weather --horizons 96,192,336,720 --variants TriCalNet,Uncalibrated --seed 2021
```

Summary tables are automatically written to `logs/tricalnet_benchmark/BENCHMARK_SUMMARY_s2021.md`.

### Single-Task Example (`ETTh1`, `L = 96`, `H = 96`, `seed = 2021`)

```bash
python -u run.py \
  --seed 2021 --is_training 1 \
  --root_path ./dataset/ --data_path ETTh1.csv \
  --model_id ETTh1_96_96 --model TriCalNet --data ETTh1 --features M \
  --seq_len 96 --pred_len 96 --enc_in 7 \
  --d_model 128 --t_ff 512 --c_ff 7 \
  --t_dropout 0.0 --c_dropout 0.0 --head_dropout 0.2 --embed_dropout 0.0 \
  --patience 10 --train_epochs 30 --batch_size 128 --learning_rate 0.0005
```

---

## 6. Main Benchmark Results (4-Horizon Average, `L = 96`, `seed = 2021`)

| Benchmark | TriCalNet MSE | TriCalNet MAE |
| --- | :---: | :---: |
| ETTh1 | **0.4234** | **0.4261** |
| ETTh2 | **0.3566** | **0.3860** |
| ETTm1 | **0.3676** | **0.3837** |
| ETTm2 | **0.2674** | **0.3122** |
| Weather | **0.2359** | **0.2629** |
| Electricity | **0.1675** | **0.2589** |
| Traffic | **0.4655** | **0.2956** |
| **7-Dataset Avg.** | **0.3263** | **0.3322** |

---

## 7. Acknowledgment & License

We appreciate the open-source time series forecasting community—including [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [PatchTST](https://github.com/yuqinie98/PatchTST)—for standardizing public benchmark data loaders and evaluation protocols.

This project is released under the MIT License (see `LICENSE`).
