import argparse
import random
import numpy as np
import torch
from exp.exp_tricalnet import Exp_TriCalNet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TriCalNet: Tri-Level Calibrated Dual-Stream Network for LTSF")

    # Reproducibility & run status
    parser.add_argument("--seed", type=int, default=2021, help="random seed (default: 2021)")
    parser.add_argument("--is_training", type=int, default=1, help="1: train and evaluate, 0: evaluate only")
    parser.add_argument("--model_id", type=str, required=True, help="experiment identifier")
    parser.add_argument("--model", type=str, default="TriCalNet", help="model name (default: TriCalNet)")

    # Dataset configuration
    parser.add_argument("--data", type=str, required=True, help="dataset key: ETTh1, ETTh2, ETTm1, ETTm2, custom")
    parser.add_argument("--root_path", type=str, default="./dataset/", help="root directory of CSV files")
    parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="CSV filename")
    parser.add_argument("--features", type=str, default="M", choices=["M", "S", "MS"], help="forecasting task")
    parser.add_argument("--target", type=str, default="OT", help="target column for S/MS")
    parser.add_argument("--freq", type=str, default="h", help="time feature frequency")
    parser.add_argument("--embed", type=str, default="timeF", help="time encoding type")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="checkpoint directory")

    # Forecasting horizon
    parser.add_argument("--seq_len", type=int, default=96, help="lookback window length L")
    parser.add_argument("--label_len", type=int, default=48, help="decoder start token length")
    parser.add_argument("--pred_len", type=int, default=96, help="forecast horizon H")
    parser.add_argument("--enc_in", type=int, default=7, help="number of variates C")

    # Core dual-stream dimensions & dropout
    parser.add_argument("--d_model", type=int, default=128, help="latent embedding dimension D")
    parser.add_argument("--t_ff", type=int, default=512, help="TGM hidden dimension")
    parser.add_argument("--c_ff", type=int, default=7, help="VGM hidden dimension")
    parser.add_argument("--embed_dropout", type=float, default=0.0, help="embedding dropout rate")
    parser.add_argument("--t_dropout", type=float, default=0.0, help="TGM dropout rate")
    parser.add_argument("--c_dropout", type=float, default=0.0, help="VGM dropout rate")
    parser.add_argument("--head_dropout", type=float, default=0.2, help="shared head dropout rate")
    parser.add_argument("--usenorm", type=int, default=1, help="1: enable boundary normalization")

    # TriCalNet dedicated hyperparameters (fixed globally across all 7 benchmarks)
    parser.add_argument("--act_type", type=str, default="gelu", help="gating activation: gelu (TriCalNet) or relu")
    parser.add_argument("--use_cadc", type=int, default=1, help="1: enable CADC, 0: standard RevIN")
    parser.add_argument(
        "--norm_type",
        type=str,
        default="",
        choices=["", "cadc", "revin", "dishts", "san"],
        help="boundary normalizer override: cadc | revin | dishts | san (empty: cadc if use_cadc=1 else revin)",
    )
    parser.add_argument("--san_period_len", type=int, default=24, help="SAN temporal slice length P (default: 24)")
    parser.add_argument("--san_hidden", type=int, default=512, help="SAN statistics predictor MLP hidden width")
    parser.add_argument("--san_pretrain_epochs", type=int, default=5, help="SAN statistics network warmup epochs")
    parser.add_argument("--san_station_lr", type=float, default=1e-4, help="SAN statistics network warmup LR")
    parser.add_argument("--san_joint_train", type=int, default=1, help="1: jointly fine-tune SAN in stage 2, 0: freeze after warmup")
    parser.add_argument("--san_aux_loss_w", type=float, default=0.5, help="SAN slice-statistics auxiliary MSE weight during joint training")
    parser.add_argument("--cadc_beta_init", type=float, default=0.75, help="CADC initial causal decay beta_init")
    parser.add_argument("--corr_prior_tau", type=float, default=2.0, help="CorrPrior cosine temperature tau (0=off)")
    parser.add_argument("--stream_balance", type=int, default=1, help="1: enable dual-stream magnitude rebalancing")
    parser.add_argument("--head_res_rank", type=int, default=16, help="shared-dropout low-rank residual bottleneck r")
    parser.add_argument("--use_hams_tf", type=int, default=1, help="1: enable HAMS-TF objective, 0: pure MSE")
    parser.add_argument("--hal_alpha", type=float, default=0.35, help="HAMS-TF temporal SmoothL1 base weight alpha_0")
    parser.add_argument("--hal_delta", type=float, default=0.5, help="HAMS-TF SmoothL1 base threshold delta_0")
    parser.add_argument("--freq_loss_w", type=float, default=7.0, help="HAMS-TF three-scale ortho-rFFT weight lambda_freq")

    # Optimization protocol
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--itr", type=int, default=1, help="number of runs")
    parser.add_argument("--train_epochs", type=int, default=30, help="maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="mini-batch size")
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--learning_rate", type=float, default=0.0005, help="base Adam learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="backbone weight decay")
    parser.add_argument("--res_lr_scale", type=float, default=0.1, help="LR scale for low-rank residual head")
    parser.add_argument("--res_wd", type=float, default=1e-3, help="weight decay for residual head weight matrices")
    parser.add_argument("--grad_clip", type=float, default=0.10, help="global gradient L2 norm clip threshold")
    parser.add_argument("--lradj", type=str, default="type3", help="learning rate decay schedule")
    parser.add_argument("--pct_start", type=float, default=0.3, help="OneCycleLR warmup fraction")
    parser.add_argument("--des", type=str, default="Exp", help="experiment description tag")

    # Runtime & device options
    parser.add_argument("--deterministic_val", type=int, default=0, help="1: full deterministic validation (shuffle=False, drop_last=False, element-weighted MSE)")
    parser.add_argument("--log_test_per_epoch", type=int, default=0, help="1: log diagnostic test MSE per epoch even when fast_log=1 (never used for model selection)")
    parser.add_argument("--fast_log", type=int, default=0, help="1: GPU-resident fast loader (numerically identical)")
    parser.add_argument("--skip_save_artifacts", type=int, default=0, help="1: skip saving pred.npy/pdf")
    parser.add_argument("--use_gpu", type=bool, default=True, help="use CUDA GPU if available")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device id")
    parser.add_argument("--use_multi_gpu", action="store_true", default=False, help="enable DataParallel")
    parser.add_argument("--devices", type=str, default="0,1,2,3", help="comma-separated GPU ids")
    parser.add_argument("--test_flop", action="store_true", default=False, help="profile FLOPs and exit")
    return parser


def main():
    args = build_parser().parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if args.use_gpu and args.use_multi_gpu:
        args.device_ids = [int(d) for d in args.devices.replace(" ", "").split(",")]
        args.gpu = args.device_ids[0]

    for ii in range(args.itr):
        setting = (
            f"{args.model_id}_{args.model}_{args.data}_ft{args.features}_"
            f"sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_{args.des}_{ii}_s{args.seed}"
        )
        exp = Exp_TriCalNet(args)
        if args.is_training:
            print(f">>>>>>> start training : {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>")
            exp.train(setting)
            print(f">>>>>>> testing : {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            exp.test(setting)
        else:
            print(f">>>>>>> testing : {setting} <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            exp.test(setting, test=1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
