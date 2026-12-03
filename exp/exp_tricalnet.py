import copy
import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import TriCalNet
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop

warnings.filterwarnings("ignore")


class HAMSTFLoss(nn.Module):
    """
    Horizon-Adaptive Multi-Scale Time-Frequency Objective (HAMS-TF, Eqs. 16-20).
    Active solely during training; zero spectral overhead at inference.
    """

    def __init__(
        self,
        pred_len: int,
        alpha_0: float = 0.35,
        delta_0: float = 0.5,
        lambda_freq: float = 7.0,
        use_hams_tf: bool = True,
    ):
        super().__init__()
        self.pred_len = int(pred_len)
        self.use_hams_tf = bool(use_hams_tf)
        self.lambda_freq = float(lambda_freq)
        self.mse_fn = nn.MSELoss()

        if self.use_hams_tf:
            rho = (float(self.pred_len) / 96.0) ** 0.5
            self.alpha_h = max(0.25, float(alpha_0) / (rho ** 0.5))
            self.delta_h = min(1.0, float(delta_0) * rho)
            self.sl1_fn = nn.SmoothL1Loss(beta=self.delta_h)

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        if not self.use_hams_tf:
            return self.mse_fn(pred, true)

        # Horizon-adaptive hybrid temporal loss (Eqs. 16-18)
        loss_time = (1.0 - self.alpha_h) * self.mse_fn(pred, true) + self.alpha_h * self.sl1_fn(pred, true)

        if self.lambda_freq <= 0.0:
            return loss_time

        # Three-scale orthonormal rFFT complex-spectrum alignment (Eqs. 19-20)
        b, h, c = pred.shape
        e1 = torch.abs(
            torch.fft.rfft(pred, dim=1, norm="ortho") - torch.fft.rfft(true, dim=1, norm="ortho")
        ).mean()
        e2 = torch.abs(
            torch.fft.rfft(pred.reshape(b, 2, h // 2, c), dim=2, norm="ortho")
            - torch.fft.rfft(true.reshape(b, 2, h // 2, c), dim=2, norm="ortho")
        ).mean()
        e3 = torch.abs(
            torch.fft.rfft(pred.reshape(b, 4, h // 4, c), dim=2, norm="ortho")
            - torch.fft.rfft(true.reshape(b, 4, h // 4, c), dim=2, norm="ortho")
        ).mean()

        return loss_time + self.lambda_freq * (0.55 * e1 + 0.25 * e2 + 0.20 * e3)


class Exp_TriCalNet(Exp_Basic):
    """Training, validation, and evaluation runner for TriCalNet."""

    def __init__(self, args):
        super().__init__(args)

    def _build_model(self):
        model_dict = {"TriCalNet": TriCalNet}
        model = model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag: str):
        return data_provider(self.args, flag)

    def _raw_model(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _split_param_groups(self):
        """
        Stabilized parameter-grouped Adam protocol (Section 3.5):
        - Backbone & 1D calibration scalars: 1.0 * lr, wd = 0
        - Low-rank residual head matrices (W_down, W_up): 0.1 * lr, wd = 1e-3
        - Low-rank residual head biases & gate gamma_res: 0.1 * lr, wd = 0
        - SAN statistics predictor (only when norm_type == 'san' and san_joint_train == 1): station_lr scale
        """
        core_params = []
        res_decay_params = []
        res_nodecay_params = []
        san_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("san.") or ".san." in name:
                san_params.append(param)
            elif "res_head" in name:
                is_1d_or_scalar = param.ndim <= 1 or param.numel() <= 16 or name.endswith(".bias")
                if is_1d_or_scalar:
                    res_nodecay_params.append(param)
                else:
                    res_decay_params.append(param)
            else:
                core_params.append(param)
        return core_params, res_decay_params, res_nodecay_params, san_params

    def _select_optimizer(self):
        wd = getattr(self.args, "weight_decay", 0.0)
        core_params, res_decay, res_nodecay, san_params = self._split_param_groups()
        res_lr_scale = getattr(self.args, "res_lr_scale", 0.1)
        res_wd = getattr(self.args, "res_wd", 1e-3)

        if len(res_decay) > 0 or len(res_nodecay) > 0 or len(san_params) > 0:
            param_groups = [
                {"params": core_params, "lr": self.args.learning_rate, "weight_decay": wd, "lr_scale": 1.0}
            ]
            if len(res_decay) > 0:
                param_groups.append(
                    {
                        "params": res_decay,
                        "lr": self.args.learning_rate * res_lr_scale,
                        "weight_decay": res_wd,
                        "lr_scale": res_lr_scale,
                    }
                )
            if len(res_nodecay) > 0:
                param_groups.append(
                    {
                        "params": res_nodecay,
                        "lr": self.args.learning_rate * res_lr_scale,
                        "weight_decay": 0.0,
                        "lr_scale": res_lr_scale,
                    }
                )
            if len(san_params) > 0:
                san_lr = float(getattr(self.args, "san_station_lr", 1e-4))
                san_lr_scale = min(1.0, san_lr / max(1e-12, float(self.args.learning_rate)))
                param_groups.append(
                    {
                        "params": san_params,
                        "lr": self.args.learning_rate * san_lr_scale,
                        "weight_decay": 0.0,
                        "lr_scale": san_lr_scale,
                    }
                )
            return optim.Adam(param_groups, lr=self.args.learning_rate, weight_decay=wd)

        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=wd)

    def _select_criterion(self):
        return HAMSTFLoss(
            pred_len=self.args.pred_len,
            alpha_0=getattr(self.args, "hal_alpha", 0.35),
            delta_0=getattr(self.args, "hal_delta", 0.5),
            lambda_freq=getattr(self.args, "freq_loss_w", 7.0),
            use_hams_tf=bool(getattr(self.args, "use_hams_tf", 1)),
        )

    def _can_use_gpu_fast_loader(self, dataset):
        return (
            getattr(self.args, "fast_log", 0) == 1
            and self.args.use_gpu
            and hasattr(dataset, "data_x")
            and hasattr(dataset, "data_y")
        )

    def _prepare_gpu_dataset(self, dataset):
        cache = getattr(dataset, "_gpu_fast_cache", None)
        if cache is not None and cache["device"] == self.device:
            return cache
        dx = torch.as_tensor(np.ascontiguousarray(dataset.data_x, dtype=np.float32), device=self.device)
        dy = dx if (dataset.data_y is dataset.data_x) else torch.as_tensor(
            np.ascontiguousarray(dataset.data_y, dtype=np.float32), device=self.device
        )
        x_off = torch.arange(self.args.seq_len, device=self.device, dtype=torch.long)
        y_off = torch.arange(self.args.seq_len, self.args.seq_len + self.args.pred_len, device=self.device, dtype=torch.long)
        cache = {"device": self.device, "dx": dx, "dy": dy, "x_off": x_off, "y_off": y_off}
        dataset._gpu_fast_cache = cache
        return cache

    def _iter_gpu_batches(self, dataset, shuffle: bool, drop_last: bool = True):
        cache = self._prepare_gpu_dataset(dataset)
        n = len(dataset)
        bs = self.args.batch_size
        if shuffle:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(n, generator=gen)
        else:
            perm = torch.arange(n)
        dx, dy, x_off, y_off = cache["dx"], cache["dy"], cache["x_off"], cache["y_off"]
        if drop_last:
            num_batches = n // bs
            batches = perm[: num_batches * bs].view(num_batches, bs).to(self.device)
            for i in range(num_batches):
                idx = batches[i].unsqueeze(1)
                yield dx[idx + x_off], dy[idx + y_off]
        else:
            perm_gpu = perm.to(self.device)
            for start in range(0, n, bs):
                idx = perm_gpu[start : start + bs].unsqueeze(1)
                yield dx[idx + x_off], dy[idx + y_off]

    def _vali_san_stats(self, san_module, vali_data, vali_loader, use_gpu_fast: bool) -> float:
        san_module.eval()
        f_dim = -1 if self.args.features == "MS" else 0
        det_val = getattr(self.args, "deterministic_val", 0) == 1
        losses = []
        with torch.no_grad():
            if use_gpu_fast:
                batch_iter = self._iter_gpu_batches(
                    vali_data, shuffle=(not det_val), drop_last=(not det_val)
                )
                for batch_x, batch_y in batch_iter:
                    if f_dim != 0:
                        batch_y = batch_y[:, :, f_dim:]
                    _, stats_pred = san_module.encode(batch_x)
                    losses.append(san_module.compute_stat_loss(batch_y, stats_pred).item())
            else:
                for batch_x, batch_y, _, _ in vali_loader:
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)[:, -self.args.pred_len :, f_dim:]
                    _, stats_pred = san_module.encode(batch_x)
                    losses.append(san_module.compute_stat_loss(batch_y, stats_pred).item())
        san_module.train()
        return float(np.mean(losses)) if losses else 0.0

    def _pretrain_san(self, train_data, train_loader, vali_data, vali_loader, use_gpu_fast: bool):
        raw_model = self._raw_model()
        if not hasattr(raw_model, "san"):
            return
        pretrain_epochs = int(getattr(self.args, "san_pretrain_epochs", 5))
        if pretrain_epochs <= 0:
            return
        san_lr = float(getattr(self.args, "san_station_lr", 1e-4))
        san_optim = optim.Adam(raw_model.san.parameters(), lr=san_lr)
        f_dim = -1 if self.args.features == "MS" else 0

        best_val_stat = float("inf")
        best_state = copy.deepcopy(raw_model.san.state_dict())

        for ep in range(pretrain_epochs):
            raw_model.san.train()
            t0 = time.time()
            tr_losses = []
            batch_iter = (
                self._iter_gpu_batches(train_data, shuffle=True, drop_last=True)
                if use_gpu_fast
                else train_loader
            )
            for batch_item in batch_iter:
                san_optim.zero_grad(set_to_none=True)
                if use_gpu_fast:
                    batch_x, batch_y = batch_item
                    if f_dim != 0:
                        batch_y = batch_y[:, :, f_dim:]
                else:
                    batch_x, batch_y, _, _ = batch_item
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)[:, -self.args.pred_len :, f_dim:]
                _, stats_pred = raw_model.san.encode(batch_x)
                loss = raw_model.san.compute_stat_loss(batch_y, stats_pred)
                loss.backward()
                san_optim.step()
                tr_losses.append(loss.item())

            val_stat = self._vali_san_stats(raw_model.san, vali_data, vali_loader, use_gpu_fast)
            if val_stat < best_val_stat:
                best_val_stat = val_stat
                best_state = copy.deepcopy(raw_model.san.state_dict())
            print(
                f"SAN Pretrain Epoch: {ep + 1:2d}/{pretrain_epochs} | "
                f"Train Stat Loss: {float(np.mean(tr_losses)):.7f} Vali Stat Loss: {val_stat:.7f} | "
                f"Time: {time.time() - t0:.2f}s"
            )

        raw_model.san.load_state_dict(best_state)
        print(f"Loaded best SAN warmup checkpoint (Best Vali Stat MSE: {best_val_stat:.6f})")
        if int(getattr(self.args, "san_joint_train", 1)) == 0:
            raw_model.san.requires_grad_(False)
            print("SAN statistics predictor frozen for Stage 2 backbone training.")

    def vali(self, vali_data, vali_loader, is_test: bool = False):
        self.model.eval()
        f_dim = -1 if self.args.features == "MS" else 0
        det_val = (not is_test) and (getattr(self.args, "deterministic_val", 0) == 1)
        if self._can_use_gpu_fast_loader(vali_data):
            if det_val:
                sq_err_sum = torch.zeros((), device=self.device, dtype=torch.float64)
                total_elems = 0
                with torch.no_grad():
                    for batch_x, batch_y in self._iter_gpu_batches(vali_data, shuffle=False, drop_last=False):
                        outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                        if f_dim != 0:
                            batch_y = batch_y[:, :, f_dim:]
                        diff = outputs - batch_y
                        sq_err_sum += (diff * diff).sum(dtype=torch.float64)
                        total_elems += diff.numel()
                self.model.train()
                return (sq_err_sum / max(1, total_elems)).item()

            loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
            num_batches = 0
            shuffle_flag = False if is_test else True
            with torch.no_grad():
                for batch_x, batch_y in self._iter_gpu_batches(vali_data, shuffle=shuffle_flag, drop_last=True):
                    outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                    if f_dim != 0:
                        batch_y = batch_y[:, :, f_dim:]
                    diff = outputs - batch_y
                    loss_sum += torch.mean(diff * diff, dtype=torch.float64)
                    num_batches += 1
            self.model.train()
            return (loss_sum / max(1, num_batches)).item()

        if det_val:
            sq_err_sum = 0.0
            total_elems = 0
            with torch.no_grad():
                for batch_x, batch_y, _, _ in vali_loader:
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float()[:, -self.args.pred_len :, f_dim:]
                    outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                    diff = outputs.detach().cpu() - batch_y.detach().cpu()
                    sq_err_sum += float((diff * diff).sum(dtype=torch.float64).item())
                    total_elems += diff.numel()
            self.model.train()
            return sq_err_sum / max(1, total_elems)

        total_loss = []
        mse_eval = nn.MSELoss()
        with torch.no_grad():
            for batch_x, batch_y, _, _ in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()[:, -self.args.pred_len :, f_dim:]
                outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                total_loss.append(mse_eval(outputs.detach().cpu(), batch_y.detach().cpu()).item())
        self.model.train()
        return float(np.average(total_loss))

    def train(self, setting: str):
        fast_log = getattr(self.args, "fast_log", 0) == 1
        log_test_per_epoch = getattr(self.args, "log_test_per_epoch", 0) == 1
        need_test_during_train = (not fast_log) or log_test_per_epoch

        train_data, train_loader = self._get_data(flag="train")
        vali_data, vali_loader = self._get_data(flag="val")
        test_data, test_loader = self._get_data(flag="test") if need_test_during_train else (None, None)

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        use_gpu_fast = self._can_use_gpu_fast_loader(train_data)
        if use_gpu_fast:
            self._prepare_gpu_dataset(train_data)
            self._prepare_gpu_dataset(vali_data)
            if test_data is not None:
                self._prepare_gpu_dataset(test_data)

        # Stage-1 warmup strictly for SAN when enabled (no-op for CADC / RevIN / Dish-TS)
        raw_model = self._raw_model()
        is_san = hasattr(raw_model, "san")
        if is_san:
            self._pretrain_san(train_data, train_loader, vali_data, vali_loader, use_gpu_fast)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        max_lr = [pg["lr"] for pg in model_optim.param_groups] if len(model_optim.param_groups) > 1 else self.args.learning_rate
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=max_lr,
        )

        grad_clip_val = getattr(self.args, "grad_clip", 0.10)
        f_dim = -1 if self.args.features == "MS" else 0
        san_aux_w = float(getattr(self.args, "san_aux_loss_w", 0.5)) if (
            is_san and int(getattr(self.args, "san_joint_train", 1)) == 1
        ) else 0.0
        best_epoch = 0

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_losses = []
            train_loss_gpu = torch.zeros((), device=self.device) if fast_log else None
            self.model.train()
            epoch_time = time.time()

            batch_iter = (
                self._iter_gpu_batches(train_data, shuffle=True, drop_last=True)
                if use_gpu_fast
                else train_loader
            )
            for batch_item in batch_iter:
                iter_count += 1
                model_optim.zero_grad(set_to_none=True)
                if use_gpu_fast:
                    batch_x, batch_y = batch_item
                    if f_dim != 0:
                        batch_y = batch_y[:, :, f_dim:]
                else:
                    batch_x, batch_y, _, _ = batch_item
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)[:, -self.args.pred_len :, f_dim:]

                if san_aux_w > 0.0:
                    outputs, san_stats = self.model(batch_x, return_san_stats=True)
                    outputs = outputs[:, -self.args.pred_len :, f_dim:]
                    loss = criterion(outputs, batch_y) + san_aux_w * raw_model.san.compute_stat_loss(batch_y, san_stats)
                else:
                    outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                    loss = criterion(outputs, batch_y)

                if fast_log:
                    train_loss_gpu += loss.detach()
                else:
                    train_losses.append(loss.item())

                loss.backward()
                if grad_clip_val > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_val)
                model_optim.step()

                if self.args.lradj == "TST":
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            train_loss = float(train_loss_gpu.item() / max(1, iter_count)) if fast_log else float(np.average(train_losses))
            vali_loss = self.vali(vali_data, vali_loader, is_test=False)
            test_loss = self.vali(test_data, test_loader, is_test=True) if need_test_during_train else -1.0

            print(
                f"Epoch: {epoch + 1:2d}, Steps: {train_steps} | "
                f"Train Loss: {train_loss:.7f} Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f} | "
                f"Time: {time.time() - epoch_time:.2f}s"
            )
            early_stopping(vali_loss, self.model, path)
            if early_stopping.counter == 0:
                best_epoch = epoch + 1
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != "TST":
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
                if len(model_optim.param_groups) > 1:
                    base_lr = model_optim.param_groups[0]["lr"]
                    for pg in model_optim.param_groups:
                        pg["lr"] = base_lr * pg.get("lr_scale", 1.0)

        self.best_epoch = best_epoch
        self.best_vali_mse = float(early_stopping.val_loss_min)
        print(f"Best Epoch: {self.best_epoch} | Best Vali MSE: {self.best_vali_mse:.6f}")
        best_model_path = os.path.join(path, "checkpoint.pth")
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test(self, setting: str, test: int = 0):
        test_data, test_loader = self._get_data(flag="test")
        skip_save = getattr(self.args, "skip_save_artifacts", 0) == 1

        if test:
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, "checkpoint.pth")))

        preds, trues = [], []
        if not skip_save:
            folder_path = os.path.join("./test_results", setting)
            os.makedirs(folder_path, exist_ok=True)

        self.model.eval()
        use_gpu_fast_test = skip_save and self._can_use_gpu_fast_loader(test_data)
        f_dim = -1 if self.args.features == "MS" else 0
        with torch.no_grad():
            if use_gpu_fast_test:
                for batch_x, batch_y in self._iter_gpu_batches(test_data, shuffle=False, drop_last=True):
                    outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                    if f_dim != 0:
                        batch_y = batch_y[:, :, f_dim:]
                    preds.append(outputs.detach().cpu().numpy())
                    trues.append(batch_y.detach().cpu().numpy())
            else:
                for i, (batch_x, batch_y, _, _) in enumerate(test_loader):
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float()[:, -self.args.pred_len :, f_dim:]
                    outputs = self.model(batch_x)[:, -self.args.pred_len :, f_dim:]
                    pred_np = outputs.detach().cpu().numpy()
                    true_np = batch_y.detach().cpu().numpy()
                    preds.append(pred_np)
                    trues.append(true_np)
                    if not skip_save and i % 20 == 0:
                        inp_np = batch_x.detach().cpu().numpy()
                        gt = np.concatenate((inp_np[0, :, -1], true_np[0, :, -1]), axis=0)
                        pd = np.concatenate((inp_np[0, :, -1], pred_np[0, :, -1]), axis=0)
                        visual(gt, pd, os.path.join(folder_path, f"{i}.pdf"))

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            return

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        mae, mse, rmse, mape, mspe, rse, corr, nse, kge, r2 = metric(preds, trues)
        print(f"mse:{mse}, mae:{mae}, nse:{nse}, kge:{kge}, mape:{mape}")
        print(
            f"SUMMARY_METRICS: vali_mse={getattr(self, 'best_vali_mse', -1.0):.6f} "
            f"test_mse={float(mse):.6f} test_mae={float(mae):.6f}"
        )

        if not skip_save:
            res_dir = os.path.join("./results", setting)
            os.makedirs(res_dir, exist_ok=True)
            np.save(os.path.join(res_dir, "pred.npy"), preds)
            with open("result.txt", "a", encoding="utf-8") as f:
                f.write(f"{setting}\n")
                if hasattr(self, "best_vali_mse"):
                    f.write(f"Best Vali MSE: {self.best_vali_mse:.6f}, ")
                f.write(f"mse:{mse}, mae:{mae}, rse:{rse}\n\n")
