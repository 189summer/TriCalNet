import math
import torch
from torch import nn
import torch.nn.functional as F


def _build_activation(act_type: str) -> nn.Module:
    act = (act_type or "gelu").lower()
    if act == "gelu":
        return nn.GELU()
    if act == "silu":
        return nn.SiLU()
    if act == "mish":
        return nn.Mish()
    return nn.ReLU()


class SmoothGatingUnit(nn.Module):
    """Smooth gating MLP block used in both TGM and VGM (Eq. 10)."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0, act_type: str = "gelu"):
        super().__init__()
        self.dim = dim
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            _build_activation(act_type),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class PriorGuidedBalancedBlock(nn.Module):
    """Prior-Guided Balanced Dual-Stream Block (PGB-Block, Eqs. 7-13)."""

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        num_variates: int,
        t_ff: int,
        c_ff: int,
        t_dropout: float,
        c_dropout: float,
        embed_dropout: float,
        act_type: str = "gelu",
    ):
        super().__init__()
        self.d_model = d_model
        self.num_variates = num_variates

        self.projection = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.Dropout(embed_dropout),
        )
        self.glob_token = nn.Parameter(torch.ones(1, num_variates, d_model))
        self.tgm = SmoothGatingUnit(2 * d_model, t_ff, t_dropout, act_type=act_type)
        self.vgm = SmoothGatingUnit(2 * num_variates, c_ff, c_dropout, act_type=act_type)

    def forward(
        self,
        x: torch.Tensor,
        corr_prior_tau: float = 2.0,
        corr_prior_gamma: torch.Tensor = None,
        stream_endo_scale: torch.Tensor = None,
        stream_glob_scale: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, L) channel-first normalized lookback series.
        Returns:
            (B, C, 2*D) balanced dual-stream representation.
        """
        b = x.shape[0]
        emb = self.projection(x)  # (B, C, D)
        glob = self.glob_token.repeat(b, 1, 1)  # (B, C, D)

        # Correlation-prior global token enrichment (Eqs. 7-9); bypassed for C=1
        if self.num_variates > 1 and corr_prior_tau > 0.0 and corr_prior_gamma is not None:
            x_unit = F.normalize(x, p=2, dim=-1)
            sim = torch.matmul(x_unit, x_unit.transpose(-1, -2)) * float(corr_prior_tau)
            eye_mask = torch.eye(self.num_variates, device=x.device, dtype=torch.bool).unsqueeze(0)
            sim = sim.masked_fill(eye_mask, -1e9)
            attn_prior = torch.softmax(sim, dim=-1)
            glob = glob + corr_prior_gamma * torch.matmul(attn_prior, emb)

        # Temporal Gating Module (Eq. 11)
        z_in = torch.cat([emb, glob], dim=-1)  # (B, C, 2D)
        tgm_out = self.tgm(z_in)
        h_endo = tgm_out[:, :, : self.d_model]
        h_glob = tgm_out[:, :, self.d_model :]

        # Variate Gating Module (Eq. 12)
        u_var = torch.cat([emb, h_glob], dim=1)  # (B, 2C, D)
        vgm_out = self.vgm(u_var.permute(0, 2, 1))[:, :, self.num_variates :].permute(0, 2, 1)

        # Dual-stream magnitude rebalancing (Eq. 13)
        if stream_endo_scale is not None and stream_glob_scale is not None:
            h_endo = h_endo * stream_endo_scale
            vgm_out = vgm_out * stream_glob_scale

        return torch.cat([h_endo, vgm_out], dim=-1)


class CausalAsymmetricCalibrator(nn.Module):
    """Causal-Asymmetric Distribution Calibrator (CADC, Eqs. 1-6)."""

    def __init__(self, num_variates: int, beta_init: float = 0.75, kappa: float = 0.2, eps: float = 1e-5):
        super().__init__()
        self.num_variates = num_variates
        self.kappa = float(kappa)
        self.eps = float(eps)

        self.gamma_in = nn.Parameter(torch.ones(1, 1, num_variates))
        self.bias_in = nn.Parameter(torch.zeros(1, 1, num_variates))
        b0 = max(0.05, float(beta_init))
        raw_b = math.log(math.exp(b0) - 1.0)
        self.decay_raw = nn.Parameter(torch.full((1, 1, num_variates), raw_b))
        self.alpha_out = nn.Parameter(torch.zeros(1, 1, num_variates))
        self.bias_out = nn.Parameter(torch.zeros(1, 1, num_variates))

    def encode(self, x: torch.Tensor):
        """Causal exponential standardization + learnable affine transform."""
        seq_len = x.shape[1]
        u = torch.linspace(-1.0, 0.0, seq_len, device=x.device, dtype=x.dtype).view(1, seq_len, 1)
        beta = F.softplus(self.decay_raw)
        w = torch.softmax(beta * u * 2.0, dim=1)
        mu_w = (x * w).sum(dim=1, keepdim=True)
        x_centered = x - mu_w
        sigma_w = torch.sqrt(((x_centered ** 2) * w).sum(dim=1, keepdim=True) + self.eps)
        x_norm = (x_centered / sigma_w) * self.gamma_in + self.bias_in
        return x_norm, mu_w, sigma_w

    def decode(self, y_norm: torch.Tensor, mu_w: torch.Tensor, sigma_w: torch.Tensor) -> torch.Tensor:
        """Sign-preserving safe inverse affine + bounded asymmetric recalibration."""
        pred_len = y_norm.shape[1]
        safe_sign = torch.where(self.gamma_in >= 0, torch.ones_like(self.gamma_in), -torch.ones_like(self.gamma_in))
        safe_gamma = safe_sign * self.gamma_in.abs().clamp(min=self.eps)
        y1 = (y_norm - self.bias_in) / safe_gamma
        y2 = y1 * (1.0 + self.kappa * torch.tanh(self.alpha_out)) + self.kappa * torch.tanh(self.bias_out)
        y_out = y2 * sigma_w[:, 0, :].unsqueeze(1).repeat(1, pred_len, 1)
        y_out = y_out + mu_w[:, 0, :].unsqueeze(1).repeat(1, pred_len, 1)
        return y_out


class DishTSCalibrator(nn.Module):
    """
    Dish-TS CONET Dual-Cone Normalizer (Fan et al., AAAI 2023).
    Independent channel-wise linear projections predict lookback (phil) and
    horizon (phih) distribution centers, initialized to mean-pooling (1 / L)
    with eps-guarded variance and affine inversion.
    Trainable parameters: 2 * C * L + 2 * C = 2 * (L + 1) * C.
    """

    def __init__(self, seq_len: int, num_variates: int, eps: float = 1e-5):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_variates = int(num_variates)
        self.eps = float(eps)
        # Dual CONET weights (C, L, 2): [:, :, 0] -> phil, [:, :, 1] -> phih
        self.reduce_mlayer = nn.Parameter(
            torch.ones(self.num_variates, self.seq_len, 2) / float(self.seq_len)
        )
        self.gamma = nn.Parameter(torch.ones(1, 1, self.num_variates))
        self.beta = nn.Parameter(torch.zeros(1, 1, self.num_variates))

    def encode(self, x: torch.Tensor):
        x_t = x.permute(2, 0, 1)  # (C, B, L)
        theta = torch.bmm(x_t, self.reduce_mlayer).permute(1, 2, 0)  # (B, 2, C)
        phil = theta[:, :1, :]  # (B, 1, C)
        phih = theta[:, 1:, :]  # (B, 1, C)
        denom = float(max(1, x.shape[1] - 1))
        xil = torch.sum((x - phil) ** 2, dim=1, keepdim=True) / denom
        xih = torch.sum((x - phih) ** 2, dim=1, keepdim=True) / denom
        sigma_l = torch.sqrt(xil + self.eps)
        sigma_h = torch.sqrt(xih + self.eps)
        x_norm = ((x - phil) / sigma_l) * self.gamma + self.beta
        return x_norm, phih, sigma_h

    def decode(self, y_norm: torch.Tensor, phih: torch.Tensor, sigma_h: torch.Tensor) -> torch.Tensor:
        safe_sign = torch.where(self.gamma >= 0, torch.ones_like(self.gamma), -torch.ones_like(self.gamma))
        safe_gamma = safe_sign * self.gamma.abs().clamp(min=self.eps)
        y_out = ((y_norm - self.beta) / safe_gamma) * sigma_h + phih
        return y_out


class SANStatMLP(nn.Module):
    """Channel-shared slice-statistics prediction MLP from official SAN (Liu et al., NeurIPS 2023)."""

    def __init__(self, seq_slices: int, pred_slices: int, period_len: int, hidden_dim: int = 512, mode: str = "mean"):
        super().__init__()
        self.mode = mode
        self.input = nn.Linear(seq_slices, hidden_dim)
        self.input_raw = nn.Linear(seq_slices * period_len, hidden_dim)
        self.activation = nn.ReLU() if mode == "std" else nn.Tanh()
        self.output = nn.Linear(2 * hidden_dim, pred_slices)
        self.final_activation = nn.ReLU() if mode == "std" else nn.Identity()

    def forward(self, stat_seq: torch.Tensor, raw_seq: torch.Tensor) -> torch.Tensor:
        # stat_seq: (B, M, C), raw_seq: (B, L, C)
        h_stat = self.input(stat_seq.permute(0, 2, 1))
        h_raw = self.input_raw(raw_seq.permute(0, 2, 1))
        out = self.output(self.activation(torch.cat([h_stat, h_raw], dim=-1)))
        out = self.final_activation(out)
        return out.permute(0, 2, 1)  # (B, N, C)


class SANCalibrator(nn.Module):
    """
    Slice-level Adaptive Normalization (SAN, Liu et al., NeurIPS 2023).
    Partitions lookback L into M = L / P slices (P = 24 -> M = 4 for L = 96),
    normalizes per slice, and predicts N = H / P future slice means/stds.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_variates: int,
        period_len: int = 24,
        hidden_dim: int = 512,
        eps: float = 1e-5,
    ):
        super().__init__()
        assert seq_len % period_len == 0 and pred_len % period_len == 0, (
            f"SAN requires seq_len ({seq_len}) and pred_len ({pred_len}) divisible by period_len ({period_len})"
        )
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.num_variates = int(num_variates)
        self.period_len = int(period_len)
        self.seq_slices = self.seq_len // self.period_len
        self.pred_slices = self.pred_len // self.period_len
        self.eps = float(eps)

        self.model_mean = SANStatMLP(self.seq_slices, self.pred_slices, self.period_len, hidden_dim=hidden_dim, mode="mean")
        self.model_std = SANStatMLP(self.seq_slices, self.pred_slices, self.period_len, hidden_dim=hidden_dim, mode="std")
        self.weight = nn.Parameter(torch.ones(2, self.num_variates))

    def encode(self, x: torch.Tensor):
        b, l, c = x.shape
        x_s = x.reshape(b, self.seq_slices, self.period_len, c)
        slice_mean = x_s.mean(dim=2, keepdim=True)  # (B, M, 1, C)
        slice_std = torch.sqrt(torch.var(x_s, dim=2, keepdim=True, unbiased=False) + self.eps)  # (B, M, 1, C)
        x_norm = ((x_s - slice_mean) / (slice_std + self.eps)).reshape(b, l, c)

        mean_all = x.mean(dim=1, keepdim=True)  # (B, 1, C)
        pred_mean = (
            self.model_mean(slice_mean.squeeze(2) - mean_all, x - mean_all) * self.weight[0]
            + mean_all * self.weight[1]
        )
        pred_std = self.model_std(slice_std.squeeze(2), x)
        stats_pred = torch.cat([pred_mean, pred_std], dim=-1)  # (B, N, 2C)
        return x_norm, stats_pred

    def decode(self, y_norm: torch.Tensor, stats_pred: torch.Tensor) -> torch.Tensor:
        b, h, c = y_norm.shape
        y_s = y_norm.reshape(b, self.pred_slices, self.period_len, c)
        pred_mean = stats_pred[:, :, :c].unsqueeze(2)  # (B, N, 1, C)
        pred_std = stats_pred[:, :, c:].unsqueeze(2)  # (B, N, 1, C)
        y_out = y_s * (pred_std + self.eps) + pred_mean
        return y_out.reshape(b, h, c)

    def compute_stat_loss(self, y_true: torch.Tensor, stats_pred: torch.Tensor) -> torch.Tensor:
        b, _, c = y_true.shape
        y_s = y_true.reshape(b, self.pred_slices, self.period_len, c)
        true_mean = y_s.mean(dim=2)
        true_std = torch.sqrt(torch.var(y_s, dim=2, unbiased=False) + self.eps)
        true_stats = torch.cat([true_mean, true_std], dim=-1)
        return F.mse_loss(stats_pred, true_stats)


class Model(nn.Module):
    """
    TriCalNet: Tri-Level Calibrated Dual-Stream Network for Non-Stationary
    Multivariate Time Series Forecasting.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.num_variates = configs.enc_in
        self.t_ff = configs.t_ff
        self.c_ff = configs.c_ff
        self.use_norm = getattr(configs, "usenorm", 1)
        self.embed_dropout = configs.embed_dropout
        self.head_dropout = configs.head_dropout
        self.t_dropout = configs.t_dropout
        self.c_dropout = configs.c_dropout

        # TriCalNet module switches & fixed hyperparameters
        self.act_type = getattr(configs, "act_type", "gelu")
        self.use_cadc = getattr(configs, "use_cadc", 1)
        raw_norm = (getattr(configs, "norm_type", "") or "").strip().lower()
        if raw_norm:
            self.norm_type = raw_norm
        else:
            self.norm_type = "cadc" if self.use_cadc else "revin"
        self.cadc_beta_init = getattr(configs, "cadc_beta_init", 0.75)
        self.corr_prior_tau = getattr(configs, "corr_prior_tau", 2.0)
        self.stream_balance = getattr(configs, "stream_balance", 1)
        self.head_res_rank = getattr(configs, "head_res_rank", 16)

        # Core dual-stream block & linear head (ordered first for deterministic RNG parity)
        self.pgb_block = PriorGuidedBalancedBlock(
            seq_len=self.seq_len,
            d_model=self.d_model,
            num_variates=self.num_variates,
            t_ff=self.t_ff,
            c_ff=self.c_ff,
            t_dropout=self.t_dropout,
            c_dropout=self.c_dropout,
            embed_dropout=self.embed_dropout,
            act_type=self.act_type,
        )
        self.head = nn.Sequential(
            nn.Dropout(self.head_dropout),
            nn.Linear(2 * self.d_model, self.pred_len),
        )

        # Level-1: Boundary Distribution Calibrator (CADC / Dish-TS / RevIN; SAN added after res_head for RNG parity)
        if self.use_norm and self.norm_type == "cadc":
            self.cadc = CausalAsymmetricCalibrator(
                num_variates=self.num_variates,
                beta_init=self.cadc_beta_init,
                kappa=0.2,
            )
        elif self.use_norm and self.norm_type == "dishts":
            self.dishts = DishTSCalibrator(
                seq_len=self.seq_len,
                num_variates=self.num_variates,
                eps=1e-5,
            )

        # Level-2: Correlation-prior gate, dual-stream scales, and shared-dropout residual head
        if self.corr_prior_tau > 0.0:
            self.corr_prior_gamma = nn.Parameter(torch.zeros(1, self.num_variates, 1))
        if self.stream_balance:
            self.stream_endo_scale = nn.Parameter(torch.ones(1, 1, 1))
            self.stream_glob_scale = nn.Parameter(torch.ones(1, 1, 1))
        if self.head_res_rank > 0:
            self.res_head = nn.Sequential(
                nn.Linear(2 * self.d_model, self.head_res_rank),
                nn.GELU(),
                nn.Linear(self.head_res_rank, self.pred_len),
            )
            nn.init.zeros_(self.res_head[-1].weight)
            nn.init.zeros_(self.res_head[-1].bias)
            self.res_head_gamma = nn.Parameter(torch.full((1, 1, 1), 0.5))

        # Instantiated after res_head so backbone & res_head RNG initialization stays identical across normalizers
        if self.use_norm and self.norm_type == "san":
            self.san = SANCalibrator(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                num_variates=self.num_variates,
                period_len=getattr(configs, "san_period_len", 24),
                hidden_dim=getattr(configs, "san_hidden", 512),
                eps=1e-5,
            )

    def forward(self, x_enc: torch.Tensor, return_san_stats: bool = False):
        """
        Args:
            x_enc: (B, L, C) multivariate lookback window.
            return_san_stats: if True and norm_type == 'san', also return predicted slice stats.
        Returns:
            (B, H, C) multivariate forecast window (or tuple when return_san_stats=True).
        """
        san_stats = None
        if self.use_norm:
            if self.norm_type == "cadc":
                x_enc, mu_w, sigma_w = self.cadc.encode(x_enc)
            elif self.norm_type == "dishts":
                x_enc, phih, sigma_h = self.dishts.encode(x_enc)
            elif self.norm_type == "san":
                x_enc, san_stats = self.san.encode(x_enc)
            else:
                mu_w = x_enc.mean(dim=1, keepdim=True).detach()
                x_enc = x_enc - mu_w
                sigma_w = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
                x_enc = x_enc / sigma_w

        x_ch = x_enc.permute(0, 2, 1)  # (B, C, L)
        feat = self.pgb_block(
            x_ch,
            corr_prior_tau=self.corr_prior_tau,
            corr_prior_gamma=getattr(self, "corr_prior_gamma", None),
            stream_endo_scale=getattr(self, "stream_endo_scale", None),
            stream_glob_scale=getattr(self, "stream_glob_scale", None),
        )

        # Shared-dropout low-rank residual decoding (Eqs. 14-15)
        if self.head_res_rank > 0:
            feat_dropped = self.head[0](feat)
            y_norm = (self.head[1](feat_dropped) + self.res_head_gamma * self.res_head(feat_dropped)).permute(0, 2, 1)
        else:
            y_norm = self.head(feat).permute(0, 2, 1)

        if self.use_norm:
            if self.norm_type == "cadc":
                y_out = self.cadc.decode(y_norm, mu_w, sigma_w)
            elif self.norm_type == "dishts":
                y_out = self.dishts.decode(y_norm, phih, sigma_h)
            elif self.norm_type == "san":
                y_out = self.san.decode(y_norm, san_stats)
                if return_san_stats:
                    return y_out, san_stats
                return y_out
            else:
                y_out = y_norm * sigma_w[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
                y_out = y_out + mu_w[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            return y_out

        return y_norm
