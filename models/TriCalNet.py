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

        # Level-1: Causal-Asymmetric Distribution Calibrator (CADC)
        if self.use_cadc:
            self.cadc = CausalAsymmetricCalibrator(
                num_variates=self.num_variates,
                beta_init=self.cadc_beta_init,
                kappa=0.2,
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

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_enc: (B, L, C) multivariate lookback window.
        Returns:
            (B, H, C) multivariate forecast window.
        """
        if self.use_norm:
            if self.use_cadc:
                x_enc, mu_w, sigma_w = self.cadc.encode(x_enc)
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
            if self.use_cadc:
                return self.cadc.decode(y_norm, mu_w, sigma_w)
            y_out = y_norm * sigma_w[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            return y_out + mu_w[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return y_norm
