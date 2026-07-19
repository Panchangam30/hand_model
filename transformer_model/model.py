"""Character-conditioned decoder-only transformer for handwriting generation.

At each step the model predicts the next stroke point as a diagonal Gaussian
over (x, y, pressure, tilt_x, tilt_y, dt_ms), a Bernoulli over the
`new_stroke` flag, and a separate Bernoulli for end-of-sequence.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import FEATURE_NAMES
from .vocab import NUM_CLASSES

NUM_FEATURES = len(FEATURE_NAMES)  # 7
CONTINUOUS_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 6)  # x, y, p, tx, ty, dt_ms
NEW_STROKE_IDX: int = 5
NUM_CONT = len(CONTINUOUS_IDX)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class StrokeTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        dim_ff: int = 512,
        dropout: float = 0.1,
        max_len: int = 512,
        n_mix: int = 1,
        use_deltas: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        # n_mix=1 -> single diagonal Gaussian (original behavior, loads old ckpts).
        # n_mix>1 -> mixture density network: the continuous head predicts a
        # weighted mix of Gaussians so the model can represent "the pen could go
        # left OR right" instead of averaging to a straight line.
        self.n_mix = n_mix
        # Whether x,y targets are per-step deltas (dx,dy) rather than absolute
        # positions. Purely a data/generation concern; the model math is the same.
        # Stored so the sampler knows to integrate deltas back to positions.
        self.use_deltas = use_deltas
        self.step_embed = nn.Linear(NUM_FEATURES, d_model)
        self.char_embed = nn.Embedding(NUM_CLASSES, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len + 1)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_out = nn.LayerNorm(d_model)

        self.head_mu = nn.Linear(d_model, n_mix * NUM_CONT)
        self.head_log_std = nn.Linear(d_model, n_mix * NUM_CONT)
        # Mixture weights only exist when n_mix>1, so n_mix=1 keeps the exact old
        # parameter set (head_mu/head_log_std collapse to NUM_CONT) and old
        # checkpoints load unchanged.
        self.head_mix = nn.Linear(d_model, n_mix) if n_mix > 1 else None
        self.head_new = nn.Linear(d_model, 1)
        self.head_eos = nn.Linear(d_model, 1)

        self.log_std_min, self.log_std_max = -7.0, 2.0

    def _embed_tokens(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        char_emb = self.char_embed(labels).unsqueeze(1)  # [B, 1, d]
        if x.size(1) == 0:
            tokens = char_emb
        else:
            # Add the character embedding to *every* step so the letter identity
            # is present throughout the sequence, not just at the first token
            # (a single prepended token washes out over long strokes).
            steps = self.step_embed(x) + char_emb  # broadcast [B,1,d] over T
            tokens = torch.cat([char_emb, steps], dim=1)
        return self.pos(tokens)

    def _trunk(self, x: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        tokens = self._embed_tokens(x, labels)
        L = tokens.size(1)
        causal = torch.triu(
            torch.ones(L, L, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        kpm = None
        if mask is not None:
            B = tokens.size(0)
            char_valid = torch.ones(B, 1, dtype=torch.bool, device=tokens.device)
            kpm = ~torch.cat([char_valid, mask], dim=1)
        h = self.blocks(tokens, mask=causal, src_key_padding_mask=kpm)
        return self.ln_out(h)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict:
        h = self._trunk(x, labels, mask)
        B, L, _ = h.shape
        K = self.n_mix
        mu = self.head_mu(h).view(B, L, K, NUM_CONT)
        log_std = self.head_log_std(h).view(B, L, K, NUM_CONT).clamp(
            self.log_std_min, self.log_std_max
        )
        if self.head_mix is not None:
            mix_logits = self.head_mix(h)  # [B, L, K]
        else:
            mix_logits = h.new_zeros(B, L, 1)  # single component, uniform weight
        return {
            "mix_logits": mix_logits,
            "mu": mu,
            "log_std": log_std,
            "new_logit": self.head_new(h).squeeze(-1),
            "eos_logit": self.head_eos(h).squeeze(-1),
        }

    def compute_loss(
        self,
        x: torch.Tensor,        # [B, T, 7] normalized
        labels: torch.Tensor,   # [B]
        mask: torch.Tensor,     # [B, T] True = valid
    ) -> dict:
        B, T, _ = x.shape
        out = self.forward(x, labels, mask)

        # Predictions at output positions 0..T-1 target tokens s_1..s_T.
        # Position T (output of last input) predicts EOS=1.
        pred_mu = out["mu"][:, :T]              # [B, T, K, C]
        pred_log_std = out["log_std"][:, :T]    # [B, T, K, C]
        pred_mix = out["mix_logits"][:, :T]     # [B, T, K]
        pred_new = out["new_logit"][:, :T]
        pred_eos = out["eos_logit"]  # [B, T+1]

        cont_idx = torch.tensor(CONTINUOUS_IDX, device=x.device)
        target_cont = x.index_select(-1, cont_idx).unsqueeze(2)  # [B, T, 1, C]
        target_new = x[..., NEW_STROKE_IDX]

        std = pred_log_std.exp()
        # Per-component Gaussian log-prob, averaged over features (keeps the same
        # scale as the original single-Gaussian loss so the multi-task balance
        # with new_stroke/eos is unchanged, and n_mix=1 is numerically identical).
        log_prob_comp = -(
            0.5 * ((target_cont - pred_mu) / std) ** 2
            + pred_log_std
            + 0.5 * math.log(2 * math.pi)
        ).mean(dim=-1)  # [B, T, K]
        log_w = torch.log_softmax(pred_mix, dim=-1)  # [B, T, K]
        nll = -torch.logsumexp(log_w + log_prob_comp, dim=-1)  # [B, T]
        new_bce = F.binary_cross_entropy_with_logits(pred_new, target_new, reduction="none")

        m = mask.float()
        denom = m.sum().clamp_min(1.0)
        loss_cont = (nll * m).sum() / denom
        loss_new = (new_bce * m).sum() / denom

        # EOS target = 1 only at position == sequence length, valid for positions 0..length.
        lengths = mask.sum(dim=1).long()
        rng = torch.arange(pred_eos.size(1), device=x.device).unsqueeze(0)
        eos_target = (rng == lengths.unsqueeze(1)).float()
        eos_valid = (rng <= lengths.unsqueeze(1)).float()
        eos_bce = F.binary_cross_entropy_with_logits(pred_eos, eos_target, reduction="none")
        loss_eos = (eos_bce * eos_valid).sum() / eos_valid.sum().clamp_min(1.0)

        return {
            "loss": loss_cont + loss_new + loss_eos,
            "nll": loss_cont.detach(),
            "new": loss_new.detach(),
            "eos": loss_eos.detach(),
        }

    @torch.no_grad()
    def step_distribution(
        self,
        history: torch.Tensor,  # [1, T_cur, 7] normalized features
        label: torch.Tensor,    # [1]
    ) -> dict:
        h = self._trunk(history, label, mask=None)
        last = h[:, -1]  # [1, d]
        K = self.n_mix
        mu = self.head_mu(last)[0].view(K, NUM_CONT)
        log_std = self.head_log_std(last)[0].view(K, NUM_CONT).clamp(
            self.log_std_min, self.log_std_max
        )
        if self.head_mix is not None:
            mix_logits = self.head_mix(last)[0]  # [K]
        else:
            mix_logits = last.new_zeros(1)
        return {
            "mix_logits": mix_logits,
            "mu": mu,          # [K, C]
            "log_std": log_std,  # [K, C]
            "new_logit": self.head_new(last)[0, 0],
            "eos_logit": self.head_eos(last)[0, 0],
        }
