"""PyTorch model definitions for offline training and ONNX export only.

Not imported at runtime by the production ScoreSight worker (which runs pure ONNX Runtime).
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

CLOCK_VOCAB = ("", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ".")
PERIOD_VOCAB = ("", "1", "2", "3", "4", "5", "S", "T", "N", "D", "R", "O", "I", "L")
PERIOD_CLASSES = ("NONE", "1ST", "2ND", "3RD", "OT", "2OT", "3OT", "SO")
LAYOUT_CLASSES = ("board", "clock", "period", "penalty")


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1)
        self.fc2 = nn.Conv2d(mid, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResSequenceBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int] = (1, 1),
        dropout: float = 0.05,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + self.shortcut(x))


class SequenceBranch(nn.Module):
    """Anisotropic CNN + BiGRU sequence encoder for 32x96 crop -> T=24 sequence."""

    def __init__(self, base_ch: int, seq_ch: int, rnn_hidden: int, rnn_layers: int):
        super().__init__()
        self.rnn_hidden = rnn_hidden
        self.rnn_layers = rnn_layers
        self.stem = nn.Sequential(
            nn.Conv2d(5, base_ch, 3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(),
        )
        self.stage1 = ResSequenceBlock(
            base_ch, base_ch * 2, stride=(2, 2), dropout=0.05
        )
        self.stage2 = ResSequenceBlock(
            base_ch * 2, base_ch * 4, stride=(2, 1), dropout=0.06
        )
        self.stage3 = ResSequenceBlock(base_ch * 4, seq_ch, stride=(2, 1), dropout=0.08)
        self.collapse = nn.Sequential(
            nn.Conv2d(
                seq_ch, seq_ch, kernel_size=(2, 3), stride=1, padding=(0, 1), bias=False
            ),
            nn.BatchNorm2d(seq_ch),
            nn.SiLU(),
        )
        self.rnn = nn.GRU(
            input_size=seq_ch,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.10 if rnn_layers > 1 else 0.0,
        )
        self.attn_gate = nn.Linear(rnn_hidden * 2, 1)

    def forward(self, x_5ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.stem(x_5ch)
        f = self.stage1(f)
        f = self.stage2(f)
        f = self.stage3(f)
        f = self.collapse(f).squeeze(2).permute(0, 2, 1)  # (B, T=24, seq_ch)
        # Explicit dynamic batch initial state h0 ensures ONNX works for any batch size 1..N!
        h0 = torch.zeros(
            self.rnn_layers * 2,
            f.size(0),
            self.rnn_hidden,
            dtype=f.dtype,
            device=f.device,
        )
        seq, _ = self.rnn(f, h0)
        weights = torch.softmax(self.attn_gate(seq), dim=1)
        pooled = (seq * weights).sum(dim=1)
        return seq, pooled


class ScoreboardOcrNet(nn.Module):
    """Dual-branch CRNN-CTC + Period Classifier + Calibrated Joint Validity network."""

    def __init__(self):
        super().__init__()
        self.clock_branch = SequenceBranch(
            base_ch=32, seq_ch=160, rnn_hidden=96, rnn_layers=2
        )
        self.period_branch = SequenceBranch(
            base_ch=28, seq_ch=128, rnn_hidden=80, rnn_layers=1
        )

        self.clock_ctc_head = nn.Linear(192, len(CLOCK_VOCAB))
        self.clock_valid_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.period_ctc_head = nn.Linear(160, len(PERIOD_VOCAB))
        self.period_cls_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(160, len(PERIOD_CLASSES)),
        )
        self.period_valid_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(160, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.joint_valid_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(192 + 160, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

        self.register_buffer("temp_clock_ctc", torch.ones(()))
        self.register_buffer("temp_period_ctc", torch.ones(()))
        self.register_buffer("temp_period_cls", torch.ones(()))
        self.register_buffer("temp_valid", torch.ones(()))

    @staticmethod
    def _augment_5ch(x_bgr: torch.Tensor) -> torch.Tensor:
        gray = 0.114 * x_bgr[:, 0:1] + 0.587 * x_bgr[:, 1:2] + 0.299 * x_bgr[:, 2:3]
        mean = gray.mean(dim=(2, 3), keepdim=True)
        # Explicit population variance avoids aten::std unbiased specialization issues in ONNX
        var = ((gray - mean) * (gray - mean)).mean(dim=(2, 3), keepdim=True)
        std = torch.sqrt(var + 1e-6).clamp(min=0.07)
        norm_gray = ((gray - mean) / std).clamp(-3.0, 3.0) / 3.0
        abs_gray = norm_gray.abs()
        return torch.cat([x_bgr, norm_gray, abs_gray], dim=1)

    def forward(
        self, clock_bgr: torch.Tensor, period_bgr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_in = self._augment_5ch(clock_bgr)
        p_in = self._augment_5ch(period_bgr)
        c_seq, c_pool = self.clock_branch(c_in)
        p_seq, p_pool = self.period_branch(p_in)

        c_ctc = self.clock_ctc_head(c_seq) / self.temp_clock_ctc
        p_ctc = self.period_ctc_head(p_seq) / self.temp_period_ctc
        p_cls = self.period_cls_head(p_pool) / self.temp_period_cls
        c_val = self.clock_valid_head(c_pool).squeeze(-1) / self.temp_valid
        p_val = self.period_valid_head(p_pool).squeeze(-1) / self.temp_valid
        j_val = (
            self.joint_valid_head(torch.cat([c_pool, p_pool], dim=1)).squeeze(-1)
            / self.temp_valid
        )
        combined_valid = 0.5 * j_val + 0.25 * c_val + 0.25 * p_val
        return c_ctc, p_ctc, p_cls, c_val, combined_valid


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(),
            nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.net(x) + self.skip(x))


class ScoreboardLayoutNet(nn.Module):
    """Lightweight translation-equivariant CenterNet-FPN detector for 16:9 broadcast frames."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.c2 = _ConvBlock(24, 48, stride=2)
        self.c3 = _ConvBlock(48, 96, stride=2)
        self.c4 = _ConvBlock(96, 128, stride=2)

        self.lat4 = nn.Conv2d(128, 64, 1)
        self.lat3 = nn.Conv2d(96, 64, 1)
        self.lat2 = nn.Conv2d(48, 64, 1)
        self.fpn_out = _ConvBlock(64, 64, stride=1)

        self.hm_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, len(LAYOUT_CLASSES), 1),
        )
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

        self.wh_head = nn.Sequential(
            nn.Conv2d(64, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 2, 1),
        )
        self.off_head = nn.Sequential(
            nn.Conv2d(64, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 2, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.stem(x)
        f2 = self.c2(s1)
        f3 = self.c3(f2)
        f4 = self.c4(f3)

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(
            p4, size=(45, 80), mode="bilinear", align_corners=False
        )
        p2 = self.lat2(f2) + F.interpolate(
            p3, size=(90, 160), mode="bilinear", align_corners=False
        )
        feat = self.fpn_out(p2)

        hm = self.hm_head(feat)
        wh = F.softplus(self.wh_head(feat))
        off = torch.sigmoid(self.off_head(feat))
        return hm, wh, off
