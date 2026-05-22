from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class ConvBlock1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalAttention(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or max(feature_dim // 2, 32)
        self.proj = nn.Linear(feature_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(
            self.score(torch.tanh(self.proj(sequence))).squeeze(-1), dim=1
        )
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return context, weights


class TemporalEncoder(nn.Module):
    def __init__(self, in_channels: int = 9, channels: tuple[int, int, int, int] = (32, 64, 96, 128), dropout: float = 0.25):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.net = nn.Sequential(
            ConvBlock1d(in_channels, c1, kernel_size=5, stride=1, padding=2, dropout=dropout),
            ConvBlock1d(c1, c2, kernel_size=3, stride=2, padding=1, dropout=dropout),
            ConvBlock1d(c2, c3, kernel_size=3, stride=2, padding=1, dropout=dropout),
            ConvBlock1d(c3, c4, kernel_size=3, stride=1, padding=1, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalDecoder(nn.Module):
    def __init__(self, latent_channels: int = 128, dropout: float = 0.25, out_channels: int = 9) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose1d(latent_channels, 96, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.ConvTranspose1d(96, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(64, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class ModelOutput:
    logits: torch.Tensor
    reconstruction: torch.Tensor | None = None
    attention_weights: torch.Tensor | None = None
    features: torch.Tensor | None = None


class SmartMotionHARModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 6,
        mode: str = "full",
        hidden_channels: tuple[int, int, int, int] = (32, 64, 96, 128),
        gru_hidden: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.use_decoder = mode == "full"
        self.use_bigru = mode in {"full", "no_ae", "no_attention"}
        self.use_attention = mode in {"full", "no_ae", "no_bigru"}

        self.encoder = TemporalEncoder(in_channels=9, channels=hidden_channels, dropout=dropout)
        latent_channels = hidden_channels[-1]
        self.temporal_cnn = nn.Sequential(
            ConvBlock1d(latent_channels, 128, kernel_size=3, stride=1, padding=1, dropout=dropout),
            ConvBlock1d(128, 128, kernel_size=3, stride=1, padding=1, dropout=dropout),
        )
        self.bigru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attention = TemporalAttention(feature_dim=gru_hidden * 2)
        self.decoder = TemporalDecoder(latent_channels=latent_channels, dropout=dropout) if self.use_decoder else None
        self.head_norm = nn.LayerNorm(128)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def _classification_features(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.temporal_cnn(encoded)
        sequence = features.transpose(1, 2)
        attention_weights: torch.Tensor | None = None

        if self.use_bigru:
            sequence, _ = self.bigru(sequence)

        if self.use_attention:
            pooled, attention_weights = self.attention(sequence)
        else:
            pooled = sequence.mean(dim=1)

        return pooled, attention_weights

    def forward(self, x: torch.Tensor) -> ModelOutput:
        if x.ndim != 3:
            raise ValueError(f"Expected input with shape [batch, time, channels], got {tuple(x.shape)}")
        x = x.transpose(1, 2)
        encoded = self.encoder(x)
        reconstruction = self.decoder(encoded) if self.decoder is not None else None
        pooled, attention_weights = self._classification_features(encoded)
        pooled = self.head_norm(pooled)
        logits = self.classifier(pooled)
        return ModelOutput(
            logits=logits,
            reconstruction=reconstruction,
            attention_weights=attention_weights,
            features=pooled,
        )
