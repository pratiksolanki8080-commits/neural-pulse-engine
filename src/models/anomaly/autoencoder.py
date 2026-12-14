from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        latent_dim: int = 16,
        hidden_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32]
        self.n_features = n_features

        # Encoder
        encoder_layers = []
        in_dim = n_features
        for h in hidden_dims:
            encoder_layers.append(nn.LSTM(in_dim, h, batch_first=True))
            in_dim = h
        self.encoder_lstms = nn.ModuleList(encoder_layers)
        self.to_latent = nn.Linear(in_dim, latent_dim)

        # Decoder
        self.from_latent = nn.Linear(latent_dim, hidden_dims[-1])
        decoder_layers = []
        reversed_dims = list(reversed(hidden_dims))
        for i, h in enumerate(reversed_dims):
            out_dim = reversed_dims[i + 1] if i + 1 < len(reversed_dims) else n_features
            decoder_layers.append(nn.LSTM(h, out_dim, batch_first=True))
        self.decoder_lstms = nn.ModuleList(decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, features)
        out = x
        for lstm in self.encoder_lstms:
            out, _ = lstm(out)
        # take last timestep
        z = self.to_latent(out[:, -1, :])
        # decode
        dec_in = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        out = dec_in
        for lstm in self.decoder_lstms:
            out, _ = lstm(out)
        return out


class AutoencoderDetector:
    """Sequence autoencoder using reconstruction error as anomaly score."""

    def __init__(
        self,
        n_features: int,
        latent_dim: int = 16,
        hidden_dims: Optional[List[int]] = None,
        lr: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 64,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = LSTMAutoencoder(n_features, latent_dim, hidden_dims).to(self.device)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self._fitted = False

    def fit(self, X_windows: np.ndarray) -> "AutoencoderDetector":
        """
        X_windows: (n_samples, seq_len, n_features)
        """
        X_t = torch.tensor(X_windows, dtype=torch.float32)
        dataset = TensorDataset(X_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self.model(batch)
                loss = criterion(recon, batch)
                optim.zero_grad()
                loss.backward()
                optim.step()

        self._fitted = True
        return self

    @torch.no_grad()
    def score_samples(self, X_windows: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before scoring")
        self.model.eval()
        X_t = torch.tensor(X_windows, dtype=torch.float32).to(self.device)
        recon = self.model(X_t)
        # mean squared error per window
        mse = torch.mean((recon - X_t) ** 2, dim=(1, 2))
        return mse.cpu().numpy()

    def predict(self, X_windows: np.ndarray, threshold: float) -> np.ndarray:
        scores = self.score_samples(X_windows)
        return (scores >= threshold).astype(int)
