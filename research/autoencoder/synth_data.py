from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
import torch.nn.functional as F

from ts_diff.svj_utils import generate_svj_paths_batch

SVJ_PRIOR_MIN = {
    "mu": 0.0,
    "kappa": 0.5,
    "theta": 0.02,
    "sigma": 0.2,
    "rho": -0.7,
    "lambda_j": 0.0,
    "mu_j": -0.1,
    "sigma_j": 0.1,
}
SVJ_PRIOR_MAX = {
    "mu": 0.1,
    "kappa": 3.0,
    "theta": 0.08,
    "sigma": 0.8,
    "rho": -0.1,
    "lambda_j": 0.5,
    "mu_j": 0.1,
    "sigma_j": 0.4,
}

DEFAULT_LENGTHS = (256, 512, 1024, 2048, 4096)
DEFAULT_DT = 1.0 / 8760.0


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    paths_per_length: int = 64
    val_fraction: float = 0.2
    latent_dim: int = 32
    hidden_dim: int = 64
    stride: int = 4
    learning_rate: float = 3e-4
    beta: float = 0.1
    epochs: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_numba: bool = True
    seed: int = 7


def generate_log_return_batches(
    lengths: Iterable[int],
    *,
    num_paths: int,
    dt: float,
    rng_seed: int,
    use_numba: bool,
) -> list[torch.Tensor]:
    batches: list[torch.Tensor] = []
    for offset, length in enumerate(lengths):
        paths, _ = generate_svj_paths_batch(
            prior_min=SVJ_PRIOR_MIN,
            prior_max=SVJ_PRIOR_MAX,
            num_param_samples=num_paths,
            num_paths=1,
            num_steps=length,
            dt=dt,
            rng=rng_seed + offset,
            use_numba=use_numba,
        )
        log_returns = np.diff(np.log(paths[:, 0, :]), axis=-1)
        log_returns = log_returns.astype(np.float32)[..., None]
        batches.append(torch.from_numpy(log_returns))
    return batches


class SequenceDataset(Dataset[torch.Tensor]):
    def __init__(self, sequences: list[torch.Tensor]) -> None:
        self._sequences = sequences
        self.lengths = [seq.shape[0] for seq in sequences]

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._sequences[idx]


class BucketedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        buckets: dict[int, list[int]] = {}
        for idx, length in enumerate(lengths):
            buckets.setdefault(length, []).append(idx)
        self.buckets = buckets

    def __iter__(self) -> Iterable[list[int]]:
        rng = random.Random(self.seed)
        batches: list[list[int]] = []
        for indices in self.buckets.values():
            indices = list(indices)
            if self.shuffle:
                rng.shuffle(indices)
            limit = len(indices)
            if self.drop_last:
                limit -= limit % self.batch_size
            for start in range(0, limit, self.batch_size):
                batches.append(indices[start : start + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        total = 0
        for indices in self.buckets.values():
            batch_count = len(indices) // self.batch_size
            if not self.drop_last and len(indices) % self.batch_size:
                batch_count += 1
            total += batch_count
        return total


def collate_padded(batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([seq.shape[0] for seq in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    channels = batch[0].shape[1]
    data = torch.zeros((len(batch), max_len, channels), dtype=batch[0].dtype)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    for idx, seq in enumerate(batch):
        seq_len = seq.shape[0]
        # Right-pad only; mask carries the valid span.
        data[idx, :seq_len] = seq
        mask[idx, :seq_len] = 1.0
    return data, mask, lengths


def downsample_mask(mask: torch.Tensor, stride: int) -> torch.Tensor:
    pooled = F.max_pool1d(mask[:, None, :], kernel_size=stride, stride=stride, ceil_mode=True)
    return pooled[:, 0, :]


class ConvEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, stride=stride, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.mu = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)
        self.logvar = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(x)
        mu = self.mu(hidden)
        logvar = self.logvar(hidden)
        return mu, logvar


class ConvDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, out_dim: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.upsample = nn.Upsample(scale_factor=stride, mode="nearest")
        self.net = nn.Sequential(
            nn.Conv1d(latent_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.mean = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)
        self.log_scale = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)

    def forward(self, z: torch.Tensor, target_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = z.permute(0, 2, 1)
        hidden = self.upsample(z)
        hidden = self.net(hidden)
        if hidden.shape[-1] > target_len:
            hidden = hidden[..., :target_len]
        elif hidden.shape[-1] < target_len:
            hidden = F.pad(hidden, (0, target_len - hidden.shape[-1]))
        mean = self.mean(hidden).permute(0, 2, 1)
        log_scale = self.log_scale(hidden).permute(0, 2, 1)
        return mean, log_scale


class ConvVAE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.encoder = ConvEncoder(in_dim, hidden_dim, latent_dim, stride)
        self.decoder = ConvDecoder(latent_dim, hidden_dim, in_dim, stride)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.permute(0, 2, 1)
        mu, logvar = self.encoder(x)
        return mu.permute(0, 2, 1), logvar.permute(0, 2, 1)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, target_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decoder(z, target_len)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        mean, log_scale = self.decode(z, x.shape[1])
        return mean, log_scale, mu, logvar


def masked_gaussian_nll(
    x: torch.Tensor, mean: torch.Tensor, log_scale: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    log_scale = torch.clamp(log_scale, min=-7.0, max=7.0)
    scale = F.softplus(log_scale) + 1e-4
    log_scale = torch.log(scale)
    nll = 0.5 * ((x - mean) / scale).pow(2) + log_scale + 0.5 * math.log(
        2.0 * math.pi
    )
    nll = nll.sum(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (nll * mask).sum() / denom


def masked_kl(mu: torch.Tensor, logvar: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)
    kl = kl.sum(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (kl * mask).sum() / denom


def train_epoch(
    model: ConvVAE,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    beta: float,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_rec = 0.0
    total_kl = 0.0
    steps = 0
    for batch, mask, _lengths in loader:
        batch = batch.to(device)
        mask = mask.to(device)
        recon_mean, recon_log_scale, mu, logvar = model(batch)
        latent_mask = downsample_mask(mask, model.stride)
        rec_loss = masked_gaussian_nll(batch, recon_mean, recon_log_scale, mask)
        kl_loss = masked_kl(mu, logvar, latent_mask)
        loss = rec_loss + beta * kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        total_rec += float(rec_loss.item())
        total_kl += float(kl_loss.item())
        steps += 1
    if steps == 0:
        return 0.0, 0.0, 0.0
    return total_loss / steps, total_rec / steps, total_kl / steps


def eval_epoch(
    model: ConvVAE,
    loader: DataLoader,
    *,
    beta: float,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_rec = 0.0
    total_kl = 0.0
    steps = 0
    with torch.no_grad():
        for batch, mask, _lengths in loader:
            batch = batch.to(device)
            mask = mask.to(device)
            recon_mean, recon_log_scale, mu, logvar = model(batch)
            latent_mask = downsample_mask(mask, model.stride)
            rec_loss = masked_gaussian_nll(batch, recon_mean, recon_log_scale, mask)
            kl_loss = masked_kl(mu, logvar, latent_mask)
            loss = rec_loss + beta * kl_loss
            total_loss += float(loss.item())
            total_rec += float(rec_loss.item())
            total_kl += float(kl_loss.item())
            steps += 1
    if steps == 0:
        return 0.0, 0.0, 0.0
    return total_loss / steps, total_rec / steps, total_kl / steps


def plot_reconstruction(
    model: ConvVAE,
    *,
    device: torch.device,
    length: int = 1024,
    seed: int = 123,
    path: str = "research/autoencoder/recon_example.png",
) -> None:
    model.eval()
    paths, _ = generate_svj_paths_batch(
        prior_min=SVJ_PRIOR_MIN,
        prior_max=SVJ_PRIOR_MAX,
        num_param_samples=1,
        num_paths=1,
        num_steps=length,
        dt=DEFAULT_DT,
        rng=seed,
        use_numba=True,
    )
    log_returns = np.diff(np.log(paths[0, 0, :])).astype(np.float32)
    x = torch.from_numpy(log_returns[:, None]).unsqueeze(0).to(device)
    with torch.no_grad():
        recon_mean, _recon_log_scale, _mu, _logvar = model(x)
    recon = recon_mean.squeeze(0).cpu().numpy()[:, 0]
    true_log = np.concatenate([[0.0], np.cumsum(log_returns)])
    recon_log = np.concatenate([[0.0], np.cumsum(recon)])
    true_price = np.exp(true_log)
    recon_price = np.exp(recon_log)

    plt.figure(figsize=(10, 4))
    plt.plot(true_price, label="SVJ price")
    plt.plot(recon_price, label="VAE reconstruction", alpha=0.8)
    plt.title("SVJ price path reconstruction")
    plt.xlabel("time step")
    plt.ylabel("price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    config = TrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if config.paths_per_length < config.batch_size:
        raise ValueError("paths_per_length must be >= batch_size for bucketed batches.")

    batches = generate_log_return_batches(
        DEFAULT_LENGTHS,
        num_paths=config.paths_per_length,
        dt=DEFAULT_DT,
        rng_seed=config.seed,
        use_numba=config.use_numba,
    )
    sequences: list[torch.Tensor] = []
    for batch in batches:
        sequences.extend([seq for seq in batch])

    rng = np.random.default_rng(config.seed)
    indices = rng.permutation(len(sequences))
    val_size = max(1, int(len(indices) * config.val_fraction))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_sequences = [sequences[idx] for idx in train_indices]
    val_sequences = [sequences[idx] for idx in val_indices]

    train_dataset = SequenceDataset(train_sequences)
    val_dataset = SequenceDataset(val_sequences)
    # Length bucketing keeps padding (and CNN edge artifacts) minimal.
    train_sampler = BucketedBatchSampler(
        train_dataset.lengths,
        config.batch_size,
        shuffle=True,
        drop_last=False,
        seed=config.seed,
    )
    val_sampler = BucketedBatchSampler(
        val_dataset.lengths,
        config.batch_size,
        shuffle=False,
        drop_last=False,
        seed=config.seed,
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler, collate_fn=collate_padded
    )
    val_loader = DataLoader(
        val_dataset, batch_sampler=val_sampler, collate_fn=collate_padded
    )

    device = torch.device(config.device)
    model = ConvVAE(
        in_dim=sequences[0].shape[1],
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        stride=config.stride,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    for epoch in range(1, config.epochs + 1):
        loss, rec, kl = train_epoch(
            model, train_loader, optimizer=optimizer, beta=config.beta, device=device
        )
        val_loss, val_rec, val_kl = eval_epoch(
            model, val_loader, beta=config.beta, device=device
        )
        print(
            f"epoch={epoch} loss={loss:.4f} rec={rec:.4f} kl={kl:.4f} "
            f"val_loss={val_loss:.4f} val_rec={val_rec:.4f} val_kl={val_kl:.4f} "
            f"(beta={config.beta})"
        )

    plot_reconstruction(model, device=device)


if __name__ == "__main__":
    main()
