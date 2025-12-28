from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - optional dependency
    njit = None

SVJ_PARAM_NAMES = (
    "mu",
    "kappa",
    "theta",
    "sigma",
    "rho",
    "lambda_j",
    "mu_j",
    "sigma_j",
)


@dataclass(frozen=True)
class SVJParams:
    mu: float
    kappa: float
    theta: float
    sigma: float
    rho: float
    lambda_j: float
    mu_j: float
    sigma_j: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, float]) -> "SVJParams":
        missing = [name for name in SVJ_PARAM_NAMES if name not in data]
        if missing:
            raise KeyError(f"Missing SVJ parameters: {missing}")
        return cls(**{name: float(data[name]) for name in SVJ_PARAM_NAMES})


def _get_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _require_numba() -> None:
    if njit is None:
        raise ImportError("numba is required for use_numba=True.")


if njit is not None:

    @njit(cache=True)
    def _svj_paths_numba(
        mu,
        kappa,
        theta,
        sigma,
        rho,
        lambda_j,
        mu_j,
        sigma_j,
        dt,
        z1,
        z2,
        z_jump,
        jump_counts,
    ):
        num_paths = z1.shape[0]
        num_steps = z1.shape[1]
        sqrt_dt = np.sqrt(dt)
        kappa_j = np.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
        rho_c = np.sqrt(1.0 - rho * rho)

        s_paths = np.empty((num_paths, num_steps + 1))
        v_paths = np.empty((num_paths, num_steps + 1))
        log_s = np.empty(num_paths)
        v = np.empty(num_paths)
        log_s0 = 0.0
        for i in range(num_paths):
            log_s[i] = log_s0
            v[i] = theta
            s_paths[i, 0] = 1.0
            v_paths[i, 0] = theta

        for t in range(num_steps):
            for i in range(num_paths):
                v_pos = v[i] if v[i] > 0.0 else 0.0
                w2 = rho * z1[i, t] + rho_c * z2[i, t]
                jc = jump_counts[i, t]
                jump_sum = mu_j * jc + sigma_j * np.sqrt(jc) * z_jump[i, t]

                drift = (mu - 0.5 * v_pos - lambda_j * kappa_j) * dt
                diffusion = np.sqrt(v_pos) * sqrt_dt * z1[i, t]
                log_s[i] = log_s[i] + drift + diffusion + jump_sum

                v_new = v[i] + kappa * (theta - v_pos) * dt
                v_new = v_new + sigma * np.sqrt(v_pos) * sqrt_dt * w2
                if v_new < 0.0:
                    v_new = 0.0
                v[i] = v_new

                s_paths[i, t + 1] = np.exp(log_s[i])
                v_paths[i, t + 1] = v_new

        return s_paths, v_paths

    @njit(cache=True)
    def _svj_paths_batch_numba(
        mu,
        kappa,
        theta,
        sigma,
        rho,
        lambda_j,
        mu_j,
        sigma_j,
        dt,
        z1,
        z2,
        z_jump,
        jump_counts,
    ):
        num_param_samples = z1.shape[0]
        num_paths = z1.shape[1]
        num_steps = z1.shape[2]

        s_paths = np.empty((num_param_samples, num_paths, num_steps + 1))
        v_paths = np.empty((num_param_samples, num_paths, num_steps + 1))
        log_s = np.empty((num_param_samples, num_paths))
        v = np.empty((num_param_samples, num_paths))

        for b in range(num_param_samples):
            log_s0 = 0.0
            for m in range(num_paths):
                log_s[b, m] = log_s0
                v[b, m] = theta[b]
                s_paths[b, m, 0] = 1.0
                v_paths[b, m, 0] = theta[b]

        sqrt_dt = np.sqrt(dt)
        for b in range(num_param_samples):
            kappa_j = np.exp(mu_j[b] + 0.5 * sigma_j[b] * sigma_j[b]) - 1.0
            rho_c = np.sqrt(1.0 - rho[b] * rho[b])

            for t in range(num_steps):
                for m in range(num_paths):
                    v_pos = v[b, m] if v[b, m] > 0.0 else 0.0
                    w2 = rho[b] * z1[b, m, t] + rho_c * z2[b, m, t]
                    jc = jump_counts[b, m, t]
                    jump_sum = mu_j[b] * jc + sigma_j[b] * np.sqrt(jc) * z_jump[b, m, t]

                    drift = (mu[b] - 0.5 * v_pos - lambda_j[b] * kappa_j) * dt
                    diffusion = np.sqrt(v_pos) * sqrt_dt * z1[b, m, t]
                    log_s[b, m] = log_s[b, m] + drift + diffusion + jump_sum

                    v_new = v[b, m] + kappa[b] * (theta[b] - v_pos) * dt
                    v_new = v_new + sigma[b] * np.sqrt(v_pos) * sqrt_dt * w2
                    if v_new < 0.0:
                        v_new = 0.0
                    v[b, m] = v_new

                    s_paths[b, m, t + 1] = np.exp(log_s[b, m])
                    v_paths[b, m, t + 1] = v_new

        return s_paths, v_paths

else:
    _svj_paths_numba = None
    _svj_paths_batch_numba = None


def _lhs_sample(
    mins: np.ndarray, maxs: np.ndarray, num_samples: int, rng: np.random.Generator
) -> np.ndarray:
    dims = mins.size
    u = rng.random((num_samples, dims))
    samples = (np.arange(num_samples)[:, None] + u) / num_samples
    for j in range(dims):
        rng.shuffle(samples[:, j])
    return mins + samples * (maxs - mins)


def sample_svj_parameters(
    prior_min: Mapping[str, float],
    prior_max: Mapping[str, float],
    num_samples: int,
    *,
    rng: np.random.Generator | int | None = None,
    method: str = "lhs",
) -> dict[str, np.ndarray]:
    """Sample SVJ parameters between prior ranges using LHS or uniform sampling."""
    rng = _get_rng(rng)
    mins = np.array([prior_min[name] for name in SVJ_PARAM_NAMES], dtype=float)
    maxs = np.array([prior_max[name] for name in SVJ_PARAM_NAMES], dtype=float)
    if mins.shape != maxs.shape:
        raise ValueError("prior_min and prior_max must have the same parameter keys.")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if np.any(maxs < mins):
        raise ValueError("prior_max must be greater than or equal to prior_min.")

    if method == "lhs":
        samples = _lhs_sample(mins, maxs, num_samples, rng)
    elif method == "uniform":
        samples = mins + rng.random((num_samples, mins.size)) * (maxs - mins)
    else:
        raise ValueError(f"Unknown sampling method: {method}")

    return {name: samples[:, idx] for idx, name in enumerate(SVJ_PARAM_NAMES)}


def generate_svj_paths(
    params: SVJParams | Mapping[str, float],
    num_paths: int,
    num_steps: int,
    *,
    dt: float = 1.0,
    rng: np.random.Generator | int | None = None,
    use_numba: bool = False,
    return_variance: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Vectorized Euler-Maruyama simulation for a single SVJ parameter set.

    Uses s0=1.0 and v0=theta. Set dt to override the step size (default 1.0).
    Use use_numba=True to run the time loop in a Numba-compiled function.
    """
    if not isinstance(params, SVJParams):
        params = SVJParams.from_mapping(params)
    rng = _get_rng(rng)
    if num_paths <= 0 or num_steps <= 0:
        raise ValueError("num_paths and num_steps must be positive.")
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if not (-1.0 <= params.rho <= 1.0):
        raise ValueError("rho must be in [-1, 1].")

    sqrt_dt = np.sqrt(dt)
    kappa_j = np.exp(params.mu_j + 0.5 * params.sigma_j**2) - 1.0

    z1 = np.ascontiguousarray(rng.standard_normal((num_paths, num_steps)))
    z2 = np.ascontiguousarray(rng.standard_normal((num_paths, num_steps)))
    z_jump = np.ascontiguousarray(rng.standard_normal((num_paths, num_steps)))
    jump_counts = np.ascontiguousarray(
        rng.poisson(params.lambda_j * dt, size=(num_paths, num_steps))
    )

    if use_numba:
        _require_numba()
        s_paths, v_paths = _svj_paths_numba(
            params.mu,
            params.kappa,
            params.theta,
            params.sigma,
            params.rho,
            params.lambda_j,
            params.mu_j,
            params.sigma_j,
            dt,
            z1,
            z2,
            z_jump,
            jump_counts,
        )
    else:
        s_paths = np.empty((num_paths, num_steps + 1), dtype=float)
        v_paths = np.empty((num_paths, num_steps + 1), dtype=float)
        log_s = np.zeros(num_paths, dtype=float)
        v = np.full(num_paths, params.theta, dtype=float)
        s_paths[:, 0] = 1.0
        v_paths[:, 0] = params.theta

        rho_c = np.sqrt(1.0 - params.rho**2)
        for t in range(num_steps):
            v_pos = np.maximum(v, 0.0)
            w2 = params.rho * z1[:, t] + rho_c * z2[:, t]
            jump_sum = (
                params.mu_j * jump_counts[:, t]
                + params.sigma_j * np.sqrt(jump_counts[:, t]) * z_jump[:, t]
            )

            drift = (params.mu - 0.5 * v_pos - params.lambda_j * kappa_j) * dt
            diffusion = np.sqrt(v_pos) * sqrt_dt * z1[:, t]
            log_s = log_s + drift + diffusion + jump_sum

            v = (
                v
                + params.kappa * (params.theta - v_pos) * dt
                + params.sigma * np.sqrt(v_pos) * sqrt_dt * w2
            )
            v = np.maximum(v, 0.0)

            s_paths[:, t + 1] = np.exp(log_s)
            v_paths[:, t + 1] = v

    if return_variance:
        return s_paths, v_paths
    return s_paths


def generate_svj_paths_batch(
    prior_min: Mapping[str, float],
    prior_max: Mapping[str, float],
    num_param_samples: int,
    num_paths: int,
    num_steps: int,
    *,
    dt: float = 1.0,
    rng: np.random.Generator | int | None = None,
    sampling: str = "lhs",
    use_numba: bool = False,
    return_variance: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]] | tuple[
    np.ndarray, np.ndarray, dict[str, np.ndarray]
]:
    """Sample parameters from priors and simulate SVJ paths for each sample.

    Uses s0=1.0 and v0=theta. Set dt to override the step size (default 1.0).
    Use use_numba=True to run the time loop in a Numba-compiled function.
    """
    rng = _get_rng(rng)
    params = sample_svj_parameters(
        prior_min, prior_max, num_param_samples, rng=rng, method=sampling
    )
    if num_paths <= 0 or num_steps <= 0:
        raise ValueError("num_paths and num_steps must be positive.")
    if dt <= 0:
        raise ValueError("dt must be positive.")

    mu = params["mu"]
    kappa = params["kappa"]
    theta = params["theta"]
    sigma = params["sigma"]
    rho = params["rho"]
    lambda_j = params["lambda_j"]
    mu_j = params["mu_j"]
    sigma_j = params["sigma_j"]
    if np.any((rho < -1.0) | (rho > 1.0)):
        raise ValueError("rho must be in [-1, 1].")

    sqrt_dt = np.sqrt(dt)
    kappa_j = np.exp(mu_j + 0.5 * sigma_j**2) - 1.0

    z1 = np.ascontiguousarray(rng.standard_normal((num_param_samples, num_paths, num_steps)))
    z2 = np.ascontiguousarray(rng.standard_normal((num_param_samples, num_paths, num_steps)))
    z_jump = np.ascontiguousarray(
        rng.standard_normal((num_param_samples, num_paths, num_steps))
    )
    lam = (lambda_j * dt)[:, None, None]
    jump_counts = np.ascontiguousarray(
        rng.poisson(lam, size=(num_param_samples, num_paths, num_steps))
    )

    if use_numba:
        _require_numba()
        s_paths, v_paths = _svj_paths_batch_numba(
            mu,
            kappa,
            theta,
            sigma,
            rho,
            lambda_j,
            mu_j,
            sigma_j,
            dt,
            z1,
            z2,
            z_jump,
            jump_counts,
        )
    else:
        s_paths = np.empty((num_param_samples, num_paths, num_steps + 1), dtype=float)
        v_paths = np.empty((num_param_samples, num_paths, num_steps + 1), dtype=float)
        log_s = np.zeros((num_param_samples, num_paths), dtype=float)
        v = np.broadcast_to(theta[:, None], (num_param_samples, num_paths)).copy()
        s_paths[:, :, 0] = 1.0
        v_paths[:, :, 0] = theta[:, None]

        rho_c = np.sqrt(1.0 - rho**2)[:, None]
        dt2 = dt
        sqrt_dt2 = sqrt_dt
        mu2 = mu[:, None]
        kappa2 = kappa[:, None]
        theta2 = theta[:, None]
        sigma2 = sigma[:, None]
        rho2 = rho[:, None]
        lambda2 = lambda_j[:, None]
        mu_j2 = mu_j[:, None]
        sigma_j2 = sigma_j[:, None]
        kappa_j2 = kappa_j[:, None]

        for t in range(num_steps):
            v_pos = np.maximum(v, 0.0)
            w2 = rho2 * z1[:, :, t] + rho_c * z2[:, :, t]
            jump_sum = (
                mu_j2 * jump_counts[:, :, t]
                + sigma_j2 * np.sqrt(jump_counts[:, :, t]) * z_jump[:, :, t]
            )

            drift = (mu2 - 0.5 * v_pos - lambda2 * kappa_j2) * dt2
            diffusion = np.sqrt(v_pos) * sqrt_dt2 * z1[:, :, t]
            log_s = log_s + drift + diffusion + jump_sum

            v = v + kappa2 * (theta2 - v_pos) * dt2 + sigma2 * np.sqrt(v_pos) * sqrt_dt2 * w2
            v = np.maximum(v, 0.0)

            s_paths[:, :, t + 1] = np.exp(log_s)
            v_paths[:, :, t + 1] = v

    if return_variance:
        return s_paths, v_paths, params
    return s_paths, params
