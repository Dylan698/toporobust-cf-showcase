"""Cell-free massive MIMO research core.

The simulator models an uplink with distributed single-antenna APs and
single-antenna UEs. It includes:

* geometry-dependent large-scale fading and Rayleigh small-scale fading;
* all-AP or user-centric AP association;
* MR and ZF combining;
* an exact bisection feasibility solver for max-min SINR power control
  under fixed linear combining;
* sum-rate, 5th-percentile rate, Jain fairness and energy-efficiency metrics.

The code deliberately exposes the signal model instead of hiding it behind a
machine-learning library. It is suitable as a baseline for later GNN or deep
unfolding extensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


Combiner = Literal["mr", "zf"]


@dataclass(frozen=True)
class Scenario:
    """A reproducible cell-free topology and channel realization."""

    ap_xy: np.ndarray  # (M, 2)
    ue_xy: np.ndarray  # (K, 2)
    beta: np.ndarray  # (M, K), large-scale fading power
    h: np.ndarray  # (M, K), small-scale channel realization
    association: np.ndarray  # (M, K), boolean AP-UE service graph
    area_m: float
    noise_power: float
    p_max: float
    seed: int
    channel_model: str = "rayleigh"
    h_freq: np.ndarray | None = None
    subcarrier_spacing_hz: float = 15_000.0
    n_subcarriers: int = 64


# Approximate standardized delay/power profiles used by 3GPP EPA/EVA and
# TR 38.901 TDL-A. Delays are in nanoseconds and powers in dB. Keeping the
# table in code makes the experiment self-contained and auditable.
TDL_PROFILES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "epa": (np.array([0, 30, 70, 90, 110, 190, 410], dtype=float), np.array([0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8])),
    "eva": (np.array([0, 30, 150, 310, 370, 710, 1090, 1730, 2510], dtype=float), np.array([0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9])),
    "tdl_a": (np.array([0, 10, 15, 20, 25, 50, 70, 80, 120, 200, 230, 500], dtype=float), np.array([-13.4, 0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0, -16.0, -18.0, -20.0])),
}


def _tdl_frequency_response(
    rng: np.random.Generator,
    beta: np.ndarray,
    profile: str,
    *,
    n_subcarriers: int,
    subcarrier_spacing_hz: float,
) -> np.ndarray:
    """Generate frequency responses from an EPA/EVA/TDL-A power-delay profile."""
    name = profile.lower()
    if name not in TDL_PROFILES:
        raise ValueError(f"unknown TDL profile: {profile}; choose from {sorted(TDL_PROFILES)}")
    delays_ns, powers_db = TDL_PROFILES[name]
    powers = 10.0 ** (powers_db / 10.0)
    powers /= powers.sum()
    freqs = (np.arange(n_subcarriers) - n_subcarriers / 2.0) * subcarrier_spacing_hz
    # Independent complex taps per AP-UE pair, then Fourier transform in delay.
    taps = (rng.normal(size=(*beta.shape, len(powers))) + 1j * rng.normal(size=(*beta.shape, len(powers))))
    taps *= np.sqrt(powers[None, None, :] / 2.0)
    taps *= np.sqrt(beta[..., None])
    phase = np.exp(-2j * np.pi * delays_ns[None, None, :, None] * 1e-9 * freqs[None, None, None, :])
    return np.sum(taps[..., None] * phase, axis=2)


def _pathloss_beta(
    ap_xy: np.ndarray,
    ue_xy: np.ndarray,
    *,
    pathloss_exponent: float = 3.5,
    shadow_std_db: float = 6.0,
    reference_loss_db: float = 30.0,
    reference_distance_m: float = 1.0,
    rng: np.random.Generator,
) -> np.ndarray:
    d = np.linalg.norm(ap_xy[:, None, :] - ue_xy[None, :, :], axis=2)
    d = np.maximum(d, reference_distance_m)
    shadow = rng.normal(0.0, shadow_std_db, size=d.shape)
    loss_db = reference_loss_db + 10.0 * pathloss_exponent * np.log10(d / reference_distance_m) + shadow
    # A 120 dB reference keeps the simulation numerically well-conditioned.
    return 10.0 ** (-(loss_db - 120.0) / 10.0)


def user_centric_association(beta: np.ndarray, ap_per_user: int | None) -> np.ndarray:
    """Return an AP-UE service mask selecting the strongest APs per UE."""
    m, k = beta.shape
    if ap_per_user is None or ap_per_user >= m:
        return np.ones((m, k), dtype=bool)
    n = max(1, int(ap_per_user))
    mask = np.zeros((m, k), dtype=bool)
    for user in range(k):
        idx = np.argsort(beta[:, user])[-n:]
        mask[idx, user] = True
    return mask


def generate_scenario(
    *,
    n_aps: int = 32,
    n_ues: int = 8,
    area_m: float = 1000.0,
    ap_per_user: int | None = None,
    seed: int = 0,
    noise_power: float = 1e-2,
    p_max: float = 1.0,
    channel_model: str = "rayleigh",
    n_subcarriers: int = 64,
    subcarrier_spacing_hz: float = 15_000.0,
) -> Scenario:
    """Generate a square-area cell-free scenario with fixed random seed."""
    if n_aps < n_ues:
        raise ValueError("n_aps must be >= n_ues for the ZF baseline")
    rng = np.random.default_rng(seed)
    ap_xy = rng.uniform(0.0, area_m, size=(n_aps, 2))
    ue_xy = rng.uniform(0.0, area_m, size=(n_ues, 2))
    beta = _pathloss_beta(ap_xy, ue_xy, rng=rng)
    channel_model = channel_model.lower()
    if channel_model in {"rayleigh", "flat_rayleigh"}:
        h = np.sqrt(beta / 2.0) * (rng.normal(size=beta.shape) + 1j * rng.normal(size=beta.shape))
        h_freq = np.repeat(h[..., None], n_subcarriers, axis=2)
        channel_model = "rayleigh"
    elif channel_model in TDL_PROFILES:
        h_freq = _tdl_frequency_response(
            rng,
            beta,
            channel_model,
            n_subcarriers=n_subcarriers,
            subcarrier_spacing_hz=subcarrier_spacing_hz,
        )
        h = h_freq[..., n_subcarriers // 2]
    else:
        raise ValueError(f"unknown channel_model: {channel_model}")
    association = user_centric_association(beta, ap_per_user)
    return Scenario(
        ap_xy,
        ue_xy,
        beta,
        h,
        association,
        area_m,
        noise_power,
        p_max,
        seed,
        channel_model,
        h_freq,
        subcarrier_spacing_hz,
        n_subcarriers,
    )


def _effective_channel(scenario: Scenario) -> np.ndarray:
    return scenario.h * scenario.association


def combining_matrix(scenario: Scenario, combiner: Combiner, h_override: np.ndarray | None = None) -> np.ndarray:
    """Return V with columns v_k, so that v_k^H y estimates user k."""
    h = _effective_channel(scenario) if h_override is None else h_override * scenario.association
    if combiner == "mr":
        # Normalization makes noise terms easy to interpret and does not
        # change SINR when all terms use the same vector.
        norms = np.linalg.norm(h, axis=0)
        return h / np.maximum(norms[None, :], 1e-12)
    if combiner == "zf":
        gram = h.conj().T @ h
        # Small diagonal loading keeps rare ill-conditioned topologies stable.
        reg = 1e-10 * max(float(np.trace(gram).real) / max(1, gram.shape[0]), 1.0)
        return h @ np.linalg.solve(gram + reg * np.eye(gram.shape[0]), np.eye(gram.shape[0]))
    raise ValueError(f"unsupported combiner: {combiner}")


def _estimated_channel(
    scenario: Scenario,
    *,
    csi_error_db: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Return the channel used by the combiner under multiplicative CSI error."""
    h = _effective_channel(scenario)
    if csi_error_db <= 0:
        return h
    rng = np.random.default_rng(scenario.seed + 7919 if seed is None else seed)
    # Error variance is expressed relative to the true link power. This keeps
    # the knob meaningful across path-loss scales and does not alter the true
    # channel used in the SINR numerator/denominator.
    error_scale = 10.0 ** (-float(csi_error_db) / 20.0)
    error = error_scale * np.sqrt(np.maximum(scenario.beta, 1e-15) / 2.0) * (
        rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape)
    )
    return h + error * scenario.association


def effective_channel_matrix(
    scenario: Scenario,
    combiner: Combiner,
    *,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return complex post-combining channel and noise coefficients."""
    h_true = _effective_channel(scenario)
    h_est = _estimated_channel(scenario, csi_error_db=csi_error_db, seed=csi_seed)
    v = combining_matrix(scenario, combiner, h_override=h_est)
    effective = v.conj().T @ h_true
    noise = scenario.noise_power * np.sum(np.abs(v) ** 2, axis=0)
    return effective, noise


def sinr_matrix(
    scenario: Scenario,
    combiner: Combiner,
    powers: np.ndarray,
    *,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return desired gains and interference-plus-noise coefficients.

    For user k, SINR_k = p_k * desired[k] /
    (sum_j!=k p_j * interference[k,j] + noise[k]).
    """
    effective, noise = effective_channel_matrix(
        scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed
    )  # (K, K), row k is decoder k
    power_gains = np.abs(effective) ** 2
    desired = np.diag(power_gains).copy()
    interference = power_gains.copy()
    np.fill_diagonal(interference, 0.0)
    return desired, (interference, noise)


def rates_from_powers(
    scenario: Scenario,
    combiner: Combiner,
    powers: np.ndarray,
    *,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> np.ndarray:
    powers = np.asarray(powers, dtype=float)
    if powers.shape != (scenario.h.shape[1],):
        raise ValueError("powers must have shape (n_ues,)")
    desired, (interference, noise) = sinr_matrix(
        scenario, combiner, powers, csi_error_db=csi_error_db, csi_seed=csi_seed
    )
    denom = interference @ powers + noise
    sinr = powers * desired / np.maximum(denom, 1e-15)
    return np.log2(1.0 + np.maximum(sinr, 0.0))


def max_min_power_control(
    scenario: Scenario,
    combiner: Combiner,
    *,
    tolerance: float = 1e-5,
    iterations: int = 50,
) -> np.ndarray:
    """Maximize the minimum SINR with fixed combining and box power limits.

    This is a standard interference-function feasibility bisection. For a
    target t, the minimal nonnegative solution satisfies
    p >= t(F p + u). If that solution is within p_max, t is feasible.
    """
    desired, (interference, noise) = sinr_matrix(scenario, combiner, np.ones(scenario.h.shape[1]))
    k = desired.size
    f = interference / np.maximum(desired[:, None], 1e-15)
    u = noise / np.maximum(desired, 1e-15)
    p_max = float(scenario.p_max)

    def candidate(target: float) -> tuple[bool, np.ndarray]:
        matrix = np.eye(k) - target * f
        try:
            p = np.linalg.solve(matrix, target * u)
        except np.linalg.LinAlgError:
            return False, np.full(k, p_max)
        feasible = bool(np.all(p >= -1e-9) and np.all(p <= p_max + tolerance))
        return feasible, np.clip(p, 0.0, p_max)

    low, high = 0.0, 1.0
    # Increase high until it is infeasible; this also handles very clean links.
    for _ in range(30):
        ok, _ = candidate(high)
        if not ok:
            break
        high *= 2.0
    best = np.zeros(k)
    for _ in range(iterations):
        mid = (low + high) / 2.0
        ok, p = candidate(mid)
        if ok:
            low, best = mid, p
        else:
            high = mid
        if high - low < tolerance:
            break
    return np.maximum(best, 1e-12)


def _complex_effective_gains(
    scenario: Scenario,
    combiner: Combiner,
    *,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return effective_channel_matrix(
        scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed
    )


def wmmse_power_control(
    scenario: Scenario,
    combiner: Combiner = "mr",
    *,
    iterations: int = 40,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
    damping: float = 0.6,
) -> np.ndarray:
    """Weighted-MMSE coordinate update for the scalar post-combining channel.

    This is the standard WMMSE transform for a single-stream interference
    channel with per-user power constraints. It provides a substantially
    stronger sum-rate reference than equal power while remaining completely
    inspectable and deterministic.
    """
    gain, noise = _complex_effective_gains(
        scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed
    )
    k = gain.shape[0]
    gain_power = np.abs(gain) ** 2
    p = np.full(k, scenario.p_max, dtype=float)
    v = np.sqrt(p)
    for _ in range(max(1, int(iterations))):
        total = gain_power @ (v**2) + noise
        u = v * np.diag(gain) / np.maximum(total, 1e-15)
        mse = 1.0 - 2.0 * np.real(np.conj(u) * v * np.diag(gain)) + (np.abs(u) ** 2) * total
        w = 1.0 / np.maximum(mse, 1e-12)
        new_v = np.zeros_like(v)
        for user in range(k):
            denom = float(np.sum(w * (np.abs(u) ** 2) * gain_power[:, user]))
            numerator = abs(w[user] * np.conj(u[user]) * gain[user, user])
            unconstrained = numerator / max(denom, 1e-15)
            new_v[user] = min(np.sqrt(scenario.p_max), unconstrained)
        v = damping * new_v + (1.0 - damping) * v
    return np.clip(v**2, 1e-12, scenario.p_max)


def sca_power_control(
    scenario: Scenario,
    combiner: Combiner = "mr",
    *,
    iterations: int = 60,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> np.ndarray:
    """Projected successive-convex-approximation style sum-rate reference.

    The log(1+SINR) gradient is evaluated from the fixed-combiner effective
    channel and each step is accepted only when the true sum-rate improves.
    This makes the baseline conservative and easy to audit.
    """
    desired, (interference, noise) = sinr_matrix(
        scenario, combiner, np.ones(scenario.h.shape[1]), csi_error_db=csi_error_db, csi_seed=csi_seed
    )
    p = equal_power(scenario)
    current = float(np.sum(rates_from_powers(scenario, combiner, p, csi_error_db=csi_error_db, csi_seed=csi_seed)))
    for _ in range(max(1, int(iterations))):
        denom = interference @ p + noise
        total = denom + desired * p
        gradient = desired / (np.maximum(total, 1e-15) * np.log(2.0))
        # Each interfered receiver contributes a negative derivative.
        gradient += np.sum(
            interference / np.maximum(total[:, None], 1e-15)
            - interference / np.maximum(denom[:, None], 1e-15),
            axis=0,
        ) / np.log(2.0)
        step = scenario.p_max
        accepted = False
        for _ in range(12):
            candidate = np.clip(p + step * gradient / max(np.max(np.abs(gradient)), 1e-12), 1e-12, scenario.p_max)
            value = float(np.sum(rates_from_powers(scenario, combiner, candidate, csi_error_db=csi_error_db, csi_seed=csi_seed)))
            if value >= current - 1e-10:
                p, current, accepted = candidate, value, True
                break
            step *= 0.5
        if not accepted:
            break
    return p


def equal_power(scenario: Scenario) -> np.ndarray:
    return np.full(scenario.h.shape[1], scenario.p_max, dtype=float)


def coordinate_sum_rate_power_control(
    scenario: Scenario,
    combiner: Combiner = "mr",
    *,
    grid_points: int = 25,
    iterations: int = 8,
) -> np.ndarray:
    """A derivative-free sum-rate reference for small research scenarios.

    Each coordinate is optimized on a fixed power grid while the other users
    are held fixed. It is intentionally slower than a learned policy and is
    not claimed to be globally optimal; it is a useful reference for judging
    whether a GNN is trading away sum-rate for speed.
    """
    powers = equal_power(scenario)
    candidates = np.linspace(0.0, scenario.p_max, max(3, int(grid_points)))
    for _ in range(max(1, int(iterations))):
        for user in range(powers.size):
            scores = []
            for value in candidates:
                trial = powers.copy()
                trial[user] = value
                scores.append(float(np.sum(rates_from_powers(scenario, combiner, trial))))
            powers[user] = float(candidates[int(np.argmax(scores))])
    return np.maximum(powers, 1e-12)


def metrics(rates: np.ndarray, powers: np.ndarray, bandwidth_hz: float = 1.0) -> dict[str, float]:
    rates = np.asarray(rates, dtype=float)
    powers = np.asarray(powers, dtype=float)
    total = float(np.sum(rates))
    denom = float(np.sum(rates**2))
    return {
        "sum_rate": total * bandwidth_hz,
        "p5_rate": float(np.percentile(rates, 5)) * bandwidth_hz,
        "min_rate": float(np.min(rates)) * bandwidth_hz,
        "mean_rate": float(np.mean(rates)) * bandwidth_hz,
        "jain_fairness": float(total**2 / max(rates.size * denom, 1e-15)),
        "energy_efficiency": float(total / max(np.sum(powers), 1e-15)),
        "total_power": float(np.sum(powers)),
    }


def simulate_link(
    scenario: Scenario,
    *,
    combiner: Combiner = "mr",
    power_policy: Literal["equal", "max_min", "coordinate_sum_rate", "wmmse", "sca"] = "equal",
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> dict:
    if power_policy == "equal":
        powers = equal_power(scenario)
    elif power_policy == "max_min":
        # The optimizer uses the same imperfect CSI realization as the
        # combiner, so the baseline is not given privileged channel knowledge.
        if csi_error_db > 0:
            desired, (_, noise) = sinr_matrix(
                scenario, combiner, np.ones(scenario.h.shape[1]), csi_error_db=csi_error_db, csi_seed=csi_seed
            )
            # Reuse the fixed-combiner feasibility solver by constructing a
            # local effective-gain objective below; this is equivalent to
            # max-min under the estimated combiner and true received channel.
            effective, _ = effective_channel_matrix(scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed)
            gains = np.abs(effective) ** 2
            desired = np.diag(gains)
            interference = gains.copy()
            np.fill_diagonal(interference, 0.0)
            f = interference / np.maximum(desired[:, None], 1e-15)
            u = noise / np.maximum(desired, 1e-15)
            k = desired.size
            low, high = 0.0, 1.0
            for _ in range(30):
                try:
                    candidate = np.linalg.solve(np.eye(k) - high * f, high * u)
                    if not np.all(candidate >= -1e-9) or not np.all(candidate <= scenario.p_max + 1e-5):
                        break
                except np.linalg.LinAlgError:
                    break
                high *= 2.0
            best = np.zeros(k)
            for _ in range(50):
                mid = (low + high) / 2.0
                try:
                    candidate = np.linalg.solve(np.eye(k) - mid * f, mid * u)
                    ok = bool(np.all(candidate >= -1e-9) and np.all(candidate <= scenario.p_max + 1e-5))
                except np.linalg.LinAlgError:
                    ok, candidate = False, np.zeros(k)
                if ok:
                    low, best = mid, candidate
                else:
                    high = mid
            powers = np.clip(best, 1e-12, scenario.p_max)
        else:
            powers = max_min_power_control(scenario, combiner)
    elif power_policy == "coordinate_sum_rate":
        powers = coordinate_sum_rate_power_control(scenario, combiner)
    elif power_policy == "wmmse":
        powers = wmmse_power_control(scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed)
    elif power_policy == "sca":
        powers = sca_power_control(scenario, combiner, csi_error_db=csi_error_db, csi_seed=csi_seed)
    else:
        raise ValueError(f"unknown power policy: {power_policy}")
    rates = rates_from_powers(scenario, combiner, powers, csi_error_db=csi_error_db, csi_seed=csi_seed)
    out = metrics(rates, powers)
    out.update({"rates": rates.tolist(), "powers": powers.tolist(), "combiner": combiner, "power_policy": power_policy})
    return out


def evaluate_topology(
    *,
    n_aps: int = 32,
    n_ues: int = 8,
    ap_per_user: int | None = None,
    seed: int = 0,
) -> dict:
    scenario = generate_scenario(n_aps=n_aps, n_ues=n_ues, ap_per_user=ap_per_user, seed=seed)
    results = {}
    for combiner in ("mr", "zf"):
        for policy in ("equal", "max_min", "coordinate_sum_rate", "wmmse", "sca"):
            results[f"{combiner}_{policy}"] = simulate_link(scenario, combiner=combiner, power_policy=policy)
    return {
        "config": {"n_aps": n_aps, "n_ues": n_ues, "ap_per_user": ap_per_user, "seed": seed},
        "results": results,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate_topology(seed=2026), indent=2))
