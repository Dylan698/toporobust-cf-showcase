"""NumPy inference for the published InterferenceGNN checkpoint."""

from __future__ import annotations

from os import PathLike

import numpy as np

from .cellfree_core import Scenario, sinr_matrix


def load_weights(path: str | PathLike[str]) -> dict[str, np.ndarray]:
    """Read the trained state dictionary from an array-only NumPy archive."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _linear(value: np.ndarray, weights: dict[str, np.ndarray], name: str) -> np.ndarray:
    return value @ weights[f"{name}.weight"].T + weights[f"{name}.bias"]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    magnitude = np.exp(-np.abs(value))
    return np.where(value >= 0, 1, magnitude) / (1 + magnitude)


def _silu(value: np.ndarray) -> np.ndarray:
    return value * _sigmoid(value)


def predict_powers(
    weights: dict[str, np.ndarray],
    scenario: Scenario,
    *,
    csi_error_db: float = 0.0,
    csi_seed: int | None = None,
) -> np.ndarray:
    """Predict powers using the MR graph used by the original demo."""
    user_count = scenario.h.shape[1]
    desired, (interference, noise) = sinr_matrix(
        scenario,
        "mr",
        np.ones(user_count),
        csi_error_db=csi_error_db,
        csi_seed=csi_seed,
    )
    log_epsilon = 1e-12
    node_features = np.stack(
        [
            np.log10(desired + log_epsilon),
            np.log10(noise + log_epsilon),
            np.log10(interference.sum(axis=1) + log_epsilon),
        ],
        axis=1,
    ).astype(np.float32)
    edge_features = np.log10(interference + log_epsilon).astype(np.float32)[..., None]
    neighbor_mask = 1 - np.eye(user_count, dtype=np.float32)
    neighbor_count = np.maximum(neighbor_mask.sum(axis=1, keepdims=True), 1)
    node_states = _linear(_silu(_linear(node_features, weights, "encoder.0")), weights, "encoder.2")

    for index in range(3):
        prefix = f"layers.{index}"
        edge_shape = (user_count, user_count, node_states.shape[1])
        sources = np.broadcast_to(node_states[:, None, :], edge_shape)
        neighbors = np.broadcast_to(node_states[None, :, :], edge_shape)
        edge_inputs = np.concatenate([sources, neighbors, edge_features], axis=-1)
        messages = _silu(_linear(edge_inputs, weights, f"{prefix}.edge_mlp.0"))
        messages = _silu(_linear(messages, weights, f"{prefix}.edge_mlp.2"))
        aggregate = (messages * neighbor_mask[..., None]).sum(axis=1) / neighbor_count
        update_inputs = np.concatenate([node_states, aggregate], axis=-1)
        update = _silu(_linear(update_inputs, weights, f"{prefix}.update.0"))
        residual = node_states + _linear(update, weights, f"{prefix}.update.2")
        centered = residual - residual.mean(axis=-1, keepdims=True)
        variance = np.mean(centered**2, axis=-1, keepdims=True)
        normalized = centered / np.sqrt(variance + 1e-5)
        node_states = normalized * weights[f"{prefix}.norm.weight"] + weights[f"{prefix}.norm.bias"]

    logits = _linear(_silu(_linear(node_states, weights, "head.0")), weights, "head.2")
    # The published checkpoint uses InterferenceGNN's default p_max of 1.
    return _sigmoid(logits.squeeze(-1))
