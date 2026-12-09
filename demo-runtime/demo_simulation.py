"""Shared scenario evaluation for the local server and published browser demo."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import parse_qs

from .cellfree_core import generate_scenario, metrics, rates_from_powers, simulate_link


def simulate(query: str, predict_powers: Callable | None = None) -> dict:
    params = parse_qs(query, max_num_fields=16)

    def value(name: str, default: str) -> str:
        return params.get(name, [default])[0]

    aps = min(96, max(8, int(value("aps", "32"))))
    ues = min(24, max(2, int(value("ues", "8"))))
    if aps < ues:
        raise ValueError("AP 数量必须不少于 UE 数量")
    seed = int(value("seed", "2026"))
    cluster = min(aps, max(2, int(value("cluster", str(max(4, aps // 2))))))
    channel_model = value("channel_model", "rayleigh")
    csi_error_db = min(20.0, max(0.0, float(value("csi_error_db", "0"))))
    csi = {"csi_error_db": csi_error_db, "csi_seed": seed + 100_000}
    scenario = generate_scenario(
        n_aps=aps, n_ues=ues, ap_per_user=cluster, seed=seed, channel_model=channel_model,
    )

    fields = ("sum_rate", "p5_rate", "min_rate", "jain_fairness", "energy_efficiency", "total_power", "rates", "powers")
    methods = []
    for policy, label in (("equal", "Equal power"), ("max_min", "Max-min"), ("wmmse", "WMMSE"), ("sca", "SCA")):
        result = simulate_link(scenario, combiner="mr", power_policy=policy, **csi)
        methods.append({"method": label, **{key: result[key] for key in fields}})
    if predict_powers is not None:
        powers = predict_powers(scenario, **csi)
        rates = rates_from_powers(scenario, "mr", powers, **csi)
        methods.append({"method": "GNN policy", **metrics(rates, powers), "rates": rates.tolist(), "powers": powers.tolist()})

    return {
        "config": {"aps": aps, "ues": ues, "cluster": cluster, "seed": seed, "channel_model": channel_model, "csi_error_db": csi_error_db},
        "ap_xy": scenario.ap_xy.tolist(),
        "ue_xy": scenario.ue_xy.tolist(),
        "association": scenario.association.astype(int).tolist(),
        "methods": methods,
    }
