#!/usr/bin/env python3
"""v0.3 Scale benchmark (200 / 1,000 / 5,000 NPCs) and 20-seed 95% CI study (Islamic, Interest Fiat, DeFi Crypto)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402


def bench_scale() -> list[dict]:
    results = []
    for total_npcs in (200, 1000, 5000):
        per_n = max(10, total_npcs // 3)
        model = S.BalancedNationSim(npc_per_nation=per_n, seed=42, wars_enabled=True, preset="three_models")
        t0 = time.perf_counter()
        model.step(S.TOTAL_TICKS)
        dt = time.perf_counter() - t0
        errs = model.verify_invariants()
        results.append({
            "total_npcs": model.n_agents,
            "ticks": S.TOTAL_TICKS,
            "elapsed_s": round(dt, 3),
            "ticks_per_sec": round(S.TOTAL_TICKS / max(dt, 1e-9), 1),
            "invariants_ok": len(errs) == 0,
        })
    return results


def welch_t(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = math.sqrt(va / len(a) + vb / len(b) + 1e-12)
    return float((np.mean(a) - np.mean(b)) / se)


def run_20_seed_study() -> dict:
    seeds = list(range(1, 21))
    per_seed = []
    for s in seeds:
        m = S.BalancedNationSim(npc_per_nation=60, seed=s, wars_enabled=True, preset="three_models")
        m.step(S.TOTAL_TICKS)
        per_seed.append([m.nation_metrics(i) for i in range(3)])

    summary = []
    raw = {i: {} for i in range(3)}
    for i in range(3):
        rec = {
            "name": per_seed[0][i]["name"],
            "finance": per_seed[0][i]["finance"],
            "money": per_seed[0][i]["money"],
        }
        for key in ("gini", "gdp_real_pc", "cpi", "poverty_pct", "total_debt", "defaults", "liquidations", "wars_fought", "techs_count"):
            vals = np.array([r[i][key] for r in per_seed], dtype=np.float64)
            raw[i][key] = vals
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1))
            ci95 = 1.96 * std / math.sqrt(len(vals))
            rec[key + "_mean"] = round(mean, 3)
            rec[key + "_std"] = round(std, 3)
            rec[key + "_ci95"] = round(ci95, 3)
        rec["cpi_cagr_pct"] = round((max(rec["cpi_mean"], 0.01) ** (1.0 / 100.0) - 1.0) * 100.0, 2)
        summary.append(rec)

    comparisons = {}
    for label, a, b in (
        ("islamic_vs_interest_fiat", 0, 1),
        ("islamic_vs_defi_crypto", 0, 2),
        ("interest_fiat_vs_defi_crypto", 1, 2),
    ):
        comparisons[label] = {}
        for key in ("gini", "gdp_real_pc", "cpi", "poverty_pct", "total_debt", "techs_count"):
            t_v = welch_t(raw[a][key], raw[b][key])
            comparisons[label][key] = {"t": round(t_v, 2), "robust_p05": abs(t_v) >= 2.09}

    return {"seeds": len(seeds), "npc_per_nation": 60, "nations": summary, "comparisons": comparisons}


def main() -> None:
    print("=== v0.3 SCALE BENCHMARK (100 years = 1,200 ticks, 3 models: Islamic, Interest Fiat, DeFi Crypto) ===", flush=True)
    for r in bench_scale():
        print(f"  {r['total_npcs']:5d} NPCs: {r['elapsed_s']:6.3f}s | {r['ticks_per_sec']:7.1f} ticks/s | invariants_ok={r['invariants_ok']}", flush=True)

    print("\n=== 20-SEED 100-YEAR STUDY (95% CIs, endowments shuffled per seed, wars=True) ===", flush=True)
    print(json.dumps(run_20_seed_study(), indent=2), flush=True)


if __name__ == "__main__":
    main()
