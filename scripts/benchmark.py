#!/usr/bin/env python3
"""Performance benchmark + 20-seed × 5-interaction-scenario study for Balanced Nation v0.4.0."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from app.sim import BalancedNationSim, INTERACTION_PRESETS, NUM_TECHS, TOTAL_TICKS


def _run_one(args):
    inter, seed, npc_per_nation = args
    sim = BalancedNationSim(
        preset="three_models",
        npc_per_nation=npc_per_nation,
        seed=seed,
        wars_enabled=True,
        interaction=inter,
    )
    sim.step(TOTAL_TICKS)
    inv_err = sim.verify_invariants()
    assert not inv_err, f"Invariant error ({inter}, seed={seed}): {inv_err}"
    return [sim.nation_metrics(i) for i in range(sim.num_nations)]


def _ci95(vals):
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci = 1.96 * s / math.sqrt(max(arr.size, 1))
    return m, ci, s


def _welch_t(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    va = float(np.var(a, ddof=1)) if a.size > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if b.size > 1 else 0.0
    denom = math.sqrt(va / max(a.size, 1) + vb / max(b.size, 1))
    return 0.0 if denom < 1e-9 else float((np.mean(a) - np.mean(b)) / denom)


def bench_scale():
    print("=== SCALE BENCHMARK (3 Models, 100Y = 1,200 ticks) ===")
    out = []
    for npc_per in (66, 333, 1666):
        t0 = time.perf_counter()
        sim = BalancedNationSim(preset="three_models", npc_per_nation=npc_per, seed=42, wars_enabled=True)
        sim.step(TOTAL_TICKS)
        dt = time.perf_counter() - t0
        tps = TOTAL_TICKS / dt
        ok = len(sim.verify_invariants()) == 0
        row = {"n_agents": sim.n_agents, "seconds": round(dt, 2), "ticks_per_sec": round(tps, 1), "invariants_ok": ok}
        out.append(row)
        print(f"  {sim.n_agents:5d} NPCs -> {tps:6.1f} ticks/s ({dt:.2f} s) | invariants_ok={ok}")
    return out


def study_scenarios(n_seeds: int = 20, npc_per_nation: int = 150):
    scenarios = ["open", "limited_trade", "autarky", "no_alliances", "isolated"]
    seeds = list(range(100, 100 + n_seeds))
    workers = min(os.cpu_count() or 4, 8)
    print(f"\n=== 20-SEED × 5-SCENARIO STUDY ({npc_per_nation} NPCs/nation = {npc_per_nation*3} NPCs/world, {workers} workers) ===")

    t0 = time.perf_counter()
    payload = {"version": "0.4.0", "seeds": n_seeds, "npc_per_nation": npc_per_nation, "num_techs": NUM_TECHS, "scenarios": []}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for inter in scenarios:
            runs = list(ex.map(_run_one, [(inter, s, npc_per_nation) for s in seeds]))
            label = INTERACTION_PRESETS[inter]["label"]
            nations_out = []
            raw_by_n = {0: {}, 1: {}, 2: {}}
            print(f"\n--- Scenario: {label} ({inter}) ---")
            for i in range(3):
                name = runs[0][i]["name"]
                fin = runs[0][i]["finance"]
                mon = runs[0][i]["money"]
                def getv(k): return [r[i][k] for r in runs]
                g_m, g_ci, _ = _ci95(getv("gini"))
                gdp_m, gdp_ci, _ = _ci95(getv("gdp_real_pc"))
                cpi_vals = getv("cpi")
                cagr_vals = [(max(c, 0.01) ** (1.0 / 100.0) - 1.0) * 100.0 for c in cpi_vals]
                cagr_m, cagr_ci, _ = _ci95(cagr_vals)
                cpi_m, cpi_ci, _ = _ci95(cpi_vals)
                pov_m, pov_ci, _ = _ci95(getv("poverty_pct"))
                dbt_m, dbt_ci, _ = _ci95(getv("total_debt"))
                def_m, def_ci, _ = _ci95(getv("defaults"))
                liq_m, liq_ci, _ = _ci95(getv("liquidations"))
                war_m, war_ci, _ = _ci95(getv("wars_fought"))
                tch_m, tch_ci, _ = _ci95(getv("techs_count"))
                trd_m, _, _ = _ci95(getv("trade_volume"))
                for k, v in [("gini", getv("gini")), ("gdp", getv("gdp_real_pc")), ("cagr", cagr_vals), ("pov", getv("poverty_pct")), ("tech", getv("techs_count")), ("wars", getv("wars_fought"))]:
                    raw_by_n[i][k] = v
                nations_out.append({
                    "name": name, "finance": fin, "money": mon,
                    "gini": round(g_m, 3), "gini_ci": round(g_ci, 3),
                    "gdp": round(gdp_m, 1), "gdp_ci": round(gdp_ci, 1),
                    "cpi": round(cpi_m, 2), "cpi_ci": round(cpi_ci, 2),
                    "cpi_yr_pct": round(cagr_m, 2), "cpi_yr_ci": round(cagr_ci, 2),
                    "poverty": round(pov_m, 1), "poverty_ci": round(pov_ci, 1),
                    "debt": round(dbt_m, 0), "debt_ci": round(dbt_ci, 0),
                    "defaults": round(def_m, 2), "liquidations": round(liq_m, 1),
                    "wars": round(war_m, 2), "wars_ci": round(war_ci, 2),
                    "techs": round(tch_m, 2), "techs_ci": round(tch_ci, 2),
                    "trade_vol": round(trd_m, 0),
                })
                print(
                    f"  {name:12s} | Gini {g_m:.3f}±{g_ci:.3f} | GDP {gdp_m:5.1f}±{gdp_ci:4.1f} | CPI/yr {cagr_m:4.2f}±{cagr_ci:4.2f}% "
                    f"| Pov {pov_m:4.1f}±{pov_ci:3.1f}% | Debt {dbt_m:7.0f} | Def/Liq {def_m:.1f}/{liq_m:.0f} "
                    f"| Wars {war_m:4.1f}±{war_ci:3.1f} | Tech {tch_m:4.1f}±{tch_ci:3.1f}/{NUM_TECHS}"
                )
            # Welch's t summary for key metrics (Al-Mizan vs Novaterra, Al-Mizan vs Satoshi, Novaterra vs Satoshi)
            t_stats = {}
            for k in ("gini", "gdp", "cagr", "pov", "tech"):
                t01 = round(_welch_t(raw_by_n[0][k], raw_by_n[1][k]), 2)
                t02 = round(_welch_t(raw_by_n[0][k], raw_by_n[2][k]), 2)
                t12 = round(_welch_t(raw_by_n[1][k], raw_by_n[2][k]), 2)
                t_stats[k] = {"alm_vs_nov": t01, "alm_vs_sat": t02, "nov_vs_sat": t12}
            print("  Welch t (|t|>=2.09 => p<0.05):", json.dumps(t_stats))
            payload["scenarios"].append({"id": inter, "label": label, "nations": nations_out, "welch_t": t_stats})

    print(f"\nCompleted 100 simulations in {time.perf_counter() - t0:.1f} s.")
    out_path = Path(__file__).resolve().parent.parent / "app" / "scenarios_v04.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")
    return payload


if __name__ == "__main__":
    bench_scale()
    study_scenarios(n_seeds=20, npc_per_nation=150)
