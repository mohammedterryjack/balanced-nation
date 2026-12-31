#!/usr/bin/env python3
"""Automated self-play harness for Balanced Nation.

Runs 5 distinct citizen strategies across all 4 nations and multiple seeds to detect:
- Dominant / degenerate strategies
- Exploit loops (infinite cash)
- Economic collapse or zero-variance dullness
- Player agency (does playing actively beat passive idling?)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402


def run_strategy(strategy: str, player_nation: int, seed: int) -> dict:
    m = S.BalancedNationSim(npc_per_nation=25, seed=seed, wars_enabled=True, player_nation=player_nation, preset="four_corners")
    rng = np.random.default_rng(seed + 1000)
    actions_taken = 0
    actions_ok = 0

    for year in range(100):
        # Player acts once every 6 months (200 decisions over 100 years)
        for half in range(2):
            if strategy == "idle":
                pass
            elif strategy == "worker":
                act = "work" if half == 0 else "deposit"
                r = m.player_action(act)
                actions_taken += 1
                actions_ok += int(r["ok"])
            elif strategy == "investor":
                act = "deposit" if m.cash[0] > m.price_food[int(m.nation[0])] * 8 else "work"
                r = m.player_action(act)
                actions_taken += 1
                actions_ok += int(r["ok"])
            elif strategy == "entrepreneur":
                if m.debt[0] > m.price_food[int(m.nation[0])] * 10:
                    act = "repay"
                elif half == 0:
                    act = "borrow"
                else:
                    act = "work"
                r = m.player_action(act)
                actions_taken += 1
                actions_ok += int(r["ok"])
            elif strategy == "philanthropist":
                act = "charity" if (half == 1 and m.cash[0] > 40) else "work"
                r = m.player_action(act)
                actions_taken += 1
                actions_ok += int(r["ok"])
            elif strategy == "random":
                act = str(rng.choice(["work", "buy_food", "sell_tools", "deposit", "withdraw", "borrow", "repay", "charity", "speculate"]))
                r = m.player_action(act)
                actions_taken += 1
                actions_ok += int(r["ok"])
            m.step(6)

    errs = m.verify_invariants()
    st = m.get_state()
    p = st["player"]
    # Real net wealth (deflated by nation CPI so fiat nominal inflation doesn't fake wealth!)
    n_cpi = max(st["nations"][p["nation"]]["cpi"], 0.01)
    return {
        "strategy": strategy,
        "nation": p["nation_name"],
        "real_wealth": round(p["net_wealth"] / n_cpi, 1),
        "community": round(p["charity_given"] / n_cpi + p["trust"] * 50.0, 1),
        "generation": p["generation"],
        "actions_ok_pct": round(100.0 * actions_ok / max(actions_taken, 1), 1),
        "invariants_ok": len(errs) == 0,
    }


def main() -> None:
    strategies = ["idle", "worker", "investor", "entrepreneur", "philanthropist", "random"]
    print("=== SELF-PLAY STRATEGY AUDIT (averaged across seeds 1..3, Nation 0 Islamic & Nation 3 Interest) ===", flush=True)
    for nation_id in (0, 3):
        print(f"\n--- Starting in Nation {nation_id} ({S.DEFAULT_PRESETS['four_corners'][nation_id]['name']}) ---", flush=True)
        for strat in strategies:
            runs = [run_strategy(strat, nation_id, s) for s in (1, 2, 3)]
            rw = float(np.mean([r["real_wealth"] for r in runs]))
            cm = float(np.mean([r["community"] for r in runs]))
            ok = all(r["invariants_ok"] for r in runs)
            ap = float(np.mean([r["actions_ok_pct"] for r in runs]))
            print(f"  {strat:15s} | real_wealth={rw:7.1f} | community={cm:6.1f} | ok_rate={ap:5.1f}% | inv_ok={ok}", flush=True)


if __name__ == "__main__":
    main()
