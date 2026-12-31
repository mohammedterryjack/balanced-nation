#!/usr/bin/env python3
"""Automated self-play harness for Balanced Nation v0.2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402


def run_strategy(strategy: str, player_nation: int, seed: int) -> dict:
    m = S.BalancedNationSim(npc_per_nation=25, seed=seed, wars_enabled=True, player_nation=player_nation, preset="four_corners")
    rng = np.random.default_rng(seed + 2026)
    actions_taken = 0
    actions_ok = 0

    if strategy == "woodcutter":
        m.player_action("choose_role", {"role": "woodcutter"})
    elif strategy == "smith":
        m.player_action("choose_role", {"role": "smith"})
    elif strategy == "exporter":
        m.player_action("choose_role", {"role": "merchant"})

    for year in range(100):
        for half in range(2):
            r = None
            if strategy == "idle":
                pass
            elif strategy == "woodcutter":
                r = m.player_action("work" if half == 0 else "sell_good", {"good": "wood"})
            elif strategy == "smith":
                if half == 0:
                    m.player_action("buy_good", {"good": "iron", "qty": 1.0})
                    m.player_action("buy_good", {"good": "wood", "qty": 1.0})
                    r = m.player_action("work")
                else:
                    r = m.player_action("sell_good", {"good": "tools"})
            elif strategy == "exporter":
                if half == 0:
                    r = m.player_action("work")
                else:
                    r = m.player_action("export_good", {"good": "spices", "target_nation": (int(m.nation[0]) + 1) % m.num_nations})
            elif strategy == "philanthropist":
                r = m.player_action("charity" if half == 1 else "work")
            elif strategy == "random":
                act = str(rng.choice(["work", "buy_good", "sell_good", "export_good", "deposit", "withdraw", "borrow", "repay", "charity", "speculate"]))
                g = str(rng.choice(S.GOOD_NAMES))
                r = m.player_action(act, {"good": g})
            if r is not None:
                actions_taken += 1
                actions_ok += int(r["ok"])
            m.step(6)

    errs = m.verify_invariants()
    st = m.get_state()
    p = st["player"]
    n_cpi = max(st["nations"][p["nation"]]["cpi"], 0.01)
    return {
        "real_wealth": round(p["net_wealth"] / n_cpi, 1),
        "community": round(p["charity_given"] / n_cpi + p["trust"] * 50.0, 1),
        "actions_ok_pct": round(100.0 * actions_ok / max(actions_taken, 1), 1),
        "invariants_ok": len(errs) == 0,
    }


def main() -> None:
    strategies = ["idle", "woodcutter", "smith", "exporter", "philanthropist", "random"]
    print("=== v0.2 SELF-PLAY AUDIT (seeds 1..3, Nation 0 Islamic & Nation 3 Interest) ===", flush=True)
    for nid in (0, 3):
        print(f"\n--- Starting in {S.DEFAULT_PRESETS['four_corners'][nid]['name']} ---", flush=True)
        for st in strategies:
            runs = [run_strategy(st, nid, s) for s in (1, 2, 3)]
            rw = float(np.mean([r["real_wealth"] for r in runs]))
            cm = float(np.mean([r["community"] for r in runs]))
            ap = float(np.mean([r["actions_ok_pct"] for r in runs]))
            ok = all(r["invariants_ok"] for r in runs)
            print(f"  {st:15s} | real_wealth={rw:7.1f} | community={cm:6.1f} | ok_rate={ap:5.1f}% | inv_ok={ok}", flush=True)


if __name__ == "__main__":
    main()
