#!/usr/bin/env python3
"""Headless performance benchmark (200 / 1,000 / 5,000 NPCs) and 100-year multi-seed experiment."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402


def bench_scale() -> list[dict]:
    results = []
    # 4 nations -> npc_per_nation = 50 (200), 250 (1000), 1250 (5000)
    for total_npcs in (200, 1000, 5000):
        per_n = total_npcs // 4
        model = S.BalancedNationSim(npc_per_nation=per_n, seed=42, wars_enabled=True, preset="four_corners")
        t0 = time.perf_counter()
        model.step(S.TOTAL_TICKS)
        dt = time.perf_counter() - t0
        errs = model.verify_invariants()
        results.append({
            "total_npcs": total_npcs,
            "ticks": S.TOTAL_TICKS,
            "elapsed_s": round(dt, 3),
            "ticks_per_sec": round(S.TOTAL_TICKS / max(dt, 1e-9), 1),
            "invariants_ok": len(errs) == 0,
            "errors": errs[:3],
        })
    return results


def main() -> None:
    print("=== SCALE BENCHMARK (100 years = 1,200 ticks, 4 nations) ===", flush=True)
    scale = bench_scale()
    for r in scale:
        print(
            f"  {r['total_npcs']:5d} NPCs: {r['elapsed_s']:6.3f}s | {r['ticks_per_sec']:7.1f} ticks/s | invariants_ok={r['invariants_ok']}",
            flush=True,
        )

    print("\n=== 100-YEAR MULTI-SEED EXPERIMENT (seeds 1..5, 200 NPCs, wars=True) ===", flush=True)
    exp = S.run_multi_seed_experiment(seeds=[1, 2, 3, 4, 5], npc_per_nation=50, wars_enabled=True, preset="four_corners")
    print(json.dumps(exp, indent=2), flush=True)


if __name__ == "__main__":
    main()
