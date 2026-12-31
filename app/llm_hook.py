"""Optional LLM dialogue hook for Balanced Nation.

The MVP runs with zero LLM memory footprint so it can share the 8 GB Jetson
Orin Nano alongside Keep the Beacon Lit (which holds Qwen2.5-3B in VRAM).
Future versions can point LLM_URL at a local llama-server to generate
in-character merchant/villager lines for the ~40 LOD NPCs near the player.
"""
from __future__ import annotations
import os
from typing import Optional

LLM_URL = os.environ.get("BALANCED_NATION_LLM_URL", "").strip()


def llm_enabled() -> bool:
    return bool(LLM_URL)


def citizen_line(nation_name: str, finance_law: str, job: str, mood: str) -> str:
    """Fast deterministic fallback line; swap in LLM call when LLM_URL is set."""
    if finance_law == "islamic":
        lines = {
            "farmer": f"Good harvest in {nation_name}. Zakat keeps the village fed.",
            "miner": "Fresh silver for the mint—honest weight, no funny paper.",
            "smith": "Tools sold on clear terms, no hidden interest.",
            "merchant": "Fair trade and profit-sharing keep caravans moving.",
            "banker": "Mudarabah partnerships share both gain and loss.",
            "soldier": "Defending our borders until peace is mediated.",
        }
    else:
        lines = {
            "farmer": f"Food prices moved again in {nation_name}. Watching my loan rate.",
            "miner": "Ore output is steady; the bank's credit keeps tools flowing.",
            "smith": "Borrowed at the policy rate to expand the forge.",
            "merchant": "Arbitraging spreads across borders—speculation is lively!",
            "banker": "Deposits are up; fractional reserves are humming.",
            "soldier": "War bonds funded our kit. Hoping for a quick treaty.",
        }
    return lines.get(job, f"Life goes on in {nation_name} ({mood}).")
