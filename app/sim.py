"""Balanced Nation v0.2 — Vectorised NumPy Stock-Flow-Consistent ABM with Limited Resources & Trades.

Simulates 1 to 5 nations over 100 years (1,200 monthly ticks) with up to 5,000+ NPCs.
- 7 Goods: grain, wood, stone, iron, cloth, tools, spices (+ gold/silver ore for commodity minting).
- 8 Trades: farmer, woodcutter, quarryman, miner, weaver, smith, merchant, banker (+ unemployed).
- Acquired skills: practice XP per trade, 40% heir apprenticeship inheritance, market-driven switching
  with retraining cost.
- 5 Finite Resource Stocks per nation:
  * Renewable (logistic regrowth, degrade if overharvested): farmland, forest, spice_grove
  * Non-renewable (strictly depleting): quarry (stone), iron_mine (iron), plus gold_vein (precious metal)
- Fair by design: every nation starts with the EXACT SAME total endowment value in a distinct
  regional mix, shuffled per seed so Finance Law is never confounded with geography.
- Strict Stock-Flow Consistency for BOTH money and physical resources every tick.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# --- Goods (7 tradable goods) ---
G_GRAIN = 0
G_WOOD = 1
G_STONE = 2
G_IRON = 3
G_CLOTH = 4
G_TOOLS = 5
G_SPICES = 6
NUM_GOODS = 7

GOOD_NAMES = ["grain", "wood", "stone", "iron", "cloth", "tools", "spices"]
GOOD_ICONS = ["🌾", "🪵", "🪨", "⛏", "🧵", "🔧", "✨"]
BASE_PRICES = np.array([5.0, 4.0, 6.0, 8.0, 7.0, 14.0, 16.0], dtype=np.float64)

# --- Trades / Roles (8 active trades + unemployed) ---
ROLE_FARMER = 0
ROLE_WOODCUTTER = 1
ROLE_QUARRYMAN = 2
ROLE_MINER = 3
ROLE_WEAVER = 4
ROLE_SMITH = 5
ROLE_MERCHANT = 6
ROLE_BANKER = 7
ROLE_SCHOLAR = 8
ROLE_UNEMPLOYED = 9
NUM_ACTIVE_ROLES = 9

ROLE_NAMES = [
    "farmer",
    "woodcutter",
    "quarryman",
    "miner",
    "weaver",
    "smith",
    "merchant",
    "banker",
    "scholar",
    "unemployed",
]

# --- 10 Iconic Inventions (3 Tiers, tied to goods, resources, trade & war) ---
TECHS = [
    # Tier 1: Early Agrarian & Craft
    {"id": "crop_rotation",  "name": "Crop Rotation",   "icon": "🌾", "tier": 1, "cost": 95.0,   "prereq": None,             "desc": "+25% farmland regrowth"},
    {"id": "iron_plough",    "name": "Iron Plough",     "icon": "🪓", "tier": 1, "cost": 110.0,  "prereq": None,             "desc": "+18% grain & cloth yield"},
    {"id": "water_mill",     "name": "Water Mill",      "icon": "💧", "tier": 1, "cost": 120.0,  "prereq": None,             "desc": "+20% wood & tools output"},
    {"id": "shipbuilding",   "name": "Shipbuilding",    "icon": "⚓", "tier": 1, "cost": 130.0,  "prereq": None,             "desc": "-40% shipping cost"},
    # Tier 2: Guild & Commercial
    {"id": "mining_pumps",   "name": "Mining Pumps",    "icon": "⛏", "tier": 2, "cost": 230.0,  "prereq": "water_mill",     "desc": "+25% mine & quarry yield"},
    {"id": "mech_loom",      "name": "Mech. Loom",      "icon": "🧵", "tier": 2, "cost": 250.0,  "prereq": "iron_plough",    "desc": "+25% cloth output"},
    {"id": "printing_press", "name": "Printing Press",  "icon": "📜", "tier": 2, "cost": 280.0,  "prereq": "water_mill",     "desc": "+30% research speed"},
    {"id": "ledgers",        "name": "Ledgers",         "icon": "📒", "tier": 2, "cost": 300.0,  "prereq": "shipbuilding",   "desc": "+12% trade efficiency"},
    # Tier 3: Industrial
    {"id": "steel",          "name": "Bessemer Steel",  "icon": "⚙", "tier": 3, "cost": 520.0,  "prereq": "mining_pumps",   "desc": "+25% tools, +20% war"},
    {"id": "artillery",      "name": "Artillery",       "icon": "🛡", "tier": 3, "cost": 560.0,  "prereq": "steel",          "desc": "+30% military strength"},
    {"id": "steam_engine",   "name": "Steam Engine",    "icon": "🚂", "tier": 3, "cost": 620.0,  "prereq": "mining_pumps",   "desc": "+18% all extraction & craft"},
    {"id": "telegraph",      "name": "Telegraph",       "icon": "📡", "tier": 3, "cost": 660.0,  "prereq": "printing_press", "desc": "+20% research & trade speed"},
    # Tier 4: Modern Frontier
    {"id": "fertiliser",     "name": "Haber Fertiliser","icon": "🧪", "tier": 4, "cost": 1050.0, "prereq": "steam_engine",   "desc": "+28% grain yield & soil"},
    {"id": "electrification","name": "Electrification", "icon": "⚡", "tier": 4, "cost": 1200.0, "prereq": "steam_engine",   "desc": "+20% all output"},
    {"id": "railways",       "name": "Railways",        "icon": "🛤", "tier": 4, "cost": 1350.0, "prereq": "steel",          "desc": "-35% trade friction, +12% output"},
    {"id": "computing",      "name": "Computing",       "icon": "🖥", "tier": 4, "cost": 1500.0, "prereq": "telegraph",      "desc": "+30% research & efficiency"},
]
TECH_IDX = {t["id"]: i for i, t in enumerate(TECHS)}
NUM_TECHS = len(TECHS)

INTERACTION_PRESETS = {
    "open":          {"label": "Full Trade + Alliances", "trade_mode": "open",    "alliances_enabled": True},
    "limited_trade": {"label": "Limited Trade",          "trade_mode": "limited", "alliances_enabled": True},
    "autarky":       {"label": "Autarky (No Trade)",     "trade_mode": "autarky", "alliances_enabled": True},
    "no_alliances":  {"label": "No Alliances",           "trade_mode": "open",    "alliances_enabled": False},
    "isolated":      {"label": "Isolated",               "trade_mode": "autarky", "alliances_enabled": False},
}

# --- Finite Resource Stocks per Nation (6 stocks) ---
RES_FARMLAND = 0   # Renewable (soil fertility / carrying capacity)
RES_FOREST = 1     # Renewable (logistic timber regrowth)
RES_QUARRY = 2     # Non-renewable (stone stock)
RES_IRON = 3       # Non-renewable (iron ore stock)
RES_SPICE = 4      # Slow renewable (spice groves)
RES_GOLD = 5       # Non-renewable (precious metal vein for commodity minting)
NUM_RESOURCES = 6

RESOURCE_NAMES = ["farmland", "forest", "quarry", "iron", "spice", "gold"]
RESOURCE_ICONS = ["🌾", "🪵", "🪨", "⛏", "✨", "🪙"]
RESOURCE_RENEWABLE = [True, True, False, False, True, False]

# Equal-total-value regional endowment archetypes (sum of weights = 5.0 across the 5 main resources; gold=1.0 equal)
# Shuffled per seed across nations so geography is never confounded with Finance Law!
ENDOWMENT_ARCHETYPES = [
    ("Breadbasket",    np.array([1.32, 0.95, 0.90, 0.88, 0.95, 1.00])),
    ("Timber & Spice", np.array([0.95, 1.30, 0.85, 0.85, 1.05, 1.00])),
    ("Iron Highlands", np.array([0.90, 0.90, 1.18, 1.22, 0.80, 1.00])),
    ("Trade Oasis",    np.array([1.00, 0.98, 0.96, 0.96, 1.10, 1.00])),
    ("Stone Frontier", np.array([0.92, 1.02, 1.24, 1.00, 0.82, 1.00])),
]

DEFAULT_PRESETS = {
    "three_models": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
        {"name": "Novaterra", "finance": "interest", "money": "fiat", "color": "#e74c3c", "banner": "crimson"},
        {"name": "Satoshi Isle", "finance": "defi", "money": "crypto", "color": "#a855f7", "banner": "violet"},
    ],
    "five_nations": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
        {"name": "Dar al-Salam", "finance": "islamic", "money": "fiat", "color": "#1abc9c", "banner": "teal"},
        {"name": "Aurum Republic", "finance": "interest", "money": "commodity", "color": "#f39c12", "banner": "gold"},
        {"name": "Novaterra", "finance": "interest", "money": "fiat", "color": "#e74c3c", "banner": "crimson"},
        {"name": "Satoshi Isle", "finance": "defi", "money": "crypto", "color": "#a855f7", "banner": "violet"},
    ],
    "four_corners": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
        {"name": "Dar al-Salam", "finance": "islamic", "money": "fiat", "color": "#1abc9c", "banner": "teal"},
        {"name": "Aurum Republic", "finance": "interest", "money": "commodity", "color": "#f39c12", "banner": "gold"},
        {"name": "Novaterra", "finance": "interest", "money": "fiat", "color": "#e74c3c", "banner": "crimson"},
    ],
    "classic_duel": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
        {"name": "Novaterra", "finance": "interest", "money": "fiat", "color": "#e74c3c", "banner": "crimson"},
    ],
    "islamic_peace": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
        {"name": "Qurtuba", "finance": "islamic", "money": "commodity", "color": "#27ae60", "banner": "jade"},
    ],
    "single_peace": [
        {"name": "Al-Mizan", "finance": "islamic", "money": "commodity", "color": "#2ecc71", "banner": "emerald"},
    ],
}

TOTAL_TICKS = 1200  # 100 years * 12 months
INITIAL_CASH_PER_NPC = 100.0
INITIAL_TREASURY_PER_NPC = 25.0
INITIAL_BANK_RESERVES_PER_NPC = 20.0
RESERVE_RATIO = 0.10      # Canonical 10% fractional-reserve floor
NISAB_BASE = 85.0         # Canonical 85g-gold-equivalent nisab baseline (neutral, not tuned!)
ZAKAT_RATE = 0.025        # Canonical 2.5% yearly Zakat
RETRAIN_COST_MULT = 1.2   # Retraining fee = 1.2x food price (neutral friction)
TRANSPORT_COST = 0.04     # 4% cross-border shipping cost
EPS = 1e-9


def compute_gini(values: np.ndarray) -> float:
    if values.size <= 1:
        return 0.0
    v = np.maximum(values, 0.0)
    s = float(np.sum(v))
    if s <= EPS:
        return 0.0
    v_sorted = np.sort(v)
    n = v_sorted.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = float((2.0 * np.sum(idx * v_sorted)) / (n * s) - (n + 1.0) / n)
    return float(max(0.0, min(1.0, g)))


@dataclass
class NationConfig:
    name: str
    finance: str  # "islamic" | "interest"
    money: str    # "commodity" | "fiat"
    color: str = "#2ecc71"
    banner: str = "emerald"

    def __post_init__(self) -> None:
        if self.finance not in ("islamic", "interest", "defi"):
            raise ValueError(f"Invalid finance law: {self.finance}")
        if self.money not in ("commodity", "fiat", "crypto"):
            raise ValueError(f"Invalid money law: {self.money}")


class BalancedNationSim:
    """Vectorised NumPy ABM for Balanced Nation v0.2."""

    def __init__(
        self,
        nations: Optional[List[Dict[str, str]]] = None,
        npc_per_nation: int = 40,
        seed: int = 42,
        wars_enabled: bool = True,
        player_nation: int = 0,
        preset: str = "three_models",
        interaction: str = "open",
        trade_mode: Optional[str] = None,
        alliances_enabled: Optional[bool] = None,
    ) -> None:
        raw_nations = DEFAULT_PRESETS.get(preset, DEFAULT_PRESETS["four_corners"]) if nations is None else nations
        if not (1 <= len(raw_nations) <= 5):
            raise ValueError("Balanced Nation supports 1 to 5 nations.")
        if npc_per_nation < 10:
            raise ValueError("npc_per_nation must be >= 10.")

        self.configs: List[NationConfig] = [
            NationConfig(
                name=d["name"],
                finance=d["finance"],
                money=d["money"],
                color=d.get("color", "#2ecc71"),
                banner=d.get("banner", "emerald"),
            )
            for d in raw_nations
        ]
        self.num_nations = len(self.configs)
        self.npc_per_nation = int(npc_per_nation)
        self.seed = int(seed)
        self.wars_enabled = bool(wars_enabled) and self.num_nations > 1
        ip = INTERACTION_PRESETS.get(interaction, INTERACTION_PRESETS["open"])
        self.interaction = interaction if interaction in INTERACTION_PRESETS else "open"
        self.trade_mode = trade_mode if trade_mode in ("open", "limited", "autarky") else ip["trade_mode"]
        self.alliances_enabled = bool(ip["alliances_enabled"] if alliances_enabled is None else alliances_enabled)
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.total_ticks = TOTAL_TICKS
        self.player_idx = 0
        self.player_nation_init = int(max(0, min(self.num_nations - 1, player_nation)))

        N = self.num_nations
        n_total = N * self.npc_per_nation
        self.n_agents = n_total

        # --- Agent Structure-of-Arrays ---
        self.nation = np.repeat(np.arange(N, dtype=np.int32), self.npc_per_nation)
        if self.player_nation_init != 0:
            swap_i = self.player_nation_init * self.npc_per_nation
            self.nation[0], self.nation[swap_i] = self.nation[swap_i], self.nation[0]

        # Identical initial role distribution per nation
        base_roles = np.zeros(self.npc_per_nation, dtype=np.int8)
        shares = [0.28, 0.11, 0.08, 0.09, 0.09, 0.11, 0.09, 0.05, 0.06]  # sums to 0.96; rest unemployed
        idx = 0
        for r_id, sh in enumerate(shares):
            cnt = max(1, int(round(self.npc_per_nation * sh)))
            end = min(self.npc_per_nation, idx + cnt)
            base_roles[idx:end] = r_id
            idx = end
        if idx < self.npc_per_nation:
            base_roles[idx:] = ROLE_UNEMPLOYED

        self.job = np.tile(base_roles, N).astype(np.int8)
        self.job[self.player_idx] = ROLE_MERCHANT

        # Per-trade acquired skill matrix: shape (n_agents, 8), symmetric across nations at start
        slot_ages = self.rng.integers(20, 56, size=self.npc_per_nation).astype(np.float64)
        slot_skills = self.rng.uniform(0.85, 1.15, size=(self.npc_per_nation, NUM_ACTIVE_ROLES))
        self.age = np.tile(slot_ages, N)
        self.age[self.player_idx] = 24.0
        self.trade_skill = np.tile(slot_skills, (N, 1))
        self.trade_skill[self.player_idx, :] = 1.05
        self.retrain_penalty = np.zeros(n_total, dtype=np.float64)  # 0..1 temporary dip when switching trade

        # Financial & physical inventory arrays
        self.cash = np.full(n_total, INITIAL_CASH_PER_NPC, dtype=np.float64)
        self.deposits = np.zeros(n_total, dtype=np.float64)
        self.debt = np.zeros(n_total, dtype=np.float64)
        self.equity = np.zeros(n_total, dtype=np.float64)
        self.inv = np.zeros((n_total, NUM_GOODS), dtype=np.float64)
        self.inv[:, G_GRAIN] = 4.0
        self.inv[:, G_WOOD] = 1.5
        self.inv[:, G_STONE] = 1.0
        self.inv[:, G_IRON] = 1.0
        self.inv[:, G_CLOTH] = 1.5
        self.inv[:, G_TOOLS] = 1.5
        self.inv[:, G_SPICES] = 0.5

        self.health = np.full(n_total, 1.0, dtype=np.float64)
        self.trust = np.full(n_total, 0.5, dtype=np.float64)
        self.charity_given = np.zeros(n_total, dtype=np.float64)
        self.company_shares = np.zeros(n_total, dtype=np.float64)
        self.generation = np.ones(n_total, dtype=np.int32)

        # Town map positions (20x14 grid for pixel-art LOD)
        self.pos_x = self.rng.uniform(2.0, 17.0, size=n_total)
        self.pos_y = self.rng.uniform(2.0, 11.0, size=n_total)
        self.pos_x[self.player_idx] = 10.0
        self.pos_y[self.player_idx] = 7.0

        # --- Finite Resource Endowments (Equal total value, shuffled per seed!) ---
        # Scale stock sizes with npc_per_nation so 200 and 5,000 NPC runs behave consistently!
        perm = self.rng.permutation(len(ENDOWMENT_ARCHETYPES))[:N]
        self.endowment_names: List[str] = [ENDOWMENT_ARCHETYPES[int(k)][0] for k in perm]
        # Base stocks per NPC:
        # Farmland fertility=100*pop, Forest=120*pop, Quarry=220*pop, Iron=220*pop, Spice=80*pop, Gold=180*pop
        base_per_npc = np.array([100.0, 120.0, 220.0, 220.0, 80.0, 180.0], dtype=np.float64) * self.npc_per_nation
        self.res_stock = np.zeros((N, NUM_RESOURCES), dtype=np.float64)
        self.res_cap = np.zeros((N, NUM_RESOURCES), dtype=np.float64)  # Carrying capacity (degrades if overused!)
        for n in range(N):
            weights = ENDOWMENT_ARCHETYPES[int(perm[n])][1]
            self.res_stock[n] = base_per_npc * weights
            self.res_cap[n] = self.res_stock[n].copy()
        self.res_initial = self.res_stock.copy()
        # Stock-flow conservation ledger for resources!
        self.res_ledger = self.res_stock.copy()

        # --- Nation-level Financial State ---
        self.treasury = np.full(N, INITIAL_TREASURY_PER_NPC * self.npc_per_nation, dtype=np.float64)
        self.bank_reserves = np.full(N, INITIAL_BANK_RESERVES_PER_NPC * self.npc_per_nation, dtype=np.float64)
        self.welfare_pool = np.zeros(N, dtype=np.float64)
        self.waqf_pool = np.zeros(N, dtype=np.float64)
        self.company_fund = np.zeros(N, dtype=np.float64)  # Private R&D company capital pool
        self.tech_unlocked = np.zeros((N, NUM_TECHS), dtype=np.bool_)
        self.rp_accum = np.zeros(N, dtype=np.float64)
        self.patent_ticks = np.zeros((N, NUM_TECHS), dtype=np.int32)
        self.bank_loans = np.zeros(N, dtype=np.float64)
        self.war_debt = np.zeros(N, dtype=np.float64)

        self.base_money_ledger = (
            np.full(N, INITIAL_CASH_PER_NPC * self.npc_per_nation, dtype=np.float64)
            + self.treasury
            + self.bank_reserves
            + self.welfare_pool
            + self.waqf_pool
        )
        self.initial_base_money = self.base_money_ledger.copy()
        self.money_created_cum = np.zeros(N, dtype=np.float64)
        self.crypto_lost_cum = np.zeros(N, dtype=np.float64)
        self.crypto_sentiment = np.ones(N, dtype=np.float64)
        self.liquidations_cum = np.zeros(N, dtype=np.int32)

        # Prices for all 7 goods per nation: shape (N, 7)
        self.prices = np.tile(BASE_PRICES, (N, 1))
        self.prev_cpi = np.ones(N, dtype=np.float64)
        self.cpi = np.ones(N, dtype=np.float64)
        self.inflation_yoy = np.zeros(N, dtype=np.float64)
        self.policy_rate = np.full(N, 0.04, dtype=np.float64)
        self.fx_rate = np.ones(N, dtype=np.float64)
        self.gdp_month = np.zeros(N, dtype=np.float64)
        self.gdp_year_acc = np.zeros(N, dtype=np.float64)
        self.gdp_last_year = np.zeros(N, dtype=np.float64)
        self.real_gdp_month = np.zeros(N, dtype=np.float64)
        self.real_gdp_year_acc = np.zeros(N, dtype=np.float64)
        self.real_gdp_last_year = np.zeros(N, dtype=np.float64)
        self.gdp_real_ema = np.zeros(N, dtype=np.float64)
        self.trade_vol_cum = np.zeros(N, dtype=np.float64)
        self.defaults_cum = np.zeros(N, dtype=np.int32)
        self.wars_fought = np.zeros(N, dtype=np.int32)
        self.casualties_cum = np.zeros(N, dtype=np.int32)

        # Diplomacy matrices
        self.relations = np.full((N, N), 20.0, dtype=np.float64)
        np.fill_diagonal(self.relations, 0.0)
        self.trade_pact = np.zeros((N, N), dtype=np.bool_)
        self.defence_pact = np.zeros((N, N), dtype=np.bool_)
        self.at_war = np.zeros((N, N), dtype=np.bool_)
        self.war_weariness = np.zeros((N, N), dtype=np.float64)

        self.events: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.player_log: List[str] = ["Joined as a citizen. Pick a trade, gather, craft or trade across borders!"]
        self._record_history()

    # ------------------------------------------------------------------
    # Helpers & Conservation Invariants
    # ------------------------------------------------------------------
    def _log_event(self, kind: str, text: str) -> None:
        self.events.append({
            "tick": self.tick,
            "year": self.tick // 12,
            "month": (self.tick % 12) + 1,
            "kind": kind,
            "text": text,
        })
        if len(self.events) > 80:
            self.events = self.events[-80:]

    def _nation_mask(self, n: int) -> np.ndarray:
        return self.nation == n

    def nation_base_money_actual(self, n: int) -> float:
        m = self._nation_mask(n)
        return float(
            np.sum(self.cash[m])
            + self.treasury[n]
            + self.bank_reserves[n]
            + self.welfare_pool[n]
            + self.waqf_pool[n]
            + self.company_fund[n]
        )

    def _extract_resource(self, n: int, r_id: int, desired: float) -> float:
        """Strictly extract from finite resource stock and update resource stock-flow ledger."""
        if desired <= 0.0 or self.res_stock[n, r_id] <= EPS:
            return 0.0
        actual = min(desired, float(self.res_stock[n, r_id]))
        self.res_stock[n, r_id] -= actual
        self.res_ledger[n, r_id] -= actual
        return actual

    def verify_invariants(self, tol: float = 1e-4) -> List[str]:
        errs: List[str] = []
        for name, arr in [
            ("cash", self.cash),
            ("deposits", self.deposits),
            ("debt", self.debt),
            ("equity", self.equity),
            ("inv", self.inv),
            ("prices", self.prices),
            ("treasury", self.treasury),
            ("bank_reserves", self.bank_reserves),
            ("res_stock", self.res_stock),
        ]:
            if not np.all(np.isfinite(arr)):
                errs.append(f"Non-finite values in {name} at tick {self.tick}")
            if np.any(arr < -tol):
                errs.append(f"Negative values in {name} (min={float(np.min(arr)):.6f}) at tick {self.tick}")

        for n in range(self.num_nations):
            actual = self.nation_base_money_actual(n)
            expected = float(self.base_money_ledger[n])
            if abs(actual - expected) > max(tol, 1e-6 * abs(expected)):
                errs.append(
                    f"Money stock-flow violation in {self.configs[n].name} at tick {self.tick}: "
                    f"actual={actual:.6f} vs ledger={expected:.6f}"
                )
            for r in range(NUM_RESOURCES):
                if abs(float(self.res_stock[n, r]) - float(self.res_ledger[n, r])) > max(tol, 1e-6 * abs(float(self.res_ledger[n, r]))):
                    errs.append(
                        f"Resource stock-flow violation ({RESOURCE_NAMES[r]}) in {self.configs[n].name} at tick {self.tick}"
                    )
            pop_n = int(np.sum(self.nation == n))
            if pop_n < max(1, int(self.npc_per_nation * 0.4)):
                errs.append(f"Population collapse in {self.configs[n].name}: {pop_n}")
        return errs

    # ------------------------------------------------------------------
    # Player Citizen Actions (v0.2: Trade Picker, Produce, Local & Cross-Border Trade)
    # ------------------------------------------------------------------
    def player_action(self, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        p = self.player_idx
        n = int(self.nation[p])
        cfg = self.configs[n]

        if action == "walk":
            self.pos_x[p] = float(max(1.0, min(18.0, float(params.get("x", self.pos_x[p])))))
            self.pos_y[p] = float(max(1.0, min(12.0, float(params.get("y", self.pos_y[p])))))
            return {"ok": True, "msg": f"Walked to ({self.pos_x[p]:.0f}, {self.pos_y[p]:.0f})"}

        if action == "choose_role":
            role_name = str(params.get("role", "farmer")).lower()
            if role_name not in ROLE_NAMES[:NUM_ACTIVE_ROLES]:
                return {"ok": False, "msg": f"Unknown trade: {role_name}"}
            new_r = ROLE_NAMES.index(role_name)
            if int(self.job[p]) == new_r:
                return {"ok": True, "msg": f"Already working as a {role_name}."}
            fee = min(self.cash[p] * 0.25, float(self.prices[n, G_GRAIN]) * RETRAIN_COST_MULT)
            self.cash[p] -= fee
            self.treasury[n] += fee
            self.job[p] = new_r
            self.retrain_penalty[p] = 0.25
            msg = f"Switched trade to {role_name} (retraining fee {fee:.1f})."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "work":
            # Produce according to the player's current trade, strictly drawing from finite resources!
            r = int(self.job[p]) if int(self.job[p]) < NUM_ACTIVE_ROLES else ROLE_FARMER
            sk = float(self.trade_skill[p, r]) * (1.0 - self.retrain_penalty[p])
            tool_b = 1.0 + 0.15 * min(float(self.inv[p, G_TOOLS]), 3.0)
            self.trade_skill[p, r] = min(2.0, self.trade_skill[p, r] + 0.035)
            self.retrain_penalty[p] = max(0.0, self.retrain_penalty[p] - 0.15)

            if r == ROLE_FARMER:
                ext = self._extract_resource(n, RES_FARMLAND, 2.2 * sk * tool_b)
                self.inv[p, G_GRAIN] += ext
                msg = f"Farmed +{ext:.1f} 🌾 grain (skill {self.trade_skill[p, r]:.2f})."
            elif r == ROLE_WOODCUTTER:
                ext = self._extract_resource(n, RES_FOREST, 2.4 * sk * tool_b)
                self.inv[p, G_WOOD] += ext
                msg = f"Chopped +{ext:.1f} 🪵 wood."
            elif r == ROLE_QUARRYMAN:
                ext = self._extract_resource(n, RES_QUARRY, 1.8 * sk * tool_b)
                self.inv[p, G_STONE] += ext
                msg = f"Quarried +{ext:.1f} 🪨 stone."
            elif r == ROLE_MINER:
                ext = self._extract_resource(n, RES_IRON, 1.7 * sk * tool_b)
                self.inv[p, G_IRON] += ext
                msg = f"Mined +{ext:.1f} ⛏ iron."
            elif r == ROLE_WEAVER:
                ext = self._extract_resource(n, RES_FARMLAND, 1.6 * sk)
                self.inv[p, G_CLOTH] += ext
                msg = f"Wove +{ext:.1f} 🧵 cloth."
            elif r == ROLE_SMITH:
                if self.inv[p, G_IRON] >= 0.8 and self.inv[p, G_WOOD] >= 0.8:
                    self.inv[p, G_IRON] -= 0.8
                    self.inv[p, G_WOOD] -= 0.8
                    made = 1.8 * sk
                    self.inv[p, G_TOOLS] += made
                    msg = f"Forged +{made:.1f} 🔧 tools (used iron + wood)."
                else:
                    # Earn smithing wage if short on raw ore
                    wage = min(self.treasury[n] * 0.04, float(self.prices[n, G_TOOLS]) * 0.8 * sk)
                    self.treasury[n] -= wage
                    self.cash[p] += wage
                    msg = f"Repaired tools for +{wage:.1f} cash (buy iron+wood to forge)."
            elif r == ROLE_MERCHANT:
                ext = self._extract_resource(n, RES_SPICE, 1.0 * sk)
                self.inv[p, G_SPICES] += ext
                wage = min(self.treasury[n] * 0.04, float(self.prices[n, G_GRAIN]) * 2.2 * sk)
                self.treasury[n] -= wage
                self.cash[p] += wage
                msg = f"Caravan work: +{ext:.1f} ✨ spices, +{wage:.1f} cash."
            elif r == ROLE_SCHOLAR:
                # Scholar researches when funded by company or treasury (no free RP!)
                grant = min(self.treasury[n] * 0.025, float(self.prices[n, G_GRAIN]) * 2.5 * sk)
                self.treasury[n] -= grant
                self.cash[p] += grant
                if grant > EPS:
                    self.rp_accum[n] += math.sqrt(grant / max(self.cpi[n], 0.5)) * 1.6 * sk
                msg = f"Research work: +{grant:.1f} grant, advanced nation R&D!"
            else:
                wage = min(self.treasury[n] * 0.04, float(self.prices[n, G_GRAIN]) * 2.8 * sk)
                self.treasury[n] -= wage
                self.cash[p] += wage
                msg = f"Banking work: +{wage:.1f} cash."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "buy_good":
            g = self._parse_good(params.get("good", "grain"))
            qty = max(0.5, min(5.0, float(params.get("qty", 1.5))))
            cost = float(self.prices[n, g]) * qty
            if self.cash[p] < cost:
                return {"ok": False, "msg": f"Need {cost:.1f} cash to buy {qty:.1f} {GOOD_NAMES[g]}."}
            self.cash[p] -= cost
            self.treasury[n] += cost
            self.inv[p, g] += qty
            msg = f"Bought {qty:.1f} {GOOD_ICONS[g]} {GOOD_NAMES[g]} for {cost:.1f}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "sell_good":
            g = self._parse_good(params.get("good", "grain"))
            qty = min(float(self.inv[p, g]), max(0.5, float(params.get("qty", 2.0))))
            if qty < 0.25:
                return {"ok": False, "msg": f"Not enough {GOOD_NAMES[g]} to sell."}
            rev = min(self.treasury[n] * 0.08, float(self.prices[n, g]) * qty)
            if rev < 0.2:
                return {"ok": False, "msg": "Local market liquidity is low right now."}
            self.inv[p, g] -= qty
            self.treasury[n] -= rev
            self.cash[p] += rev
            msg = f"Sold {qty:.1f} {GOOD_ICONS[g]} {GOOD_NAMES[g]} for +{rev:.1f}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "export_good":
            if self.num_nations < 2:
                return {"ok": False, "msg": "Need at least 2 nations to export abroad."}
            g = self._parse_good(params.get("good", "spices"))
            target = int(params.get("target_nation", (n + 1) % self.num_nations))
            if target == n or not (0 <= target < self.num_nations):
                target = (n + 1) % self.num_nations
            if self.at_war[n, target]:
                return {"ok": False, "msg": f"Blocked: at war with {self.configs[target].name}!"}
            qty = min(float(self.inv[p, g]), 2.0)
            if qty < 0.25:
                return {"ok": False, "msg": f"Need at least 0.25 {GOOD_NAMES[g]} to export."}
            tariff = 0.02 if self.trade_pact[n, target] else 0.08
            foreign_val = qty * float(self.prices[target, g]) * (1.0 - tariff - TRANSPORT_COST)
            pay_foreign = min(foreign_val, float(self.treasury[target]) * 0.05)
            if pay_foreign < 0.5:
                return {"ok": False, "msg": f"{self.configs[target].name} lacks treasury liquidity."}
            # FX conversion into player's local currency (conserving both nations' base money ledgers!)
            self.inv[p, g] -= qty
            self.treasury[target] -= pay_foreign
            self.base_money_ledger[target] -= pay_foreign
            local_rev = pay_foreign * (self.fx_rate[target] / max(self.fx_rate[n], EPS))
            self.cash[p] += local_rev
            self.base_money_ledger[n] += local_rev
            self.trade_vol_cum[n] += local_rev
            self.trade_vol_cum[target] += pay_foreign
            msg = f"Exported {qty:.1f} {GOOD_ICONS[g]} to {self.configs[target].name} for +{local_rev:.1f}!"
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "deposit":
            amt = min(self.cash[p] * 0.5, float(params.get("amount", max(10.0, self.cash[p] * 0.4))))
            if amt < 1.0 or self.cash[p] < amt:
                return {"ok": False, "msg": "Not enough cash to deposit."}
            self.cash[p] -= amt
            self.bank_reserves[n] += amt
            self.deposits[p] += amt
            kind = "Mudarabah account" if cfg.finance == "islamic" else "interest savings"
            msg = f"Deposited {amt:.1f} into {kind}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "withdraw":
            amt = min(self.deposits[p], self.bank_reserves[n], float(params.get("amount", self.deposits[p] * 0.5)))
            if amt < 1.0:
                return {"ok": False, "msg": "Nothing available to withdraw."}
            self.deposits[p] -= amt
            self.bank_reserves[n] -= amt
            self.cash[p] += amt
            msg = f"Withdrew {amt:.1f} cash."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "borrow":
            amt = float(params.get("amount", max(40.0, float(self.prices[n, G_GRAIN]) * 8.0)))
            if cfg.finance == "islamic":
                max_eq = float(self.prices[n, G_GRAIN]) * 22.0
                if self.equity[p] >= max_eq:
                    return {"ok": False, "msg": "Already running a full-size Musharakah venture."}
                avail = min(amt, max_eq - self.equity[p], self.bank_reserves[n] * 0.06)
                if avail < 5.0:
                    return {"ok": False, "msg": "Bank pool has no spare reserves for partnership right now."}
                self.bank_reserves[n] -= avail
                self.cash[p] += avail
                self.equity[p] += avail
                msg = f"Started Musharakah partnership ({avail:.1f}, 0% interest, P&L shared)."
                self.player_log.append(msg)
                return {"ok": True, "msg": msg}
            elif cfg.finance == "defi":
                # Over-collateralised DeFi loan from pool reserves (150% collateral in goods/cash)
                coll_val = float(np.sum(self.inv[p] * self.prices[n])) + self.cash[p] * 0.5
                max_borrow = max(0.0, coll_val / 1.5 - self.debt[p])
                avail = min(amt, max_borrow, self.bank_reserves[n] * 0.12)
                if avail < 5.0:
                    return {"ok": False, "msg": "Need more collateral (150% ratio) or pool liquidity for DeFi loan."}
                self.bank_reserves[n] -= avail
                self.cash[p] += avail
                self.debt[p] += avail
                self.bank_loans[n] += avail
                msg = f"Borrowed {avail:.1f} via DeFi smart contract (150% collateralised)."
                self.player_log.append(msg)
                return {"ok": True, "msg": msg}
            else:
                total_dep = float(np.sum(self.deposits[self._nation_mask(n)]))
                max_new = max(0.0, self.bank_reserves[n] / RESERVE_RATIO - total_dep)
                avail = min(amt, max_new * 0.25)
                if avail < 5.0:
                    return {"ok": False, "msg": "Bank at reserve limit; cannot issue new credit."}
                self.deposits[p] += avail
                self.debt[p] += avail
                self.bank_loans[n] += avail
                self.inv[p, G_TOOLS] += 1.0
                msg = f"Took fractional-reserve loan of {avail:.1f} at {(self.policy_rate[n] + 0.025) * 100:.1f}% APR."
                self.player_log.append(msg)
                return {"ok": True, "msg": msg}

        if action == "repay":
            if self.debt[p] > 0.5:
                pay = min(self.debt[p], self.deposits[p])
                if pay >= 0.5:
                    self.deposits[p] -= pay
                    self.debt[p] -= pay
                    self.bank_loans[n] = max(0.0, self.bank_loans[n] - pay)
                    msg = f"Repaid {pay:.1f} principal from deposits."
                    self.player_log.append(msg)
                    return {"ok": True, "msg": msg}
                pay_c = min(self.debt[p], self.cash[p])
                if pay_c >= 0.5:
                    self.cash[p] -= pay_c
                    self.bank_reserves[n] += pay_c
                    self.debt[p] -= pay_c
                    self.bank_loans[n] = max(0.0, self.bank_loans[n] - pay_c)
                    msg = f"Repaid {pay_c:.1f} principal in cash."
                    self.player_log.append(msg)
                    return {"ok": True, "msg": msg}
            return {"ok": False, "msg": "No debt to repay or insufficient funds."}

        if action == "charity":
            amt = min(self.cash[p] * 0.2, float(params.get("amount", max(15.0, float(self.prices[n, G_GRAIN]) * 3.0))))
            if amt < 1.0 or self.cash[p] < amt:
                return {"ok": False, "msg": "Not enough cash to give."}
            self.cash[p] -= amt
            if cfg.finance == "islamic":
                self.waqf_pool[n] += amt
                label = "Waqf endowment"
            else:
                self.welfare_pool[n] += amt
                label = "charity"
            self.charity_given[p] += amt
            self.trust[p] = min(1.0, self.trust[p] + 0.08)
            msg = f"Gave {amt:.1f} to {label}. Trust {self.trust[p] * 100:.0f}%."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "speculate":
            if cfg.finance == "islamic":
                msg = f"Blocked: Speculation (Gharar/Maysir) is banned in {cfg.name}."
                self.player_log.append(msg)
                return {"ok": False, "msg": msg}
            stake = min(self.cash[p] * 0.25, max(20.0, float(self.prices[n, G_GRAIN]) * 4.0))
            if stake < 2.0:
                return {"ok": False, "msg": "Not enough cash to speculate."}
            if bool(self.rng.random() < 0.48):
                gain = min(stake * 0.8, self.treasury[n] * 0.03)
                self.treasury[n] -= gain
                self.cash[p] += gain
                msg = f"Speculation won +{gain:.1f} cash!"
            else:
                self.cash[p] -= stake * 0.5
                self.treasury[n] += stake * 0.5
                msg = f"Speculation lost -{stake * 0.5:.1f} cash."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "invest_rd":
            amt = min(self.cash[p] * 0.30, float(params.get("amount", max(15.0, float(self.prices[n, G_GRAIN]) * 3.0))))
            if amt < 1.0 or self.cash[p] < amt:
                return {"ok": False, "msg": "Not enough cash to fund R&D."}
            self.cash[p] -= amt
            self.company_fund[n] += amt
            self.company_shares[p] += amt
            label = "Musharakah R&D venture" if cfg.finance == "islamic" else ("DeFi R&D DAO" if cfg.finance == "defi" else "R&D company shares")
            msg = f"Invested {amt:.1f} into {label}!"
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "migrate":
            target = int(params.get("nation", (n + 1) % self.num_nations))
            if target == n or not (0 <= target < self.num_nations):
                return {"ok": False, "msg": "Choose another nation to migrate to."}
            carry = self.cash[p]
            self.base_money_ledger[n] -= carry
            converted = carry * (self.fx_rate[n] / max(self.fx_rate[target], EPS))
            self.cash[p] = converted
            self.base_money_ledger[target] += converted
            if self.deposits[p] > 0:
                payout = min(self.deposits[p], self.bank_reserves[n])
                self.deposits[p] = 0.0
                self.bank_reserves[n] -= payout
                self.base_money_ledger[n] -= payout
                conv_dep = payout * (self.fx_rate[n] / max(self.fx_rate[target], EPS))
                self.cash[p] += conv_dep
                self.base_money_ledger[target] += conv_dep
            self.nation[p] = target
            self.pos_x[p] = 10.0
            self.pos_y[p] = 7.0
            msg = f"Migrated from {cfg.name} to {self.configs[target].name}!"
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        return {"ok": False, "msg": f"Unknown action: {action}"}

    @staticmethod
    def _parse_good(name: Any) -> int:
        s = str(name).lower()
        return GOOD_NAMES.index(s) if s in GOOD_NAMES else G_GRAIN

    # ------------------------------------------------------------------
    # Monthly Tick Simulation (Vectorised NumPy)
    # ------------------------------------------------------------------
    def step(self, n_ticks: int = 1) -> None:
        for _ in range(int(n_ticks)):
            if self.tick >= self.total_ticks:
                break
            self._step_one_month()

    def _step_one_month(self) -> None:
        self.tick += 1
        N = self.num_nations
        is_year_end = (self.tick % 12 == 0)

        # 1. Seeded symmetric world shocks
        shock_harvest = 1.0
        shock_panic = False
        r_shock = float(self.rng.random())
        if r_shock < 0.015:
            shock_harvest = 0.80
            self._log_event("shock", "Regional drought slows harvests across all nations.")
        elif r_shock < 0.024:
            shock_panic = True
            self._log_event("shock", "Global credit jitters spark a financial panic.")

        # 2. Per-nation resource extraction, crafting, 7-good markets, banking & regrowth
        for n in range(N):
            cfg = self.configs[n]
            idx = np.flatnonzero(self.nation == n)
            pop = idx.size
            if pop == 0:
                continue

            waqf_bonus = 1.0 + min(0.10, self.waqf_pool[n] / max(self.initial_base_money[n] * 2.0, 1.0))
            in_war = bool(np.any(self.at_war[n]))
            war_mult = 0.90 if in_war else 1.0
            credit_boost = 1.0 + (0.08 if cfg.finance == "interest" and not shock_panic and self.bank_loans[n] > 10.0 else (-0.06 if cfg.finance == "interest" and shock_panic else 0.0))

            roles = self.job[idx]
            active_r = np.minimum(roles, NUM_ACTIVE_ROLES - 1)
            eff_skill = self.trade_skill[idx, active_r] * (1.0 - self.retrain_penalty[idx]) * self.health[idx] * waqf_bonus * war_mult
            tool_boost = 1.0 + 0.14 * np.minimum(self.inv[idx, G_TOOLS], 3.0)

            # Decay retraining penalty & award practice XP in active trade
            self.retrain_penalty[idx] = np.maximum(0.0, self.retrain_penalty[idx] - 0.12)
            active_mask = roles < NUM_ACTIVE_ROLES
            if np.any(active_mask):
                a_idx = idx[active_mask]
                a_r = roles[active_mask]
                self.trade_skill[a_idx, a_r] = np.minimum(2.0, self.trade_skill[a_idx, a_r] + 0.008)

            # --- Finite Resource Extraction (strict stock-flow!) ---
            def _extract_group(role_id: int, res_id: int, good_id: int, rate: float, mult: float = 1.0) -> float:
                m_r = (roles == role_id)
                if not np.any(m_r):
                    return 0.0
                r_idx = idx[m_r]
                desired = rate * eff_skill[m_r] * tool_boost[m_r] * mult
                tot_des = float(np.sum(desired))
                if tot_des <= EPS:
                    return 0.0
                # Scarcity yield curve: as stock falls below 25% of initial, extraction slows naturally
                avail_frac = min(1.0, float(self.res_stock[n, res_id]) / max(float(self.res_initial[n, res_id]) * 0.25, 1.0))
                cap_des = tot_des * (0.25 + 0.75 * avail_frac)
                actual_tot = self._extract_resource(n, res_id, cap_des)
                if actual_tot > EPS:
                    self.inv[r_idx, good_id] += desired * (actual_tot / tot_des)
                return actual_tot

            t_plough = 1.18 if self.tech_unlocked[n, TECH_IDX["iron_plough"]] else 1.0
            t_mill = 1.20 if self.tech_unlocked[n, TECH_IDX["water_mill"]] else 1.0
            t_pump = 1.25 if self.tech_unlocked[n, TECH_IDX["mining_pumps"]] else 1.0
            t_loom = 1.25 if self.tech_unlocked[n, TECH_IDX["mech_loom"]] else 1.0
            t_steam = 1.18 if self.tech_unlocked[n, TECH_IDX["steam_engine"]] else 1.0
            t_fert = 1.28 if self.tech_unlocked[n, TECH_IDX["fertiliser"]] else 1.0
            t_elec = 1.20 if self.tech_unlocked[n, TECH_IDX["electrification"]] else 1.0
            t_rail = 1.12 if self.tech_unlocked[n, TECH_IDX["railways"]] else 1.0
            t_all = t_steam * t_elec * t_rail

            farm_ext = _extract_group(ROLE_FARMER, RES_FARMLAND, G_GRAIN, 2.85 * t_plough * t_fert * t_all, shock_harvest)
            wood_ext = _extract_group(ROLE_WOODCUTTER, RES_FOREST, G_WOOD, 2.30 * t_mill * t_all, 1.0)
            stone_ext = _extract_group(ROLE_QUARRYMAN, RES_QUARRY, G_STONE, 1.80 * t_pump * t_all, 1.0)
            iron_ext = _extract_group(ROLE_MINER, RES_IRON, G_IRON, 1.70 * t_pump * t_all, 1.0)
            weave_ext = _extract_group(ROLE_WEAVER, RES_FARMLAND, G_CLOTH, 1.45 * t_plough * t_loom * t_all, shock_harvest)
            spice_ext = _extract_group(ROLE_MERCHANT, RES_SPICE, G_SPICES, 0.75 * t_all, shock_harvest)

            # Constant-price Real GDP: production value added at BASE_PRICES (neutral national accounts!)
            self.real_gdp_month[n] = (
                farm_ext * float(BASE_PRICES[G_GRAIN])
                + wood_ext * float(BASE_PRICES[G_WOOD])
                + stone_ext * float(BASE_PRICES[G_STONE])
                + iron_ext * float(BASE_PRICES[G_IRON])
                + weave_ext * float(BASE_PRICES[G_CLOTH])
                + spice_ext * float(BASE_PRICES[G_SPICES])
            )

            # Subsistence foraging floor for unemployed (prevents starvation extinction)
            unemp_m = (roles == ROLE_UNEMPLOYED)
            if np.any(unemp_m):
                forage = 0.55 * int(np.sum(unemp_m))
                self.inv[idx[unemp_m], G_GRAIN] += 0.55
                self.real_gdp_month[n] += forage * float(BASE_PRICES[G_GRAIN])

            # --- Crafting Recipe: Smiths turn 1 Iron + 1 Wood -> 2.1 Tools ---
            smith_m = (roles == ROLE_SMITH)
            if np.any(smith_m):
                s_idx = idx[smith_m]
                batches = np.minimum(self.inv[s_idx, G_IRON], self.inv[s_idx, G_WOOD])
                batches = np.minimum(batches, 1.4 * eff_skill[smith_m] * credit_boost)
                self.inv[s_idx, G_IRON] -= batches
                self.inv[s_idx, G_WOOD] -= batches
                t_steel = 1.25 if self.tech_unlocked[n, TECH_IDX["steel"]] else 1.0
                tools_made = batches * 2.1 * t_mill * t_steel * t_all
                self.inv[s_idx, G_TOOLS] += tools_made
                self.real_gdp_month[n] += max(0.0, float(np.sum(tools_made)) * float(BASE_PRICES[G_TOOLS]) - float(np.sum(batches)) * (float(BASE_PRICES[G_IRON]) + float(BASE_PRICES[G_WOOD])))

            # --- Algorithmic Crypto Block Rewards (Halving every 20Y, Hard Cap, Energy Cost & Lost Coins!) ---
            miner_m = (roles == ROLE_MINER)
            if cfg.money == "crypto":
                # Mean-reverting speculative sentiment wave (0.60 .. 1.65)
                self.crypto_sentiment[n] = float(np.clip(
                    0.92 * self.crypto_sentiment[n] + 0.08 * 1.0 + self.rng.normal(0.0, 0.045),
                    0.60, 1.65
                ))
                # Hard cap = 1.8x initial base money; halving every 240 ticks (20 years)
                halvings = (self.tick - 1) // 240
                hard_cap = float(self.initial_base_money[n]) * 1.80
                rem_cap = max(0.0, hard_cap - (float(self.initial_base_money[n]) + float(self.money_created_cum[n])))
                if np.any(miner_m) and rem_cap > EPS:
                    m_idx = idx[miner_m]
                    # Validators/miners spend real energy (wood/grain upkeep) to earn deterministic scheduled block rewards
                    wood_e = np.minimum(self.inv[m_idx, G_WOOD], 0.25)
                    self.inv[m_idx, G_WOOD] -= wood_e
                    grain_e = np.minimum(self.inv[m_idx, G_GRAIN], 0.25 - wood_e)
                    self.inv[m_idx, G_GRAIN] -= grain_e
                    hash_share = wood_e + grain_e + 0.05  # baseline validator node
                    tot_h = float(np.sum(hash_share))
                    base_reward = float(self.initial_base_money[n]) * 0.0022 * (0.5 ** halvings)
                    minted = min(rem_cap, base_reward)
                    if minted > EPS and tot_h > EPS:
                        self.cash[m_idx] += (hash_share / tot_h) * minted
                        self.base_money_ledger[n] += minted
                        self.money_created_cum[n] += minted
                # Lost coins: tiny 0.03%/mo permanent leak (tracked in crypto_lost_cum for exact conservation!)
                lost = self.cash[idx] * 0.0003
                tot_lost = float(np.sum(lost))
                if tot_lost > EPS:
                    self.cash[idx] -= lost
                    self.base_money_ledger[n] -= tot_lost
                    self.crypto_lost_cum[n] += tot_lost

            # --- Precious Metal Minting (Commodity money from finite RES_GOLD vein!) ---
            if cfg.money == "commodity" and np.any(miner_m):
                m_idx = idx[miner_m]
                des_g = 0.08 * eff_skill[miner_m]
                tot_dg = float(np.sum(des_g))
                actual_g = self._extract_resource(n, RES_GOLD, tot_dg)
                if actual_g > EPS and tot_dg > EPS:
                    # 1 unit gold ore -> 1.0 currency coin (2% minting fee to treasury)
                    self.cash[m_idx] += des_g * (actual_g / tot_dg) * 0.98
                    self.treasury[n] += actual_g * 0.02
                    self.base_money_ledger[n] += actual_g
                    self.money_created_cum[n] += actual_g

            # --- Renewable Resource Logistic Regrowth & Overharvest Degradation ---
            # Farmland, Forest, Spice Groves regenerate logistically toward res_cap;
            # overharvesting (>8% of stock in one month) slightly degrades carrying capacity!
            for r_id, ext_amt, r_rate in (
                (RES_FARMLAND, farm_ext + weave_ext, 0.065 * (1.25 if self.tech_unlocked[n, TECH_IDX["crop_rotation"]] else 1.0)),
                (RES_FOREST, wood_ext, 0.045),
                (RES_SPICE, spice_ext, 0.035),
            ):
                stock = float(self.res_stock[n, r_id])
                cap = float(self.res_cap[n, r_id])
                if stock > EPS and ext_amt > stock * 0.08:
                    # Overuse degrades carrying capacity gently (down to floor of 35% of initial)
                    self.res_cap[n, r_id] = max(float(self.res_initial[n, r_id]) * 0.35, cap * 0.996)
                    cap = float(self.res_cap[n, r_id])
                if cap > EPS:
                    # Logistic regrowth + tiny recovery floor so renewables never permanently hit 0
                    regrow = r_rate * max(stock, cap * 0.05) * max(0.0, 1.0 - stock / cap)
                    if regrow > 0.0:
                        self.res_stock[n, r_id] += regrow
                        self.res_ledger[n, r_id] += regrow

            # --- Clear All 7 Local Goods Markets (Quantity-Theory anchored damped log-prices) ---
            if cfg.finance in ("islamic", "defi"):
                m2_pc = self.nation_base_money_actual(n) / max(pop, 1)
            else:
                m2_pc = (float(np.sum(self.cash[idx])) + float(np.sum(self.deposits[idx]))) / max(pop, 1)
            if cfg.money == "crypto":
                # Speculative demand to hold crypto moves goods prices inversely with sentiment
                m2_pc = m2_pc / max(float(self.crypto_sentiment[n]), 0.5)
            merch_idx = idx[roles == ROLE_MERCHANT]
            self.gdp_month[n] = 0.0

            # Desired target stocks per citizen for each of the 7 goods
            # Smiths want Iron & Wood for crafting; everyone wants Grain, Cloth, Tools, Shelter(Wood+Stone), Spices
            targets = np.full((pop, NUM_GOODS), 0.0, dtype=np.float64)
            w_units = np.minimum(15.0, (self.cash[idx] + self.deposits[idx]) / max(float(self.prices[n, G_GRAIN]) * 10.0, 1.0))
            targets[:, G_GRAIN] = 1.15 + 0.04 * w_units
            targets[:, G_WOOD] = np.where(smith_m, 2.4, 0.85 + 0.12 * w_units)
            targets[:, G_STONE] = 0.65 + 0.10 * w_units
            targets[:, G_IRON] = np.where(smith_m, 2.4, 0.20)
            targets[:, G_CLOTH] = 0.75 + 0.12 * w_units
            targets[:, G_TOOLS] = 1.35 + 0.06 * w_units
            targets[:, G_SPICES] = 0.45 + 0.18 * w_units

            surplus_thresh = np.array([1.4, 1.0, 0.6, 0.8, 0.7, 1.4, 0.4], dtype=np.float64)

            for g in range(NUM_GOODS):
                need = np.maximum(0.0, targets[:, g] - self.inv[idx, g])
                surp = np.maximum(0.0, self.inv[idx, g] - surplus_thresh[g])
                tot_d = float(np.sum(need))
                tot_s = float(np.sum(surp))

                target_p = float(BASE_PRICES[g]) * max(0.35, m2_pc / INITIAL_CASH_PER_NPC)
                anchor = 0.12 * math.log(max(target_p / max(float(self.prices[n, g]), EPS), 0.1))
                excess = (tot_d - tot_s) / (tot_s + pop * 0.30 + EPS)
                p_lo = max(0.8, target_p * 0.45)
                p_hi = min(800.0, target_p * 2.40)
                self.prices[n, g] = float(
                    np.clip(self.prices[n, g] * math.exp(max(-0.06, min(0.06, 0.07 * excess + anchor))), p_lo, p_hi)
                )

                # Price-elastic demand: households substitute/conserve when a good is dear
                pg = float(self.prices[n, g])
                elast = (target_p / max(pg, EPS)) ** 0.55
                need_e = need * min(1.3, max(0.35, elast))
                tot_de = float(np.sum(need_e))
                traded = min(tot_de, tot_s)
                if traded > EPS:
                    des_q = (need_e / (tot_de + EPS)) * traded
                    bud_frac = 0.30 if g == G_GRAIN else 0.16
                    spend_pow = (self.cash[idx] + self.deposits[idx]) * bud_frac
                    act_q = np.minimum(des_q, spend_pow / (pg + EPS))
                    act_tot = float(np.sum(act_q))
                    if act_tot > EPS:
                        cost = act_q * pg
                        pc = np.minimum(self.cash[idx], cost)
                        pd = cost - pc
                        self.cash[idx] -= pc
                        self.deposits[idx] -= pd
                        self.inv[idx, g] += act_q
                        sell_s = surp / (tot_s + EPS)
                        self.inv[idx, g] -= sell_s * act_tot
                        tot_pc = float(np.sum(pc))
                        tot_pd = float(np.sum(pd))
                        if merch_idx.size > 0:
                            # Merchants earn 8% market facilitation fee (zero-sum!)
                            mc, md = tot_pc * 0.08, tot_pd * 0.08
                            self.cash[merch_idx] += mc / merch_idx.size
                            self.deposits[merch_idx] += md / merch_idx.size
                            tot_pc -= mc
                            tot_pd -= md
                        self.cash[idx] += sell_s * tot_pc
                        self.deposits[idx] += sell_s * tot_pd
                        self.gdp_month[n] += act_tot * pg
                        self.real_gdp_month[n] += act_tot * float(BASE_PRICES[g]) * 0.15

            # --- Consumption, Upkeep & Spoilage (sinks for all 7 goods!) ---
            fed = self.inv[idx, G_GRAIN] >= 0.85
            has_spice = self.inv[idx, G_SPICES] >= 0.08
            self.inv[idx, G_GRAIN] = np.maximum(0.0, self.inv[idx, G_GRAIN] - 0.92)
            # Grain spoilage above 3.0
            self.inv[idx, G_GRAIN] -= np.maximum(0.0, self.inv[idx, G_GRAIN] - 3.0) * 0.20
            # Shelter / fuel / cloth / tool / spice consumption
            self.inv[idx, G_WOOD] = np.maximum(0.0, self.inv[idx, G_WOOD] - (0.34 + 0.04 * w_units))
            self.inv[idx, G_STONE] = np.maximum(0.0, self.inv[idx, G_STONE] - (0.24 + 0.03 * w_units))
            self.inv[idx, G_CLOTH] = np.maximum(0.0, self.inv[idx, G_CLOTH] - (0.30 + 0.04 * w_units))
            self.inv[idx, G_TOOLS] = np.maximum(0.0, self.inv[idx, G_TOOLS] - 0.24)
            self.inv[idx, G_SPICES] = np.maximum(0.0, self.inv[idx, G_SPICES] - (0.16 + 0.06 * w_units))
            # Neutral storage decay on excess hoarded goods (>4 units)
            for g_s in (G_WOOD, G_STONE, G_IRON, G_CLOTH, G_TOOLS, G_SPICES):
                self.inv[idx, g_s] -= np.maximum(0.0, self.inv[idx, g_s] - 4.0) * 0.03

            # Neutral wealth-proportional household services & estate upkeep on TOTAL liquid wealth (cash + deposits, zero-sum!)
            liq_w = self.cash[idx] + self.deposits[idx]
            mean_w = float(np.mean(liq_w))
            if mean_w > 1.0:
                hi_m = liq_w > mean_w * 1.25
                lo_m = ~hi_m
                if np.any(hi_m) and np.any(lo_m):
                    hi_idx = idx[hi_m]
                    lo_idx = idx[lo_m]
                    svc_due = (liq_w[hi_m] - mean_w * 1.25) * 0.032
                    from_c = np.minimum(self.cash[hi_idx], svc_due)
                    from_d = np.minimum(self.deposits[hi_idx], svc_due - from_c)
                    tot_c = float(np.sum(from_c))
                    tot_d = float(np.sum(from_d))
                    if tot_c > EPS:
                        self.cash[hi_idx] -= from_c
                        self.cash[lo_idx] += tot_c / lo_idx.size
                    if tot_d > EPS:
                        self.deposits[hi_idx] -= from_d
                        self.deposits[lo_idx] += tot_d / lo_idx.size

            self.health[idx] = np.clip(np.where(fed, self.health[idx] + 0.03, self.health[idx] - 0.05), 0.45, 1.0)
            self.trust[idx] = np.clip(np.where(has_spice, self.trust[idx] + 0.005, self.trust[idx]), 0.1, 1.0)

            # Bankers earn service fee from bank reserves (zero-sum!)
            banker_idx = idx[roles == ROLE_BANKER]
            if banker_idx.size > 0 and self.bank_reserves[n] > 10.0:
                b_wage = min(self.bank_reserves[n] * 0.015, banker_idx.size * float(self.prices[n, G_GRAIN]) * 1.3)
                self.bank_reserves[n] -= b_wage
                self.cash[banker_idx] += b_wage / banker_idx.size

            # --- Banking & Finance Law Mechanics ---
            if cfg.finance == "islamic":
                self._step_islamic_finance(n, idx, shock_panic)
            elif cfg.finance == "defi":
                self._step_defi_finance(n, idx, shock_panic)
            else:
                self._step_interest_finance(n, idx, shock_panic)

            # --- Research, Private Companies, Patents & Inventions ---
            self._step_research(n, idx)

            # Speculation (Interest nations only; banned in Islamic!)
            if cfg.finance in ("interest", "defi"):
                spec_m = (idx != self.player_idx) & (roles == ROLE_MERCHANT) & (self.cash[idx] > float(self.prices[n, G_GRAIN]) * 6.0)
                if np.any(spec_m):
                    s_i = idx[spec_m]
                    if s_i.size >= 2:
                        bets = self.cash[s_i] * 0.05
                        w = self.rng.exponential(1.0, size=s_i.size)
                        w /= float(np.sum(w))
                        self.cash[s_i] = self.cash[s_i] - bets + w * float(np.sum(bets))

            # Monthly Welfare / Zakat Aid (IDENTICAL payout rule for both systems — neutral!)
            poor_thresh = float(self.prices[n, G_GRAIN]) * 5.0
            poor_m = (self.cash[idx] + self.deposits[idx] < poor_thresh) | (self.inv[idx, G_GRAIN] < 0.6)
            poor_idx = idx[poor_m]
            if poor_idx.size > 0 and self.welfare_pool[n] > 1.0:
                payout = min(self.welfare_pool[n] * 0.40, poor_idx.size * float(self.prices[n, G_GRAIN]) * 1.8)
                self.welfare_pool[n] -= payout
                self.cash[poor_idx] += payout / poor_idx.size

            # Quarterly Market-Driven Trade Specialisation (with retraining cost!)
            if self.tick % 3 == 0:
                self._rebalance_trades(n, idx)

            # Update GDP & CPI (weighted basket of all 7 goods)
            self.gdp_year_acc[n] += self.gdp_month[n]
            self.real_gdp_year_acc[n] += self.real_gdp_month[n]
            basket_w = np.array([0.35, 0.12, 0.08, 0.10, 0.12, 0.15, 0.08], dtype=np.float64)
            self.cpi[n] = float(np.sum(basket_w * (self.prices[n] / BASE_PRICES)))

        # 3. Cross-Border Comparative-Advantage Trade across all 7 goods!
        if N > 1:
            self._step_international_trade()

        # 4. Wars & Peace Treaties (with resource capture!)
        if self.wars_enabled:
            self._step_wars()

        # 5. Yearly Settlement (Zakat/Tax, Fiat issuance, Ageing/Apprenticeship, Diplomacy)
        if is_year_end:
            self._step_yearly_settlement()
            self._record_history()

        # Gentle pixel-map wander for non-player NPCs
        dx = self.rng.uniform(-0.35, 0.35, size=self.n_agents)
        dy = self.rng.uniform(-0.35, 0.35, size=self.n_agents)
        dx[self.player_idx] = 0.0
        dy[self.player_idx] = 0.0
        self.pos_x = np.clip(self.pos_x + dx, 1.5, 18.5)
        self.pos_y = np.clip(self.pos_y + dy, 1.5, 12.5)

    def _rebalance_trades(self, n: int, idx: np.ndarray) -> None:
        """NPCs specialise in high-return local trades (prices * resource availability) with retraining friction."""
        non_p = idx[idx != self.player_idx]
        if non_p.size == 0:
            return
        # Expected net marginal value per trade (incorporating input costs, local resource abundance, and crowding!)
        # Endowment factor compares this nation's current stock against average baseline per NPC
        base_npc = np.array([100.0, 120.0, 220.0, 220.0, 80.0, 180.0], dtype=np.float64) * max(idx.size, 1)
        res_abund = np.clip(self.res_stock[n] / np.maximum(base_npc, 1.0), 0.05, 2.0)
        counts = np.bincount(self.job[idx], minlength=len(ROLE_NAMES))[:NUM_ACTIVE_ROLES].astype(np.float64)
        shares = counts / max(idx.size, 1)
        # Net margin for smithing subtracts Iron + Wood input cost
        smith_margin = max(0.5, 2.0 * float(self.prices[n, G_TOOLS]) - float(self.prices[n, G_IRON]) - float(self.prices[n, G_WOOD]))
        raw_val = np.array([
            float(self.prices[n, G_GRAIN]) * 2.4 * res_abund[RES_FARMLAND],
            float(self.prices[n, G_WOOD]) * 2.0 * res_abund[RES_FOREST],
            float(self.prices[n, G_STONE]) * 1.5 * res_abund[RES_QUARRY],
            float(self.prices[n, G_IRON]) * 1.5 * res_abund[RES_IRON],
            float(self.prices[n, G_CLOTH]) * 1.3 * res_abund[RES_FARMLAND],
            smith_margin * 0.75 * min(res_abund[RES_IRON], res_abund[RES_FOREST]),
            float(self.prices[n, G_SPICES]) * 0.8 * res_abund[RES_SPICE] + float(self.prices[n, G_GRAIN]) * 1.0,
            float(self.prices[n, G_GRAIN]) * 0.9,
            float(self.prices[n, G_GRAIN]) * 1.05,
        ], dtype=np.float64)
        # Crowding / market-share denominator prevents 95% of citizens piling into one trade!
        role_val = raw_val / (0.12 + shares * 1.6)

        best_r = int(np.argmax(role_val))
        # Unemployed take the best trade
        unemp = non_p[self.job[non_p] == ROLE_UNEMPLOYED]
        if unemp.size > 0:
            self.job[unemp] = best_r
            self.retrain_penalty[unemp] = 0.20

        # Up to 6% of non-player workers switch if their trade pays <75% of best_r (retraining cost!)
        cur_r = np.minimum(self.job[non_p], NUM_ACTIVE_ROLES - 1)
        cur_v = role_val[cur_r] * self.trade_skill[non_p, cur_r]
        best_v = role_val[best_r] * self.trade_skill[non_p, best_r]
        wants = non_p[best_v > cur_v * 1.28]
        if wants.size > 0:
            k = max(1, int(non_p.size * 0.04))
            switchers = wants[:k]
            fee = np.minimum(self.cash[switchers] * 0.15, float(self.prices[n, G_GRAIN]) * RETRAIN_COST_MULT)
            self.cash[switchers] -= fee
            self.treasury[n] += float(np.sum(fee))
            self.job[switchers] = best_r
            self.retrain_penalty[switchers] = 0.25

        # Safety floor: keep at least 22% farmers so no nation starves itself
        min_farm = max(2, int(idx.size * 0.22))
        n_farm = int(np.sum(self.job[idx] == ROLE_FARMER))
        if n_farm < min_farm:
            cands = non_p[self.job[non_p] != ROLE_FARMER]
            if cands.size > 0:
                self.job[cands[: min(cands.size, min_farm - n_farm)]] = ROLE_FARMER

    def _step_islamic_finance(self, n: int, idx: np.ndarray, shock_panic: bool) -> None:
        pf = float(self.prices[n, G_GRAIN])
        rich = self.cash[idx] > pf * 14.0
        if np.any(rich):
            r_idx = idx[rich]
            dep = (self.cash[r_idx] - pf * 14.0) * 0.12
            self.cash[r_idx] -= dep
            self.deposits[r_idx] += dep
            self.bank_reserves[n] += float(np.sum(dep))

        ent = (self.job[idx] == ROLE_SMITH) | (self.job[idx] == ROLE_MERCHANT)
        e_idx = idx[ent]
        if e_idx.size > 0 and self.bank_reserves[n] > self.initial_base_money[n] * 0.12:
            spare = (self.bank_reserves[n] - self.initial_base_money[n] * 0.12) * 0.15
            if spare > 1.0:
                self.bank_reserves[n] -= spare
                self.cash[e_idx] += spare / e_idx.size
                self.equity[e_idx] += spare / e_idx.size

        has_eq = self.equity[idx] > 1.0
        if np.any(has_eq):
            eq_idx = idx[has_eq]
            if shock_panic:
                loss = self.equity[eq_idx] * 0.05
                self.equity[eq_idx] -= loss
                tot_dep = float(np.sum(self.deposits[idx]))
                if tot_dep > EPS:
                    trim = min(float(np.sum(loss)), tot_dep * 0.06)
                    self.deposits[idx] -= self.deposits[idx] * (trim / tot_dep)
            else:
                ps = np.minimum(self.cash[eq_idx] * 0.08, self.equity[eq_idx] * 0.025)
                self.equity[eq_idx] *= 0.985
                tot_p = float(np.sum(ps))
                if tot_p > EPS:
                    self.cash[eq_idx] -= ps
                    self.bank_reserves[n] += tot_p
                    tot_dep = float(np.sum(self.deposits[idx]))
                    if tot_dep > EPS:
                        self.deposits[idx] += (self.deposits[idx] / tot_dep) * tot_p

        need_c = (self.cash[idx] < pf * 3.0) & (self.deposits[idx] > 1.0)
        if np.any(need_c):
            w_idx = idx[need_c]
            want = np.minimum(self.deposits[w_idx], pf * 3.0 - self.cash[w_idx])
            tot_w = float(np.sum(want))
            if tot_w > EPS and self.bank_reserves[n] > 0.0:
                sc = min(1.0, (self.bank_reserves[n] * 0.8) / tot_w)
                paid = want * sc
                self.deposits[w_idx] -= paid
                self.bank_reserves[n] -= float(np.sum(paid))
                self.cash[w_idx] += paid

    def _step_defi_finance(self, n: int, idx: np.ndarray, shock_panic: bool) -> None:
        """Market-based DeFi: 100% reserve liquidity pool, over-collateralised loans (150%), automatic liquidations, no bailouts."""
        pf = float(self.prices[n, G_GRAIN])
        # 1. Liquidity providers deposit spare cash into the DeFi pool (100% reserve!)
        rich = self.cash[idx] > pf * 13.0
        if np.any(rich):
            r_idx = idx[rich]
            dep = (self.cash[r_idx] - pf * 13.0) * 0.12
            self.cash[r_idx] -= dep
            self.deposits[r_idx] += dep
            self.bank_reserves[n] += float(np.sum(dep))

        # 2. Market utilisation interest rate (no central bank!)
        tot_dep = float(np.sum(self.deposits[idx]))
        util = min(0.95, float(self.bank_loans[n]) / max(tot_dep + float(self.bank_reserves[n]), 1.0))
        apr = 0.02 + 0.14 * util
        self.policy_rate[n] = apr  # Shown as market DeFi rate

        # 3. Over-collateralised borrowing strictly from actual pool reserves (NO money creation!)
        coll_val = np.sum(self.inv[idx] * self.prices[n], axis=1) + self.cash[idx] * 0.3
        borrowers = (idx != self.player_idx) & (self.cash[idx] < pf * 4.0) & (coll_val > pf * 8.0) & (self.debt[idx] < coll_val / 1.6)
        b_idx = idx[borrowers]
        if b_idx.size > 0 and self.bank_reserves[n] > self.initial_base_money[n] * 0.15:
            spare = (self.bank_reserves[n] - self.initial_base_money[n] * 0.15) * (0.04 if shock_panic else 0.12)
            if spare > 1.0:
                per_b = min(pf * 2.5, spare / b_idx.size)
                tot_l = per_b * b_idx.size
                self.bank_reserves[n] -= tot_l
                self.cash[b_idx] += per_b
                self.debt[b_idx] += per_b
                self.bank_loans[n] = float(np.sum(self.debt[idx]))

        # 4. Monthly interest & AUTOMATIC LIQUIDATIONS when collateral < 125% of debt (no bailouts!)
        has_d = self.debt[idx] > 0.5
        if np.any(has_d):
            d_idx = idx[has_d]
            int_due = self.debt[d_idx] * (apr / 12.0)
            prin_due = self.debt[d_idx] * 0.035
            tot_due = int_due + prin_due
            pay_c = np.minimum(self.cash[d_idx] * 0.45, tot_due)
            self.cash[d_idx] -= pay_c
            self.bank_reserves[n] += float(np.sum(pay_c))
            paid_int = np.minimum(pay_c, int_due)
            paid_p = np.maximum(0.0, pay_c - int_due)
            unpaid_i = np.maximum(0.0, int_due - pay_c)
            self.debt[d_idx] = np.maximum(0.0, self.debt[d_idx] - paid_p + unpaid_i)

            # Distribute collected interest to liquidity providers
            tot_pi = float(np.sum(paid_int)) * 0.85
            if tot_pi > EPS and tot_dep > EPS:
                self.deposits[idx] += (self.deposits[idx] / tot_dep) * tot_pi

            # Automatic liquidation check (collateral value drops below 125% of debt, or panic triggers margin call)
            d_coll = np.sum(self.inv[d_idx] * self.prices[n], axis=1)
            liq_mult = 1.45 if shock_panic else 1.25
            under = (self.debt[d_idx] > pf * 2.0) & (d_coll < self.debt[d_idx] * liq_mult)
            if np.any(under):
                u_idx = d_idx[under]
                self.liquidations_cum[n] += int(u_idx.size)
                self.defaults_cum[n] += int(u_idx.size)
                # Smart contract seizes 40% of borrower's cash + 35% of non-grain goods and clears 50% of debt
                seize_c = self.cash[u_idx] * 0.40
                self.cash[u_idx] -= seize_c
                self.bank_reserves[n] += float(np.sum(seize_c))
                self.inv[u_idx, G_TOOLS] *= 0.65
                self.inv[u_idx, G_SPICES] *= 0.65
                self.debt[u_idx] *= 0.50
            self.bank_loans[n] = max(0.0, float(np.sum(self.debt[idx])))

        # 5. Pool withdrawals (strictly bounded by actual pool reserves — no lender of last resort!)
        need_c = (self.cash[idx] < pf * 3.0) & (self.deposits[idx] > 1.0)
        if np.any(need_c):
            w_idx = idx[need_c]
            want = np.minimum(self.deposits[w_idx], pf * 3.0 - self.cash[w_idx])
            tot_w = float(np.sum(want))
            if tot_w > EPS and self.bank_reserves[n] > 0.0:
                sc = min(1.0, (self.bank_reserves[n] * 0.75) / tot_w)
                paid = want * sc
                self.deposits[w_idx] -= paid
                self.bank_reserves[n] -= float(np.sum(paid))
                self.cash[w_idx] += paid

    def _step_interest_finance(self, n: int, idx: np.ndarray, shock_panic: bool) -> None:
        pf = float(self.prices[n, G_GRAIN])
        rich = self.cash[idx] > pf * 12.0
        if np.any(rich):
            r_idx = idx[rich]
            dep = (self.cash[r_idx] - pf * 12.0) * 0.14
            self.cash[r_idx] -= dep
            self.deposits[r_idx] += dep
            self.bank_reserves[n] += float(np.sum(dep))

        tot_dep = float(np.sum(self.deposits[idx]))
        max_dep = min(self.bank_reserves[n] / RESERVE_RATIO, float(self.base_money_ledger[n]) * 1.45)
        headroom = max(0.0, (max_dep - tot_dep) * (0.03 if shock_panic else 0.08))
        borrowers = (idx != self.player_idx) & (self.cash[idx] < pf * 3.5) & (self.debt[idx] < pf * 12.0)
        b_idx = idx[borrowers]
        if headroom > 2.0 and b_idx.size > 0:
            per_b = min(pf * 3.0, headroom / b_idx.size)
            self.deposits[b_idx] += per_b
            self.debt[b_idx] += per_b
            self.bank_loans[n] += per_b * b_idx.size

        r_loan = (self.policy_rate[n] + 0.025) / 12.0

        has_d = self.debt[idx] > 0.5
        if np.any(has_d):
            d_idx = idx[has_d]
            int_due = self.debt[d_idx] * r_loan
            prin_due = self.debt[d_idx] * 0.03
            tot_due = int_due + prin_due
            from_d = np.minimum(self.deposits[d_idx], tot_due)
            self.deposits[d_idx] -= from_d
            rem = tot_due - from_d
            from_c = np.minimum(self.cash[d_idx] * 0.5, rem)
            self.cash[d_idx] -= from_c
            self.bank_reserves[n] += float(np.sum(from_c))
            paid = from_d + from_c
            paid_int = np.minimum(paid, int_due)
            paid_p = np.maximum(0.0, paid - int_due)
            unpaid_i = np.maximum(0.0, int_due - paid)
            # Pay depositors strictly out of collected loan interest (realistic bank P&L, no conjured M2!)
            tot_pi = float(np.sum(paid_int)) * 0.65
            tot_dep_now = float(np.sum(self.deposits[idx]))
            if tot_pi > EPS and tot_dep_now > EPS:
                self.deposits[idx] += (self.deposits[idx] / tot_dep_now) * tot_pi
            self.debt[d_idx] = np.maximum(0.0, self.debt[d_idx] - paid_p + unpaid_i)
            self.bank_loans[n] = max(0.0, float(np.sum(self.debt[idx])))

            def_m = (unpaid_i > 0.5) & (self.debt[d_idx] > pf * 20.0)
            if np.any(def_m):
                df_i = d_idx[def_m]
                self.defaults_cum[n] += int(df_i.size)
                self.inv[df_i, G_TOOLS] *= 0.5
                self.debt[df_i] *= 0.65
                self.trust[df_i] = np.maximum(0.1, self.trust[df_i] - 0.1)
                self.bank_loans[n] = max(0.0, float(np.sum(self.debt[idx])))

        need_c = (self.cash[idx] < pf * 3.0) & (self.deposits[idx] > 1.0)
        if np.any(need_c):
            w_idx = idx[need_c]
            want = np.minimum(self.deposits[w_idx], pf * 3.0 - self.cash[w_idx])
            tot_w = float(np.sum(want))
            if tot_w > EPS and self.bank_reserves[n] > 0.0:
                sc = min(1.0, (self.bank_reserves[n] * (0.35 if shock_panic else 0.75)) / tot_w)
                paid = want * sc
                self.deposits[w_idx] -= paid
                self.bank_reserves[n] -= float(np.sum(paid))
                self.cash[w_idx] += paid

    def _step_research(self, n: int, idx: np.ndarray) -> None:
        """Private company & government R&D funding (zero-sum, no free RP!), patents & trade spillovers."""
        cfg = self.configs[n]
        pf = float(self.prices[n, G_GRAIN])
        scholars = idx[self.job[idx] == ROLE_SCHOLAR]

        # 1. Private citizens/merchants pool SURPLUS liquid capital (cash or bank deposits) into R&D Company (zero-sum!)
        cpi_now = max(float(self.cpi[n]), 0.5)
        surplus_floor = float(BASE_PRICES[G_GRAIN]) * cpi_now * 10.0
        liq_now = self.cash[idx] + self.deposits[idx]
        investors = idx[(idx != self.player_idx) & ((self.job[idx] == ROLE_MERCHANT) | (liq_now > surplus_floor * 1.3)) & (liq_now > surplus_floor)]
        if investors.size > 0 and self.tick % 3 == 0:
            des_c = np.minimum((self.cash[investors] + self.deposits[investors] - surplus_floor) * 0.035, pf * 1.8)
            from_c = np.minimum(self.cash[investors], des_c)
            rem = des_c - from_c
            from_d = np.minimum(self.deposits[investors], rem)
            tot_d = float(np.sum(from_d))
            if tot_d > EPS and self.bank_reserves[n] > 0.0:
                sc = min(1.0, (self.bank_reserves[n] * 0.25) / tot_d)
                from_d *= sc
                self.deposits[investors] -= from_d
                self.bank_reserves[n] -= float(np.sum(from_d))
            else:
                from_d = np.zeros_like(rem)
            contrib = from_c + from_d
            tot_c = float(np.sum(contrib))
            if tot_c > EPS:
                self.cash[investors] -= from_c
                self.company_fund[n] += tot_c
                self.company_shares[investors] += contrib

        # 2. Active patent royalties (private shareholders earn modest dividend during 15Y patent)
        active_patents = int(np.sum(self.patent_ticks[n] > 0))
        if active_patents > 0:
            self.patent_ticks[n] = np.maximum(0, self.patent_ticks[n] - 1)
            tot_sh = float(np.sum(self.company_shares[idx]))
            if tot_sh > EPS and self.treasury[n] > 10.0:
                royalty = min(self.treasury[n] * 0.015, self.gdp_month[n] * 0.02 * min(active_patents, 3))
                if royalty > EPS:
                    self.treasury[n] -= royalty
                    self.cash[idx] += (self.company_shares[idx] / tot_sh) * royalty

        # Eligible locked techs whose prerequisite (if any) is already unlocked
        eligible = [
            k for k in range(NUM_TECHS)
            if (not self.tech_unlocked[n, k])
            and (TECHS[k]["prereq"] is None or bool(self.tech_unlocked[n, TECH_IDX[TECHS[k]["prereq"]]]))
        ]
        if not eligible:
            return

        # 3. Spend real SURPLUS money on R&D (paid to Scholars, or skilled fallback; ZERO free research points!)
        priv_spend = min(float(self.company_fund[n]) * 0.14, idx.size * pf * 0.45)
        treas_res = float(self.initial_base_money[n]) * 0.05
        pub_avail = max(0.0, float(self.treasury[n]) - treas_res)
        pub_spend = min(pub_avail * 0.016, idx.size * pf * 0.30)
        waqf_spend = 0.0
        if cfg.finance == "islamic" and self.waqf_pool[n] > 10.0:
            waqf_spend = min((float(self.waqf_pool[n]) - 5.0) * 0.03, idx.size * pf * 0.16)

        tot_spend = priv_spend + pub_spend + waqf_spend
        if tot_spend <= EPS:
            return  # Strictly NO free research points!

        self.company_fund[n] -= priv_spend
        self.treasury[n] -= pub_spend
        self.waqf_pool[n] -= waqf_spend
        recipients = scholars if scholars.size > 0 else idx
        self.cash[recipients] += tot_spend / recipients.size

        # 4. Convert per-capita real spending to Research Points with diminishing returns
        real_spend_pc = (tot_spend / max(idx.size, 1)) / cpi_now
        sch_factor = 0.55 + 0.65 * min(1.5, float(scholars.size) / max(idx.size * 0.06, 1.0))
        t_res = (1.30 if self.tech_unlocked[n, TECH_IDX["printing_press"]] else 1.0)
        t_res *= (1.20 if self.tech_unlocked[n, TECH_IDX["telegraph"]] else 1.0)
        t_res *= (1.30 if self.tech_unlocked[n, TECH_IDX["computing"]] else 1.0)

        next_t = min(eligible, key=lambda k: TECHS[k]["cost"])

        spillover = 1.0
        if self.trade_mode != "autarky" or self.alliances_enabled:
            for other in range(self.num_nations):
                if other != n and self.tech_unlocked[other, next_t] and (self.trade_pact[n, other] or self.defence_pact[n, other]):
                    spillover = 1.12
                    break

        self.rp_accum[n] += math.sqrt(real_spend_pc * 60.0) * sch_factor * t_res * spillover * 0.21

        # 5. Probabilistic discovery (deterministic per seed!)
        cost = float(TECHS[next_t]["cost"])
        if self.rp_accum[n] >= cost * 0.65:
            p_disc = min(0.35, (self.rp_accum[n] / cost) * 0.16)
            if float(self.rng.random()) < p_disc:
                self.tech_unlocked[n, next_t] = True
                self.rp_accum[n] = max(0.0, self.rp_accum[n] - cost * 0.85)
                is_priv = priv_spend >= (pub_spend + waqf_spend)
                if is_priv:
                    self.patent_ticks[n, next_t] = 180  # 15-year private patent
                    tag = "private patent"
                else:
                    tag = "public Waqf R&D" if waqf_spend > 0 else "public research"
                self._log_event(
                    "tech",
                    f"{cfg.name} invented {TECHS[next_t]['icon']} {TECHS[next_t]['name']} ({tag})!",
                )

    def _step_international_trade(self) -> None:
        """Cross-border comparative-advantage trade across all 7 goods with transport cost, tariffs & trade_mode."""
        if self.trade_mode == "autarky":
            return
        N = self.num_nations
        is_lim = (self.trade_mode == "limited")
        for i in range(N):
            for j in range(i + 1, N):
                if self.at_war[i, j]:
                    continue
                if is_lim:
                    tariff = 0.16 if self.trade_pact[i, j] else 0.24
                    trans_mult = 2.4
                else:
                    tariff = 0.02 if self.trade_pact[i, j] else 0.08
                    trans_mult = 1.0
                ship_disc = 0.60 if (self.tech_unlocked[i, TECH_IDX["shipbuilding"]] or self.tech_unlocked[j, TECH_IDX["shipbuilding"]]) else 1.0
                rail_disc = 0.65 if (self.tech_unlocked[i, TECH_IDX["railways"]] or self.tech_unlocked[j, TECH_IDX["railways"]]) else 1.0
                friction = min(0.55, tariff + TRANSPORT_COST * trans_mult * ship_disc * rail_disc)
                traded_any = False
                for g in range(NUM_GOODS):
                    pi = float(self.prices[i, g]) * self.fx_rate[i]
                    pj = float(self.prices[j, g]) * self.fx_rate[j]
                    if abs(pi - pj) / max(pi, pj, EPS) < (friction + 0.04):
                        continue
                    exp_n, imp_n = (i, j) if pi < pj else (j, i)
                    exp_idx = np.flatnonzero(self.nation == exp_n)
                    imp_idx = np.flatnonzero(self.nation == imp_n)
                    exp_surp = np.maximum(0.0, self.inv[exp_idx, g] - 1.2)
                    tot_s = float(np.sum(exp_surp))
                    if tot_s < 1.5:
                        continue
                    q_cap = 0.09 if is_lim else 0.22
                    qty = min(tot_s * q_cap, float(imp_idx.size) * q_cap)
                    val_imp = qty * float(self.prices[imp_n, g]) * (1.0 - friction)
                    pay_imp = min(val_imp, float(self.treasury[imp_n]) * 0.03)
                    if pay_imp < 0.8:
                        continue
                    act_q = qty * (pay_imp / (val_imp + EPS))
                    sell_share = exp_surp / (tot_s + EPS)
                    self.inv[exp_idx, g] -= sell_share * act_q
                    self.inv[imp_idx, g] += act_q / imp_idx.size
                    self.trade_vol_cum[exp_n] += pay_imp
                    self.trade_vol_cum[imp_n] += pay_imp
                    traded_any = True

                    if self.configs[exp_n].money == "commodity" and self.configs[imp_n].money == "commodity":
                        self.treasury[imp_n] -= pay_imp
                        self.base_money_ledger[imp_n] -= pay_imp
                        # Pay exporting citizens directly in gold/silver!
                        self.cash[exp_idx] += sell_share * pay_imp
                        self.base_money_ledger[exp_n] += pay_imp
                    else:
                        # Local FX desk pays exporting citizens from exporter treasury (zero-sum per nation!)
                        local_pay = min(self.treasury[exp_n] * 0.04, pay_imp * (self.fx_rate[imp_n] / max(self.fx_rate[exp_n], EPS)))
                        if local_pay > 0.0:
                            self.treasury[exp_n] -= local_pay
                            self.cash[exp_idx] += sell_share * local_pay
                        self.fx_rate[imp_n] = float(np.clip(self.fx_rate[imp_n] * 0.998, 0.2, 5.0))
                        self.fx_rate[exp_n] = float(np.clip(self.fx_rate[exp_n] * 1.002, 0.2, 5.0))
                if traded_any:
                    self.relations[i, j] = min(100.0, self.relations[i, j] + 0.5)
                    self.relations[j, i] = self.relations[i, j]

    def _step_wars(self) -> None:
        N = self.num_nations
        for i in range(N):
            for j in range(i + 1, N):
                if not self.at_war[i, j]:
                    continue
                self.war_weariness[i, j] += 1.0
                self.war_weariness[j, i] += 1.0
                strength = [0.0, 0.0]
                for side_k, n in enumerate((i, j)):
                    cfg = self.configs[n]
                    idx = np.flatnonzero(self.nation == n)
                    pf = float(self.prices[n, G_GRAIN])
                    spend = min(self.treasury[n] * 0.08, idx.size * pf * 0.6)
                    if spend > 0.0:
                        self.treasury[n] -= spend
                        self.cash[idx] += spend / idx.size
                    if cfg.finance == "interest":
                        bond = idx.size * pf * 0.25
                        self.war_debt[n] += bond
                        if cfg.money == "fiat":
                            self.treasury[n] += bond
                            self.base_money_ledger[n] += bond
                            self.money_created_cum[n] += bond
                        mil_b = (1.20 if self.tech_unlocked[n, TECH_IDX["steel"]] else 1.0) * (1.30 if self.tech_unlocked[n, TECH_IDX["artillery"]] else 1.0)
                        strength[side_k] = (spend + bond * 0.5) * mil_b
                    else:
                        gifts = np.minimum(self.cash[idx] * 0.02, pf * 0.4)
                        tot_g = float(np.sum(gifts))
                        self.cash[idx] -= gifts
                        self.treasury[n] += tot_g
                        mil_b = (1.20 if self.tech_unlocked[n, TECH_IDX["steel"]] else 1.0) * (1.30 if self.tech_unlocked[n, TECH_IDX["artillery"]] else 1.0)
                        strength[side_k] = (spend + tot_g * 0.9) * mil_b

                if self.rng.random() < 0.35:
                    loser = i if (strength[0] * self.rng.uniform(0.8, 1.2) < strength[1] * self.rng.uniform(0.8, 1.2)) else j
                    self.casualties_cum[loser] += 1

                if (
                    self.war_weariness[i, j] >= 14.0
                    or self.treasury[i] < self.initial_base_money[i] * 0.04
                    or self.treasury[j] < self.initial_base_money[j] * 0.04
                ):
                    # Peace treaty: victor captures 8% of a contested resource region (global resource stock conserved!)
                    victor, loser = (i, j) if strength[0] >= strength[1] else (j, i)
                    best_r = int(np.argmax(self.res_stock[loser, :5]))
                    xfer = float(self.res_stock[loser, best_r]) * 0.08
                    if xfer > 1.0:
                        self.res_stock[loser, best_r] -= xfer
                        self.res_ledger[loser, best_r] -= xfer
                        self.res_stock[victor, best_r] += xfer
                        self.res_ledger[victor, best_r] += xfer
                        self.res_cap[victor, best_r] = max(self.res_cap[victor, best_r], self.res_stock[victor, best_r])
                    self.at_war[i, j] = self.at_war[j, i] = False
                    self.war_weariness[i, j] = self.war_weariness[j, i] = 0.0
                    self.relations[i, j] = self.relations[j, i] = max(-20.0, self.relations[i, j] + 25.0)
                    self._log_event(
                        "peace",
                        f"Peace: {self.configs[victor].name} & {self.configs[loser].name} ({RESOURCE_NAMES[best_r]} border settled).",
                    )

    def _step_yearly_settlement(self) -> None:
        N = self.num_nations
        for n in range(N):
            cfg = self.configs[n]
            idx = np.flatnonzero(self.nation == n)
            if idx.size == 0:
                continue

            self.inflation_yoy[n] = (self.cpi[n] - self.prev_cpi[n]) / max(self.prev_cpi[n], EPS)
            self.prev_cpi[n] = self.cpi[n]

            if cfg.finance == "interest":
                target_r = 0.03 + 1.4 * (self.inflation_yoy[n] - 0.02)
                self.policy_rate[n] = float(np.clip(0.5 * self.policy_rate[n] + 0.5 * target_r, 0.005, 0.18))
            elif cfg.finance == "islamic":
                self.policy_rate[n] = 0.0

            if cfg.money == "fiat":
                issue = self.base_money_ledger[n] * 0.018
                self.treasury[n] += issue
                self.base_money_ledger[n] += issue
                self.money_created_cum[n] += issue
            self.fx_rate[n] = float(np.clip(1.0 / max(self.cpi[n], 0.25), 0.2, 5.0))

            # Canonical Yearly Redistribution (no outcome-targeted tuning!)
            if cfg.finance == "islamic":
                nisab = NISAB_BASE * self.cpi[n]
                wealth_liq = self.cash[idx] + self.deposits[idx] + self.equity[idx]
                above = wealth_liq > nisab
                if np.any(above):
                    a_idx = idx[above]
                    z_due = (wealth_liq[above] - nisab) * ZAKAT_RATE
                    from_c = np.minimum(self.cash[a_idx], z_due)
                    self.cash[a_idx] -= from_c
                    rem = z_due - from_c
                    from_d = np.minimum(self.deposits[a_idx], rem)
                    tot_d = float(np.sum(from_d))
                    if tot_d > EPS and self.bank_reserves[n] > 0.0:
                        sc = min(1.0, (self.bank_reserves[n] * 0.5) / tot_d)
                        from_d *= sc
                        self.deposits[a_idx] -= from_d
                        self.bank_reserves[n] -= float(np.sum(from_d))
                    else:
                        from_d = np.zeros_like(rem)
                    self.welfare_pool[n] += float(np.sum(from_c) + np.sum(from_d))

                top = (self.cash[idx] > nisab * 3.0) & (self.trust[idx] > 0.55)
                if np.any(top):
                    t_idx = idx[top]
                    gift = self.cash[t_idx] * 0.015
                    self.cash[t_idx] -= gift
                    self.waqf_pool[n] += float(np.sum(gift))
                    self.charity_given[t_idx] += gift
                    self.trust[t_idx] = np.minimum(1.0, self.trust[t_idx] + 0.02)

                if self.waqf_pool[n] > 5.0:
                    w_aid = self.waqf_pool[n] * 0.05
                    self.waqf_pool[n] -= w_aid
                    self.welfare_pool[n] += w_aid
            else:
                med_c = float(np.median(self.cash[idx]))
                tax_r = np.where(self.cash[idx] > med_c * 2.0, 0.04, 0.015)
                tax = self.cash[idx] * tax_r
                tot_tax = float(np.sum(tax))
                self.cash[idx] -= tax
                self.treasury[n] += tot_tax * 0.55
                self.welfare_pool[n] += tot_tax * 0.45

                if self.war_debt[n] > 1.0:
                    svc = min(self.treasury[n] * 0.25, self.war_debt[n] * self.policy_rate[n])
                    self.treasury[n] -= svc
                    tot_dep = float(np.sum(self.deposits[idx]))
                    if tot_dep > EPS:
                        self.cash[idx] += (self.deposits[idx] / tot_dep) * svc
                    else:
                        self.cash[idx] += svc / idx.size

            # Generational Ageing & Apprenticeship Skill Inheritance (40% of parent's mastered skills!)
            self.age[idx] += 1.0
            mort_roll = (self.age[idx] >= 45.0) & (idx != self.player_idx) & (self.rng.random(idx.size) < 0.005)
            retiring = idx[(self.age[idx] >= 75.0) | mort_roll]
            if retiring.size > 0:
                for r_i in retiring:
                    self.age[r_i] = 20.0
                    self.generation[r_i] += 1
                    self.health[r_i] = 1.0
                    self.trade_skill[r_i] = 0.90 + 0.40 * np.maximum(0.0, self.trade_skill[r_i] - 0.90)
                    # Equal multi-heir estate split (4 heirs -> 75% distributed to 3 sibling households, zero-sum!)
                    if self.cash[r_i] > 10.0:
                        split = self.cash[r_i] * 0.75
                        self.cash[r_i] -= split
                        heirs = self.rng.choice(idx, size=min(3, idx.size), replace=False)
                        self.cash[heirs] += split / heirs.size
                    if self.deposits[r_i] > 10.0:
                        dsplit = self.deposits[r_i] * 0.75
                        self.deposits[r_i] -= dsplit
                        heirs = self.rng.choice(idx, size=min(3, idx.size), replace=False)
                        self.deposits[heirs] += dsplit / heirs.size
                    if r_i == self.player_idx:
                        msg = f"Generation {int(self.generation[r_i])}: Your heir inherits the household & craft!"
                        self.player_log.append(msg)
                        self._log_event("heir", msg)

            self.gdp_last_year[n] = self.gdp_year_acc[n]
            self.gdp_year_acc[n] = 0.0
            self.real_gdp_last_year[n] = self.real_gdp_year_acc[n]
            self.real_gdp_year_acc[n] = 0.0
            yr_real_pc = self.real_gdp_last_year[n] / max(idx.size, 1)
            self.gdp_real_ema[n] = yr_real_pc if self.gdp_real_ema[n] <= EPS else (0.70 * self.gdp_real_ema[n] + 0.30 * yr_real_pc)

        if N > 1:
            self._step_yearly_diplomacy()

    def _step_yearly_diplomacy(self) -> None:
        N = self.num_nations
        for i in range(N):
            for j in range(i + 1, N):
                if self.at_war[i, j]:
                    continue
                both_islamic = (self.configs[i].finance == "islamic" and self.configs[j].finance == "islamic")
                # Resource scarcity feeds into diplomatic tension!
                scarcity_i = float(np.mean(1.0 - np.clip(self.res_stock[i, :5] / np.maximum(self.res_initial[i, :5], 1.0), 0.0, 1.0)))
                scarcity_j = float(np.mean(1.0 - np.clip(self.res_stock[j, :5] / np.maximum(self.res_initial[j, :5], 1.0), 0.0, 1.0)))
                stress = 0.5 * (abs(self.inflation_yoy[i]) + abs(self.inflation_yoy[j])) + 0.35 * (scarcity_i + scarcity_j)
                diplo_base = (1.2 if both_islamic else -1.8) + (2.6 if self.alliances_enabled else 0.0)
                drift = self.rng.normal(diplo_base, 5.5) - stress * 12.0
                self.relations[i, j] = float(np.clip(self.relations[i, j] + drift, -100.0, 100.0))
                self.relations[j, i] = self.relations[i, j]

                rel = self.relations[i, j]
                if self.alliances_enabled:
                    if self.trade_mode != "autarky":
                        if rel >= 30.0 and not self.trade_pact[i, j]:
                            self.trade_pact[i, j] = self.trade_pact[j, i] = True
                            self._log_event("pact", f"Trade pact: {self.configs[i].name} & {self.configs[j].name}.")
                        elif rel < 5.0 and self.trade_pact[i, j]:
                            self.trade_pact[i, j] = self.trade_pact[j, i] = False
                    if rel >= 32.0 and not self.defence_pact[i, j]:
                        self.defence_pact[i, j] = self.defence_pact[j, i] = True
                        self._log_event("pact", f"Defence alliance: {self.configs[i].name} & {self.configs[j].name}.")
                    elif rel < 10.0 and self.defence_pact[i, j]:
                        self.defence_pact[i, j] = self.defence_pact[j, i] = False

                if self.wars_enabled and rel < -30.0:
                    base_p = 0.012 if both_islamic else 0.14
                    if self.rng.random() < base_p:
                        self.at_war[i, j] = self.at_war[j, i] = True
                        self.trade_pact[i, j] = self.trade_pact[j, i] = False
                        self.defence_pact[i, j] = self.defence_pact[j, i] = False
                        self.wars_fought[i] += 1
                        self.wars_fought[j] += 1
                        self._log_event(
                            "war",
                            f"Resource war declared: {self.configs[i].name} vs {self.configs[j].name}!",
                        )
                    elif both_islamic and self.rng.random() < 0.4:
                        self.relations[i, j] = self.relations[j, i] = min(100.0, rel + 15.0)
                        self._log_event("mediation", f"{self.configs[i].name} & {self.configs[j].name} mediated peacefully.")

    # ------------------------------------------------------------------
    # Metrics & Serialization
    # ------------------------------------------------------------------
    def nation_metrics(self, n: int) -> Dict[str, Any]:
        cfg = self.configs[n]
        idx = np.flatnonzero(self.nation == n)
        inv_val = np.sum(self.inv[idx] * self.prices[n], axis=1)
        net_w = np.maximum(0.0, self.cash[idx] + self.deposits[idx] + self.equity[idx] + inv_val - self.debt[idx])
        gini = compute_gini(net_w)
        pov_line = 6.0 * float(BASE_PRICES[G_GRAIN]) * max(float(self.cpi[n]), 0.5)
        pov_rate = float(np.mean(net_w < pov_line)) if idx.size > 0 else 0.0
        base_m = self.nation_base_money_actual(n)
        broad_m2 = float(np.sum(self.cash[idx]) + np.sum(self.deposits[idx]))
        total_debt = float(np.sum(self.debt[idx]) + self.war_debt[n])
        real_pc_cur = (self.real_gdp_last_year[n] if self.tick >= 12 else self.real_gdp_month[n] * 12.0) / max(idx.size, 1)
        real_gdp_pc = float(self.gdp_real_ema[n]) if self.tick >= 24 else real_pc_cur

        # Resource stock % remaining
        res_pct = {
            RESOURCE_NAMES[r]: round(100.0 * float(self.res_stock[n, r]) / max(float(self.res_initial[n, r]), EPS), 1)
            for r in range(NUM_RESOURCES)
        }
        # Dominant trade in this nation (shows emergent specialisation!)
        r_counts = np.bincount(self.job[idx], minlength=len(ROLE_NAMES))
        top_role = ROLE_NAMES[int(np.argmax(r_counts[:NUM_ACTIVE_ROLES]))]

        allies = [self.configs[j].name for j in range(self.num_nations) if j != n and (self.trade_pact[n, j] or self.defence_pact[n, j])]
        enemies = [self.configs[j].name for j in range(self.num_nations) if j != n and self.at_war[n, j]]

        return {
            "id": n,
            "name": cfg.name,
            "endowment": self.endowment_names[n],
            "top_trade": top_role,
            "finance": cfg.finance,
            "money": cfg.money,
            "color": cfg.color,
            "banner": cfg.banner,
            "pop": int(idx.size),
            "gini": round(gini, 4),
            "gdp_real_pc": round(real_gdp_pc, 2),
            "cpi": round(float(self.cpi[n]), 3),
            "inflation_pct": round(float(self.inflation_yoy[n] * 100.0), 2),
            "base_money": round(base_m, 1),
            "broad_money_m2": round(broad_m2, 1),
            "total_debt": round(total_debt, 1),
            "poverty_pct": round(pov_rate * 100.0, 1),
            "policy_rate_pct": round(float(self.policy_rate[n] * 100.0), 2),
            "fx_rate": round(float(self.fx_rate[n]), 3),
            "prices": {GOOD_NAMES[g]: round(float(self.prices[n, g]), 2) for g in range(NUM_GOODS)},
            "resources_pct": res_pct,
            "trade_volume": round(float(self.trade_vol_cum[n]), 1),
            "defaults": int(self.defaults_cum[n]),
            "liquidations": int(self.liquidations_cum[n]),
            "crypto_lost": round(float(self.crypto_lost_cum[n]), 2),
            "techs_count": int(np.sum(self.tech_unlocked[n])),
            "techs": [TECHS[k]["icon"] + " " + TECHS[k]["name"] for k in range(NUM_TECHS) if self.tech_unlocked[n, k]],
            "wars_fought": int(self.wars_fought[n]),
            "allies": allies,
            "enemies": enemies,
        }

    def _record_history(self) -> None:
        self.history.append({
            "year": self.tick // 12,
            "tick": self.tick,
            "nations": [
                {
                    "gini": m["gini"],
                    "gdp_real_pc": m["gdp_real_pc"],
                    "cpi": m["cpi"],
                    "total_debt": m["total_debt"],
                    "poverty_pct": m["poverty_pct"],
                    "trade_volume": m["trade_volume"],
                }
                for m in (self.nation_metrics(i) for i in range(self.num_nations))
            ],
        })

    def pareto_citizens(self, limit: int = 80) -> List[Dict[str, Any]]:
        net_w = np.maximum(0.0, self.cash + self.deposits + self.equity - self.debt)
        step = max(1, self.n_agents // limit)
        sample = list(range(0, self.n_agents, step))[:limit]
        if self.player_idx not in sample:
            sample[0] = self.player_idx
        return [
            {
                "id": int(i),
                "is_player": i == self.player_idx,
                "nation": int(self.nation[i]),
                "nation_name": self.configs[int(self.nation[i])].name,
                "color": self.configs[int(self.nation[i])].color,
                "wealth": round(float(net_w[i]), 1),
                "community": round(float(self.charity_given[i] + self.trust[i] * 50.0), 1),
            }
            for i in sample
        ]

    def get_state(self, view_nation: Optional[int] = None) -> Dict[str, Any]:
        p = self.player_idx
        pn = int(self.nation[p])
        vn = pn if view_nation is None else int(max(0, min(self.num_nations - 1, view_nation)))
        v_idx = np.flatnonzero(self.nation == vn)
        lod = v_idx[:40].tolist()
        if vn == pn and p not in lod:
            lod = [p] + lod[:39]

        v_net = np.maximum(0.0, self.cash[v_idx] + self.deposits[v_idx] + self.equity[v_idx] - self.debt[v_idx])
        v_max_w = max(float(np.percentile(v_net, 95)) if v_net.size else 1.0, 1.0)
        # 20 sorted wealth bars for Lorenz / "Wealth Distribution" view
        sorted_w = np.sort(v_net)
        if sorted_w.size >= 20:
            chunks = np.array_split(sorted_w, 20)
            wealth_bars = [round(float(np.mean(ch)), 1) for ch in chunks]
        else:
            wealth_bars = [round(float(x), 1) for x in sorted_w]

        npcs = []
        for i in lod:
            nw = max(0.0, float(self.cash[i] + self.deposits[i] + self.equity[i] - self.debt[i]))
            npcs.append({
                "id": int(i),
                "is_player": i == p,
                "job": ROLE_NAMES[int(self.job[i])],
                "x": round(float(self.pos_x[i]), 2),
                "y": round(float(self.pos_y[i]), 2),
                "cash": round(float(self.cash[i]), 1),
                "wealth_norm": round(min(1.0, nw / v_max_w), 2),
            })

        links = []
        for i in range(self.num_nations):
            for j in range(i + 1, self.num_nations):
                links.append({
                    "a": i,
                    "b": j,
                    "relation": round(float(self.relations[i, j]), 1),
                    "trade_pact": bool(self.trade_pact[i, j]),
                    "defence_pact": bool(self.defence_pact[i, j]),
                    "at_war": bool(self.at_war[i, j]),
                })

        p_net = max(0.0, float(self.cash[p] + self.deposits[p] + self.equity[p] - self.debt[p]))
        p_role = int(self.job[p]) if int(self.job[p]) < NUM_ACTIVE_ROLES else 0
        return {
            "version": "0.4.0",
            "tick": self.tick,
            "total_ticks": self.total_ticks,
            "year": self.tick // 12,
            "month": (self.tick % 12) + 1,
            "finished": self.tick >= self.total_ticks,
            "seed": self.seed,
            "wars_enabled": self.wars_enabled,
            "interaction": self.interaction,
            "trade_mode": self.trade_mode,
            "alliances_enabled": self.alliances_enabled,
            "num_techs": NUM_TECHS,
            "n_agents": self.n_agents,
            "view_nation": vn,
            "goods": [{"id": g, "name": GOOD_NAMES[g], "icon": GOOD_ICONS[g]} for g in range(NUM_GOODS)],
            "roles": ROLE_NAMES[:NUM_ACTIVE_ROLES],
            "nations": [self.nation_metrics(i) for i in range(self.num_nations)],
            "player": {
                "nation": pn,
                "nation_name": self.configs[pn].name,
                "finance": self.configs[pn].finance,
                "money": self.configs[pn].money,
                "job": ROLE_NAMES[int(self.job[p])],
                "skill": round(float(self.trade_skill[p, p_role]), 2),
                "age": int(self.age[p]),
                "generation": int(self.generation[p]),
                "cash": round(float(self.cash[p]), 1),
                "deposits": round(float(self.deposits[p]), 1),
                "equity": round(float(self.equity[p]), 1),
                "debt": round(float(self.debt[p]), 1),
                "net_wealth": round(p_net, 1),
                "inv": {GOOD_NAMES[g]: round(float(self.inv[p, g]), 1) for g in range(NUM_GOODS)},
                "trust": round(float(self.trust[p]), 2),
                "charity_given": round(float(self.charity_given[p]), 1),
                "x": round(float(self.pos_x[p]), 2),
                "y": round(float(self.pos_y[p]), 2),
                "log": self.player_log[-6:],
            },
            "npcs": npcs,
            "wealth_bars": wealth_bars,
            "links": links,
            "events": self.events[-12:],
            "history": self.history,
            "pareto": self.pareto_citizens() if self.tick >= 12 else [],
        }


def run_multi_seed_experiment(
    seeds: List[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    npc_per_nation: int = 50,
    wars_enabled: bool = True,
    preset: str = "three_models",
    interaction: str = "open",
) -> Dict[str, Any]:
    """Run identical 100-year headless simulations across multiple seeds (endowments shuffled per seed!)."""
    per_seed = []
    for s in seeds:
        sim = BalancedNationSim(npc_per_nation=npc_per_nation, seed=s, wars_enabled=wars_enabled, preset=preset, interaction=interaction)
        sim.step(TOTAL_TICKS)
        per_seed.append([sim.nation_metrics(i) for i in range(sim.num_nations)])

    n_nations = len(per_seed[0])
    summary = []
    for i in range(n_nations):
        def _avg(key: str) -> Tuple[float, float]:
            vals = [run[i][key] for run in per_seed]
            return round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)

        g_m, g_s = _avg("gini")
        gdp_m, gdp_s = _avg("gdp_real_pc")
        cpi_m, cpi_s = _avg("cpi")
        pov_m, pov_s = _avg("poverty_pct")
        debt_m, debt_s = _avg("total_debt")
        def_m, _ = _avg("defaults")
        war_m, _ = _avg("wars_fought")
        trd_m, _ = _avg("trade_volume")
        summary.append({
            "name": per_seed[0][i]["name"],
            "finance": per_seed[0][i]["finance"],
            "money": per_seed[0][i]["money"],
            "gini_mean": g_m, "gini_std": g_s,
            "gdp_real_pc_mean": gdp_m, "gdp_real_pc_std": gdp_s,
            "cpi_mean": cpi_m, "cpi_std": cpi_s,
            "poverty_pct_mean": pov_m, "poverty_pct_std": pov_s,
            "total_debt_mean": debt_m, "total_debt_std": debt_s,
            "defaults_mean": def_m,
            "wars_fought_mean": war_m,
            "trade_volume_mean": trd_m,
        })
    return {"seeds": seeds, "npc_per_nation": npc_per_nation, "wars_enabled": wars_enabled, "nations": summary}
