"""Balanced Nation — Vectorised NumPy Stock-Flow-Consistent ABM Simulation Core.

Simulates 1 to 5 nations over 100 years (1,200 monthly ticks) with up to 5,000+ NPCs.
Each nation locks its Finance Law ("islamic" | "interest") and Money Law ("commodity" | "fiat")
at setup. All nations start with identical per-capita purchasing power, resources, and
productivity so differences emerge from the rules, not parameter bias.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Job enum (int8)
JOB_FARMER = 0
JOB_MINER = 1
JOB_SMITH = 2
JOB_MERCHANT = 3
JOB_BANKER = 4
JOB_SOLDIER = 5
JOB_UNEMPLOYED = 6

JOB_NAMES = [
    "farmer",
    "miner",
    "smith",
    "merchant",
    "banker",
    "soldier",
    "unemployed",
]

DEFAULT_PRESETS = {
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
RESERVE_RATIO = 0.10
NISAB_BASE = 60.0  # Threshold for Zakat (2.5% yearly above nisab)
EPS = 1e-9


def compute_gini(values: np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative wealth array."""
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
        if self.finance not in ("islamic", "interest"):
            raise ValueError(f"Invalid finance law: {self.finance}")
        if self.money not in ("commodity", "fiat"):
            raise ValueError(f"Invalid money law: {self.money}")


class BalancedNationSim:
    """Vectorised NumPy ABM for Balanced Nation."""

    def __init__(
        self,
        nations: Optional[List[Dict[str, str]]] = None,
        npc_per_nation: int = 40,
        seed: int = 42,
        wars_enabled: bool = True,
        player_nation: int = 0,
        preset: str = "four_corners",
    ) -> None:
        if nations is None:
            raw_nations = DEFAULT_PRESETS.get(preset, DEFAULT_PRESETS["four_corners"])
        else:
            raw_nations = nations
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
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.total_ticks = TOTAL_TICKS
        self.player_idx = 0
        self.player_nation_init = int(max(0, min(self.num_nations - 1, player_nation)))

        n_total = self.num_nations * self.npc_per_nation
        self.n_agents = n_total

        # --- Agent Structure-of-Arrays (all identical initial conditions across nations) ---
        self.nation = np.repeat(np.arange(self.num_nations, dtype=np.int32), self.npc_per_nation)
        # Put player (index 0) in player_nation_init by swapping if needed
        if self.player_nation_init != 0:
            swap_i = self.player_nation_init * self.npc_per_nation
            self.nation[0], self.nation[swap_i] = self.nation[swap_i], self.nation[0]

        # Symmetric initial jobs per nation (same distribution for every nation!)
        base_jobs = np.zeros(self.npc_per_nation, dtype=np.int8)
        n_farm = max(1, int(round(self.npc_per_nation * 0.42)))
        n_mine = max(1, int(round(self.npc_per_nation * 0.14)))
        n_smith = max(1, int(round(self.npc_per_nation * 0.18)))
        n_merch = max(1, int(round(self.npc_per_nation * 0.14)))
        n_bank = max(1, int(round(self.npc_per_nation * 0.06)))
        # rest unemployed
        idx = 0
        base_jobs[idx:idx + n_farm] = JOB_FARMER; idx += n_farm
        base_jobs[idx:idx + n_mine] = JOB_MINER; idx += n_mine
        base_jobs[idx:idx + n_smith] = JOB_SMITH; idx += n_smith
        base_jobs[idx:idx + n_merch] = JOB_MERCHANT; idx += n_merch
        base_jobs[idx:idx + n_bank] = JOB_BANKER; idx += n_bank
        base_jobs[idx:] = JOB_UNEMPLOYED

        self.job = np.tile(base_jobs, self.num_nations).astype(np.int8)
        self.job[self.player_idx] = JOB_MERCHANT  # Player starts as an active citizen merchant

        # Symmetric initial ages & skills (drawn once per slot and tiled across nations for fairness!)
        slot_ages = self.rng.integers(20, 56, size=self.npc_per_nation).astype(np.float64)
        slot_skill = self.rng.uniform(0.85, 1.15, size=self.npc_per_nation)
        self.age = np.tile(slot_ages, self.num_nations)
        self.age[self.player_idx] = 24.0
        self.skill = np.tile(slot_skill, self.num_nations)
        self.skill[self.player_idx] = 1.05

        self.cash = np.full(n_total, INITIAL_CASH_PER_NPC, dtype=np.float64)
        self.deposits = np.zeros(n_total, dtype=np.float64)
        self.debt = np.zeros(n_total, dtype=np.float64)       # Interest loans or Qard Hasan principal
        self.equity = np.zeros(n_total, dtype=np.float64)     # Mudarabah/Musharakah venture capital
        self.food = np.full(n_total, 6.0, dtype=np.float64)
        self.tools = np.full(n_total, 2.0, dtype=np.float64)
        self.health = np.full(n_total, 1.0, dtype=np.float64)
        self.trust = np.full(n_total, 0.5, dtype=np.float64)
        self.charity_given = np.zeros(n_total, dtype=np.float64)
        self.generation = np.ones(n_total, dtype=np.int32)
        self.is_refugee = np.zeros(n_total, dtype=np.bool_)

        # Map positions on 20x14 tile town grid (for pixel-art LOD rendering)
        self.pos_x = self.rng.uniform(2.0, 17.0, size=n_total)
        self.pos_y = self.rng.uniform(2.0, 11.0, size=n_total)
        self.pos_x[self.player_idx] = 10.0
        self.pos_y[self.player_idx] = 7.0

        # --- Nation-level state arrays (length = num_nations) ---
        N = self.num_nations
        self.treasury = np.full(N, INITIAL_TREASURY_PER_NPC * self.npc_per_nation, dtype=np.float64)
        self.bank_reserves = np.full(N, INITIAL_BANK_RESERVES_PER_NPC * self.npc_per_nation, dtype=np.float64)
        self.welfare_pool = np.zeros(N, dtype=np.float64)  # Zakat pool (Islamic) or welfare fund (Interest)
        self.waqf_pool = np.zeros(N, dtype=np.float64)     # Waqf endowment (Islamic)
        self.bank_loans = np.zeros(N, dtype=np.float64)    # Aggregate bank loan book
        self.bank_equity = np.full(N, INITIAL_BANK_RESERVES_PER_NPC * self.npc_per_nation, dtype=np.float64)
        self.war_debt = np.zeros(N, dtype=np.float64)

        # Stock-flow conservation ledger for base money per nation
        self.base_money_ledger = (
            np.full(N, INITIAL_CASH_PER_NPC * self.npc_per_nation, dtype=np.float64)
            + self.treasury
            + self.bank_reserves
            + self.welfare_pool
            + self.waqf_pool
        )
        self.initial_base_money = self.base_money_ledger.copy()
        self.money_created_cum = np.zeros(N, dtype=np.float64)
        self.money_destroyed_cum = np.zeros(N, dtype=np.float64)

        # Prices (Food, Tools), wages, policy rate, FX rate vs unit 1.0
        self.price_food = np.full(N, 5.0, dtype=np.float64)
        self.price_tools = np.full(N, 12.0, dtype=np.float64)
        self.prev_cpi = np.full(N, 1.0, dtype=np.float64)
        self.cpi = np.full(N, 1.0, dtype=np.float64)
        self.inflation_yoy = np.zeros(N, dtype=np.float64)
        self.policy_rate = np.full(N, 0.04, dtype=np.float64)  # Annual rate (interest nations)
        self.fx_rate = np.ones(N, dtype=np.float64)            # Value of 1 unit of nation's currency
        self.gdp_month = np.zeros(N, dtype=np.float64)
        self.gdp_year_acc = np.zeros(N, dtype=np.float64)
        self.gdp_last_year = np.zeros(N, dtype=np.float64)
        self.defaults_cum = np.zeros(N, dtype=np.int32)
        self.wars_fought = np.zeros(N, dtype=np.int32)
        self.casualties_cum = np.zeros(N, dtype=np.int32)

        # Diplomacy matrices (N x N)
        self.relations = np.full((N, N), 20.0, dtype=np.float64)
        np.fill_diagonal(self.relations, 0.0)
        self.trade_pact = np.zeros((N, N), dtype=np.bool_)
        self.defence_pact = np.zeros((N, N), dtype=np.bool_)
        self.at_war = np.zeros((N, N), dtype=np.bool_)
        self.war_weariness = np.zeros((N, N), dtype=np.float64)

        # Event log & yearly history for charts
        self.events: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.player_log: List[str] = ["Joined as a citizen. Laws are locked for 100 years."]
        self._record_history()

    # ------------------------------------------------------------------
    # Helpers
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
        )

    def verify_invariants(self, tol: float = 1e-4) -> List[str]:
        """Return list of invariant violations (empty means all checks passed)."""
        errs: List[str] = []
        for arr_name, arr in [
            ("cash", self.cash),
            ("deposits", self.deposits),
            ("debt", self.debt),
            ("equity", self.equity),
            ("food", self.food),
            ("tools", self.tools),
            ("price_food", self.price_food),
            ("price_tools", self.price_tools),
            ("treasury", self.treasury),
            ("bank_reserves", self.bank_reserves),
        ]:
            if not np.all(np.isfinite(arr)):
                errs.append(f"Non-finite values in {arr_name} at tick {self.tick}")
            if np.any(arr < -tol):
                errs.append(f"Negative values in {arr_name} (min={float(np.min(arr)):.6f}) at tick {self.tick}")

        for n in range(self.num_nations):
            actual = self.nation_base_money_actual(n)
            expected = float(self.base_money_ledger[n])
            if abs(actual - expected) > max(tol, 1e-6 * abs(expected)):
                errs.append(
                    f"Stock-flow violation in {self.configs[n].name} at tick {self.tick}: "
                    f"actual={actual:.6f} vs ledger={expected:.6f} (diff={actual - expected:.6f})"
                )
            pop_n = int(np.sum(self.nation == n))
            if pop_n < max(1, int(self.npc_per_nation * 0.4)):
                errs.append(f"Population collapse in {self.configs[n].name}: {pop_n}")
        return errs

    # ------------------------------------------------------------------
    # Player citizen actions
    # ------------------------------------------------------------------
    def player_action(self, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        p = self.player_idx
        n = int(self.nation[p])
        cfg = self.configs[n]

        if action == "walk":
            tx = float(params.get("x", self.pos_x[p]))
            ty = float(params.get("y", self.pos_y[p]))
            self.pos_x[p] = float(max(1.0, min(18.0, tx)))
            self.pos_y[p] = float(max(1.0, min(12.0, ty)))
            return {"ok": True, "msg": f"Walked to ({self.pos_x[p]:.0f}, {self.pos_y[p]:.0f})"}

        if action == "work":
            # Citizen puts in extra shift producing food & tools and earning skill-scaled wage
            want = self.price_food[n] * 7.5 * self.skill[p]
            from_t = min(self.treasury[n] * 0.10, want)
            self.treasury[n] -= from_t
            self.cash[p] += from_t
            earned = from_t
            if earned < want * 0.5 and self.bank_reserves[n] > 20.0:
                from_b = min(self.bank_reserves[n] * 0.02, want - earned)
                self.bank_reserves[n] -= from_b
                self.cash[p] += from_b
                earned += from_b
            self.food[p] += 2.0
            self.tools[p] += 0.6
            self.skill[p] = min(2.5, self.skill[p] + 0.04)
            msg = f"Worked hard: +{earned:.1f} cash, +2.0 food, +0.6 tools."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "buy_food":
            cost = float(self.price_food[n]) * 2.0
            if self.cash[p] < cost:
                return {"ok": False, "msg": f"Need {cost:.1f} cash to buy food."}
            self.cash[p] -= cost
            self.treasury[n] += cost  # Market clearing pool (treasury acts as public granary buffer)
            self.food[p] += 2.0
            msg = f"Bought 2 food for {cost:.1f}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "sell_tools":
            if self.tools[p] < 1.0:
                return {"ok": False, "msg": "No tools to sell."}
            rev = min(self.treasury[n] * 0.05, float(self.price_tools[n]))
            self.tools[p] -= 1.0
            self.treasury[n] -= rev
            self.cash[p] += rev
            msg = f"Sold 1 tool for {rev:.1f}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "deposit":
            amt = min(self.cash[p] * 0.5, float(params.get("amount", max(10.0, self.cash[p] * 0.4))))
            if amt < 1.0 or self.cash[p] < amt:
                return {"ok": False, "msg": "Not enough cash to deposit."}
            self.cash[p] -= amt
            self.bank_reserves[n] += amt
            self.deposits[p] += amt
            kind = "Mudarabah investment account" if cfg.finance == "islamic" else "interest savings account"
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
            amt = float(params.get("amount", max(40.0, self.price_food[n] * 8.0)))
            if cfg.finance == "islamic":
                # Musharakah partnership: requires matching 30% skin-in-the-game & caps total active equity
                max_eq = self.price_food[n] * 25.0
                if self.equity[p] >= max_eq:
                    return {"ok": False, "msg": "Already running a full-size Musharakah venture."}
                avail = min(amt, max_eq - self.equity[p], self.bank_reserves[n] * 0.06)
                if avail < 5.0:
                    return {"ok": False, "msg": "Bank pool has no spare reserves for partnership right now."}
                self.bank_reserves[n] -= avail
                self.cash[p] += avail
                self.equity[p] += avail
                msg = f"Started Musharakah partnership ({avail:.1f}, 0% interest, profit/loss shared)."
                self.player_log.append(msg)
                return {"ok": True, "msg": msg}
            else:
                # Fractional-reserve interest loan (creates deposit!)
                total_dep = float(np.sum(self.deposits[self._nation_mask(n)]))
                max_new = max(0.0, self.bank_reserves[n] / RESERVE_RATIO - total_dep)
                avail = min(amt, max_new * 0.25)
                if avail < 5.0:
                    return {"ok": False, "msg": "Bank at reserve limit; cannot issue new credit."}
                self.deposits[p] += avail
                self.debt[p] += avail
                self.bank_loans[n] += avail
                self.tools[p] += 1.5
                self.skill[p] = min(2.5, self.skill[p] + 0.05)
                msg = f"Took fractional-reserve loan of {avail:.1f} at {(self.policy_rate[n] + 0.025) * 100:.1f}% APR (+1.5 tools)."
                self.player_log.append(msg)
                return {"ok": True, "msg": msg}

        if action == "repay":
            if self.debt[p] > 0.5:
                pay = min(self.debt[p], self.deposits[p])
                if pay >= 0.5:
                    self.deposits[p] -= pay
                    self.debt[p] -= pay
                    self.bank_loans[n] = max(0.0, self.bank_loans[n] - pay)
                    msg = f"Repaid {pay:.1f} loan principal from deposits."
                    self.player_log.append(msg)
                    return {"ok": True, "msg": msg}
                pay_c = min(self.debt[p], self.cash[p])
                if pay_c >= 0.5:
                    self.cash[p] -= pay_c
                    self.bank_reserves[n] += pay_c
                    self.debt[p] -= pay_c
                    self.bank_loans[n] = max(0.0, self.bank_loans[n] - pay_c)
                    msg = f"Repaid {pay_c:.1f} loan principal in cash."
                    self.player_log.append(msg)
                    return {"ok": True, "msg": msg}
            return {"ok": False, "msg": "No debt to repay or insufficient funds."}

        if action == "charity":
            amt = min(self.cash[p] * 0.2, float(params.get("amount", max(15.0, self.price_food[n] * 3.0))))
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
            msg = f"Gave {amt:.1f} to {label}. Trust rose to {self.trust[p]:.2f}."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "speculate":
            if cfg.finance == "islamic":
                msg = f"Blocked: Speculation (Gharar/Maysir) is banned in {cfg.name}."
                self.player_log.append(msg)
                return {"ok": False, "msg": msg}
            stake = min(self.cash[p] * 0.3, 25.0)
            if stake < 2.0:
                return {"ok": False, "msg": "Not enough cash to speculate."}
            # Zero-sum bet against market liquidity pool (treasury)
            win = bool(self.rng.random() < 0.48)
            if win:
                gain = min(stake * 0.8, self.treasury[n] * 0.03)
                self.treasury[n] -= gain
                self.cash[p] += gain
                msg = f"Speculation paid off: +{gain:.1f} cash!"
            else:
                self.cash[p] -= stake * 0.5
                self.treasury[n] += stake * 0.5
                msg = f"Speculation lost -{stake * 0.5:.1f} cash."
            self.player_log.append(msg)
            return {"ok": True, "msg": msg}

        if action == "migrate":
            target = int(params.get("nation", (n + 1) % self.num_nations))
            if target == n or not (0 <= target < self.num_nations):
                return {"ok": False, "msg": "Choose another nation to migrate to."}
            # Convert/transfer citizen's cash across base money ledgers (1:1 commodity or FX-adjusted)
            carry = self.cash[p]
            self.base_money_ledger[n] -= carry
            # FX conversion: adjust cash amount to target currency and credit target ledger
            converted = carry * (self.fx_rate[n] / max(self.fx_rate[target], EPS))
            self.cash[p] = converted
            self.base_money_ledger[target] += converted
            # Close old local deposit into old nation's bank reserves before moving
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

    # ------------------------------------------------------------------
    # Monthly Tick Simulation (vectorised NumPy)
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

        # 1. Seeded symmetric world shocks (same shock hits all nations fairly!)
        shock_food_mult = 1.0
        shock_gold_mult = 1.0
        shock_panic = False
        r_shock = float(self.rng.random())
        if r_shock < 0.015:
            shock_food_mult = 0.65
            self._log_event("shock", "Regional drought hits harvests across all nations.")
        elif r_shock < 0.025:
            shock_gold_mult = 2.0
            self._log_event("shock", "Rich silver & gold veins discovered in the highlands.")
        elif r_shock < 0.033:
            shock_panic = True
            self._log_event("shock", "Global credit jitters spark a financial panic.")

        # 2. Per-nation production, market clearing, banking, and money law
        for n in range(N):
            cfg = self.configs[n]
            m = self._nation_mask(n)
            idx = np.flatnonzero(m)
            pop = idx.size
            if pop == 0:
                continue

            # Waqf public goods productivity bonus (Islamic nations with endowed Waqf)
            waqf_bonus = 1.0 + min(0.12, self.waqf_pool[n] / max(self.initial_base_money[n] * 2.0, 1.0))

            # Wartime mobilisation penalty
            in_war = bool(np.any(self.at_war[n]))
            war_prod_mult = 0.90 if in_war else 1.0

            # --- Production ---
            jobs_n = self.job[idx]
            skills_n = self.skill[idx] * self.health[idx] * waqf_bonus * war_prod_mult

            is_farmer = (jobs_n == JOB_FARMER)
            is_miner = (jobs_n == JOB_MINER)
            is_smith = (jobs_n == JOB_SMITH)
            is_merch = (jobs_n == JOB_MERCHANT)
            is_banker = (jobs_n == JOB_BANKER)

            tool_boost = 1.0 + 0.15 * np.minimum(self.tools[idx], 3.0)
            credit_boost = 1.0 + (0.14 if cfg.finance == 'interest' and not shock_panic and self.bank_loans[n] > 10.0 else (-0.06 if cfg.finance == 'interest' and shock_panic else 0.0))
            food_prod = np.where(is_farmer, 2.30 * skills_n * tool_boost * shock_food_mult * credit_boost, 0.0)
            tools_prod = np.where(is_smith, 1.85 * skills_n * credit_boost, 0.0)
            # Subsistence foraging floor for unemployed/destitute (prevents starvation death spiral)
            forage = np.where(jobs_n == JOB_UNEMPLOYED, 0.55, 0.0)

            self.food[idx] += food_prod + forage
            self.tools[idx] += tools_prod

            # --- Mining & Minting (Commodity money creation) ---
            if cfg.money == "commodity":
                # Miners mine gold/silver -> minted into coins (2% seigniorage to treasury)
                mined = np.where(is_miner, 0.25 * skills_n * shock_gold_mult, 0.0)
                total_mined = float(np.sum(mined))
                if total_mined > 0.0:
                    seigniorage = total_mined * 0.02
                    self.cash[idx] += mined * 0.98
                    self.treasury[n] += seigniorage
                    self.base_money_ledger[n] += total_mined
                    self.money_created_cum[n] += total_mined
            else:
                # Fiat nations: miners still mine industrial ore -> paid from treasury/market
                ore_pay = np.where(is_miner, 1.5 * self.price_food[n] * skills_n, 0.0)
                tot_ore = float(np.sum(ore_pay))
                avail = min(tot_ore, self.treasury[n] * 0.08)
                if tot_ore > EPS and avail > 0.0:
                    self.cash[idx] += ore_pay * (avail / tot_ore)
                    self.treasury[n] -= avail

            # --- Local Goods Market (Food & Tools) ---
            # Consumption need: 1.0 food per citizen per month
            need_food = np.maximum(0.0, 1.05 - self.food[idx])
            surplus_food = np.maximum(0.0, self.food[idx] - 1.5)
            total_demand_f = float(np.sum(need_food))
            total_supply_f = float(np.sum(surplus_food))

            # Damped log-price update (prevents cobweb oscillation!)
            m2_pc = (float(np.sum(self.cash[idx])) + float(np.sum(self.deposits[idx]))) / max(pop, 1)
            target_pf = 5.0 * max(0.35, m2_pc / INITIAL_CASH_PER_NPC)
            anchor_f = 0.08 * math.log(max(target_pf / max(self.price_food[n], EPS), 0.1))
            excess_f = (total_demand_f - total_supply_f) / (total_supply_f + pop * 0.35 + EPS)
            self.price_food[n] = float(
                np.clip(self.price_food[n] * math.exp(max(-0.08, min(0.08, 0.10 * excess_f + anchor_f))), 1.0, 500.0)
            )

            # Clear food market (zero-sum cash transfer between buyers and sellers!)
            traded_f = min(total_demand_f, total_supply_f)
            if traded_f > EPS:
                pf = self.price_food[n]
                # Buyers pay with cash first, then bank deposits (zero-sum transfer to sellers!)
                buy_share = need_food / (total_demand_f + EPS)
                desired_qty = buy_share * traded_f
                spending_power = self.cash[idx] + self.deposits[idx]
                affordable_qty = np.minimum(desired_qty, spending_power / (pf + EPS))
                actual_traded = float(np.sum(affordable_qty))
                if actual_traded > EPS:
                    cost = affordable_qty * pf
                    pay_cash = np.minimum(self.cash[idx], cost)
                    pay_dep = cost - pay_cash
                    self.cash[idx] -= pay_cash
                    self.deposits[idx] -= pay_dep
                    self.food[idx] += affordable_qty
                    sell_share = surplus_food / (total_supply_f + EPS)
                    self.food[idx] -= sell_share * actual_traded
                    tot_pc = float(np.sum(pay_cash))
                    tot_pd = float(np.sum(pay_dep))
                    # Merchants earn 10% trade facilitation fee on goods cleared (zero-sum!)
                    merch_idx = idx[is_merch]
                    if merch_idx.size > 0:
                        m_fee_c = tot_pc * 0.14
                        m_fee_d = tot_pd * 0.14
                        self.cash[merch_idx] += m_fee_c / merch_idx.size
                        self.deposits[merch_idx] += m_fee_d / merch_idx.size
                        tot_pc -= m_fee_c
                        tot_pd -= m_fee_d
                    self.cash[idx] += sell_share * tot_pc
                    self.deposits[idx] += sell_share * tot_pd
                    self.gdp_month[n] = actual_traded * pf
                else:
                    self.gdp_month[n] = 0.0
            else:
                self.gdp_month[n] = 0.0

            # Clear tools market (farmers/miners buy tools from smiths)
            need_t = np.where(self.tools[idx] < 2.0, 0.55, 0.28)
            surplus_t = np.maximum(0.0, self.tools[idx] - 1.0)
            dem_t = float(np.sum(need_t))
            sup_t = float(np.sum(surplus_t))
            target_pt = 12.0 * max(0.35, m2_pc / INITIAL_CASH_PER_NPC)
            anchor_t = 0.08 * math.log(max(target_pt / max(self.price_tools[n], EPS), 0.1))
            excess_t = (dem_t - sup_t) / (sup_t + pop * 0.15 + EPS)
            self.price_tools[n] = float(
                np.clip(self.price_tools[n] * math.exp(max(-0.08, min(0.08, 0.10 * excess_t + anchor_t))), 2.0, 1000.0)
            )
            traded_t = min(dem_t, sup_t)
            if traded_t > EPS:
                pt = self.price_tools[n]
                spend_t = (self.cash[idx] + self.deposits[idx]) * 0.5
                buy_q = np.minimum((need_t / (dem_t + EPS)) * traded_t, spend_t / (pt + EPS))
                act_t = float(np.sum(buy_q))
                if act_t > EPS:
                    cost_t = buy_q * pt
                    pc_t = np.minimum(self.cash[idx], cost_t)
                    pd_t = cost_t - pc_t
                    self.cash[idx] -= pc_t
                    self.deposits[idx] -= pd_t
                    self.tools[idx] += buy_q
                    sell_s = surplus_t / (sup_t + EPS)
                    self.tools[idx] -= sell_s * act_t
                    self.cash[idx] += sell_s * float(np.sum(pc_t))
                    self.deposits[idx] += sell_s * float(np.sum(pd_t))
                    self.gdp_month[n] += act_t * pt

            # Tool wear & food consumption
            self.tools[idx] = np.maximum(0.0, self.tools[idx] - 0.28)
            fed = self.food[idx] >= 0.85
            self.food[idx] = np.maximum(0.0, self.food[idx] - 0.95)
            # Perishable food spoilage above 3.0 units (prevents infinite granary deflation)
            excess_store = np.maximum(0.0, self.food[idx] - 3.0)
            self.food[idx] -= excess_store * 0.22
            self.health[idx] = np.clip(np.where(fed, self.health[idx] + 0.03, self.health[idx] - 0.06), 0.4, 1.0)

            # Bankers earn a modest service wage from bank reserves (zero-sum!)
            banker_idx = idx[is_banker]
            if banker_idx.size > 0 and self.bank_reserves[n] > 10.0:
                b_wage = min(self.bank_reserves[n] * 0.015, banker_idx.size * self.price_food[n] * 1.4)
                self.bank_reserves[n] -= b_wage
                self.cash[banker_idx] += b_wage / banker_idx.size

            # --- Banking & Finance Law Mechanics ---
            if cfg.finance == "islamic":
                self._step_islamic_finance(n, idx, shock_panic)
            else:
                self._step_interest_finance(n, idx, shock_panic)

            # --- Speculation (Interest nations only; banned in Islamic!) ---
            if cfg.finance == "interest":
                spec_mask = (idx != self.player_idx) & is_merch & (self.cash[idx] > self.price_food[n] * 6.0)
                if np.any(spec_mask):
                    # Zero-sum speculative redistribution among merchants (adds wealth dispersion & price noise)
                    spec_idx = idx[spec_mask]
                    if spec_idx.size >= 2:
                        bets = self.cash[spec_idx] * 0.06
                        weights = self.rng.exponential(1.0, size=spec_idx.size)
                        weights /= float(np.sum(weights))
                        pool = float(np.sum(bets))
                        self.cash[spec_idx] = self.cash[spec_idx] - bets + weights * pool
                        # Slight price volatility from speculation
                        self.price_food[n] = float(np.clip(self.price_food[n] * (1.0 + self.rng.normal(0.0, 0.015)), 1.0, 200.0))

            # --- Monthly Welfare / Zakat Aid to poorest citizens ---
            poor_thresh = self.price_food[n] * (8.0 if cfg.finance == "islamic" else 4.0)
            poor_mask = (self.cash[idx] + self.deposits[idx] < poor_thresh) | (self.food[idx] < 0.6)
            poor_idx = idx[poor_mask]
            if poor_idx.size > 0 and self.welfare_pool[n] > 1.0:
                share = 0.55 if cfg.finance == "islamic" else 0.35
                payout = min(self.welfare_pool[n] * share, poor_idx.size * self.price_food[n] * 2.5)
                self.welfare_pool[n] -= payout
                self.cash[poor_idx] += payout / poor_idx.size

            # --- Job Switching (prices & wages guide labour allocation) ---
            if self.tick % 3 == 0:
                self._rebalance_jobs(n, idx)

            # Track GDP & CPI
            self.gdp_year_acc[n] += self.gdp_month[n]
            self.cpi[n] = (0.7 * (self.price_food[n] / 5.0)) + (0.3 * (self.price_tools[n] / 12.0))

        # 3. Inter-nation Merchant Trade & FX Rates
        if N > 1:
            self._step_international_trade()

        # 4. Wartime monthly battles & weariness
        if self.wars_enabled:
            self._step_wars()

        # 5. Yearly Settlement (every 12 ticks: Zakat / Tax, Central Bank fiat issuance, Ageing, Diplomacy)
        if is_year_end:
            self._step_yearly_settlement()
            self._record_history()

        # Update LOD pixel positions (gentle town wander for non-player NPCs)
        dx = self.rng.uniform(-0.35, 0.35, size=self.n_agents)
        dy = self.rng.uniform(-0.35, 0.35, size=self.n_agents)
        dx[self.player_idx] = 0.0
        dy[self.player_idx] = 0.0
        self.pos_x = np.clip(self.pos_x + dx, 1.5, 18.5)
        self.pos_y = np.clip(self.pos_y + dy, 1.5, 12.5)

    def _step_islamic_finance(self, n: int, idx: np.ndarray, shock_panic: bool) -> None:
        """Full-reserve Mudarabah/Musharakah profit-and-loss sharing; 0% riba."""
        # Savers with excess cash deposit into Mudarabah investment pool (100% reserve)
        rich = self.cash[idx] > self.price_food[n] * 14.0
        if np.any(rich):
            r_idx = idx[rich]
            dep = (self.cash[r_idx] - self.price_food[n] * 14.0) * 0.12
            self.cash[r_idx] -= dep
            self.deposits[r_idx] += dep
            self.bank_reserves[n] += float(np.sum(dep))

        # Bank funds real ventures (Musharakah) strictly from available reserves (NO money creation!)
        entrepreneurs = (self.job[idx] == JOB_SMITH) | (self.job[idx] == JOB_MERCHANT)
        e_idx = idx[entrepreneurs]
        if e_idx.size > 0 and self.bank_reserves[n] > self.initial_base_money[n] * 0.12:
            # Fund real ventures up to 10% of spare reserves
            spare = (self.bank_reserves[n] - self.initial_base_money[n] * 0.12) * 0.15
            if spare > 1.0:
                per_e = spare / e_idx.size
                self.bank_reserves[n] -= spare
                self.cash[e_idx] += per_e
                self.equity[e_idx] += per_e

        # Venture profit/loss settlement (real return depends on economy & shocks)
        has_eq = self.equity[idx] > 1.0
        if np.any(has_eq):
            eq_idx = idx[has_eq]
            if shock_panic:
                # Loss-sharing: financier shares the loss! Entrepreneur is NOT crushed by debt!
                loss = self.equity[eq_idx] * 0.05
                self.equity[eq_idx] -= loss
                # Reduce investor deposit claims proportionally (real asset value fell)
                tot_dep = float(np.sum(self.deposits[idx]))
                if tot_dep > EPS:
                    trim = min(float(np.sum(loss)), tot_dep * 0.06)
                    self.deposits[idx] -= self.deposits[idx] * (trim / tot_dep)
            else:
                # Profitable venture: entrepreneur pays 40% profit share back to bank reserves -> depositors
                profit_share = np.minimum(self.cash[eq_idx] * 0.08, self.equity[eq_idx] * 0.025)
                self.equity[eq_idx] *= 0.985
                tot_p = float(np.sum(profit_share))
                if tot_p > EPS:
                    self.cash[eq_idx] -= profit_share
                    self.bank_reserves[n] += tot_p
                    tot_dep = float(np.sum(self.deposits[idx]))
                    if tot_dep > EPS:
                        # Credit depositors' investment accounts with actual realised profit
                        self.deposits[idx] += (self.deposits[idx] / tot_dep) * tot_p

        # Withdrawals when citizens are low on cash (capped by actual reserves)
        need_c = (self.cash[idx] < self.price_food[n] * 3.0) & (self.deposits[idx] > 1.0)
        if np.any(need_c):
            w_idx = idx[need_c]
            want = np.minimum(self.deposits[w_idx], self.price_food[n] * 3.0 - self.cash[w_idx])
            tot_w = float(np.sum(want))
            if tot_w > EPS and self.bank_reserves[n] > 0.0:
                scale = min(1.0, (self.bank_reserves[n] * 0.8) / tot_w)
                paid = want * scale
                self.deposits[w_idx] -= paid
                self.bank_reserves[n] -= float(np.sum(paid))
                self.cash[w_idx] += paid

    def _step_interest_finance(self, n: int, idx: np.ndarray, shock_panic: bool) -> None:
        """Modern fractional-reserve banking: loans create deposits, interest compounds."""
        # 1. Savers deposit excess cash
        rich = self.cash[idx] > self.price_food[n] * 12.0
        if np.any(rich):
            r_idx = idx[rich]
            dep = (self.cash[r_idx] - self.price_food[n] * 12.0) * 0.14
            self.cash[r_idx] -= dep
            self.deposits[r_idx] += dep
            self.bank_reserves[n] += float(np.sum(dep))

        # 2. Fractional-reserve lending (creates new bank deposits up to 1/RESERVE_RATIO!)
        tot_dep = float(np.sum(self.deposits[idx]))
        max_deposits = self.bank_reserves[n] / RESERVE_RATIO
        credit_headroom = max(0.0, (max_deposits - tot_dep) * (0.04 if shock_panic else 0.12))
        borrowers = (idx != self.player_idx) & (self.cash[idx] < self.price_food[n] * 3.5) & (self.debt[idx] < self.price_food[n] * 12.0)
        b_idx = idx[borrowers]
        if credit_headroom > 2.0 and b_idx.size > 0:
            per_b = min(self.price_food[n] * 3.0, credit_headroom / b_idx.size)
            self.deposits[b_idx] += per_b
            self.debt[b_idx] += per_b
            self.bank_loans[n] += per_b * b_idx.size

        # 3. Monthly deposit interest (fixed rate paid to depositors) & loan interest (compounding!)
        r_month_loan = (self.policy_rate[n] + 0.025) / 12.0
        r_month_dep = (self.policy_rate[n] * 0.55) / 12.0

        # Depositors earn fixed interest (increases deposit claims)
        dep_int = self.deposits[idx] * r_month_dep
        # Cap deposit interest if bank has thin reserves
        if float(np.sum(self.deposits[idx])) + float(np.sum(dep_int)) < max_deposits * 1.15:
            self.deposits[idx] += dep_int

        # Borrowers owe monthly interest + principal repayment
        has_debt = self.debt[idx] > 0.5
        if np.any(has_debt):
            d_idx = idx[has_debt]
            interest_due = self.debt[d_idx] * r_month_loan
            principal_due = self.debt[d_idx] * 0.03
            total_due = interest_due + principal_due

            # Pay from deposits first, then cash
            from_dep = np.minimum(self.deposits[d_idx], total_due)
            self.deposits[d_idx] -= from_dep
            rem = total_due - from_dep

            from_cash = np.minimum(self.cash[d_idx] * 0.5, rem)
            self.cash[d_idx] -= from_cash
            self.bank_reserves[n] += float(np.sum(from_cash))
            paid_total = from_dep + from_cash

            # Principal repaid destroys loan book; unpaid interest COMPOUNDS onto debt!
            paid_principal = np.maximum(0.0, paid_total - interest_due)
            unpaid_interest = np.maximum(0.0, interest_due - paid_total)
            self.debt[d_idx] = np.maximum(0.0, self.debt[d_idx] - paid_principal + unpaid_interest)
            self.bank_loans[n] = max(0.0, float(np.sum(self.debt[idx])))

            # Defaults: penalty & collateral (tools) seizure on extreme debt during shock
            defaulting = (unpaid_interest > 0.5) & (self.debt[d_idx] > self.price_food[n] * 22.0)
            if np.any(defaulting):
                def_idx = d_idx[defaulting]
                self.defaults_cum[n] += int(def_idx.size)
                # Seize tools & write off 35% of uncollectible debt (orderly recapitalisation guard)
                self.tools[def_idx] *= 0.5
                self.debt[def_idx] *= 0.65
                self.trust[def_idx] = np.maximum(0.1, self.trust[def_idx] - 0.1)
                self.bank_loans[n] = max(0.0, float(np.sum(self.debt[idx])))

        # 4. Withdrawals to cash (bounded by bank reserves)
        need_c = (self.cash[idx] < self.price_food[n] * 3.0) & (self.deposits[idx] > 1.0)
        if np.any(need_c):
            w_idx = idx[need_c]
            want = np.minimum(self.deposits[w_idx], self.price_food[n] * 3.0 - self.cash[w_idx])
            tot_w = float(np.sum(want))
            if tot_w > EPS and self.bank_reserves[n] > 0.0:
                # Bank panic tightens liquidity
                liq_frac = 0.35 if shock_panic else 0.75
                scale = min(1.0, (self.bank_reserves[n] * liq_frac) / tot_w)
                paid = want * scale
                self.deposits[w_idx] -= paid
                self.bank_reserves[n] -= float(np.sum(paid))
                self.cash[w_idx] += paid

    def _rebalance_jobs(self, n: int, idx: np.ndarray) -> None:
        """Keep economy balanced: if food is expensive, unemployed/excess workers become farmers."""
        non_player = idx[idx != self.player_idx]
        if non_player.size == 0:
            return
        jobs = self.job[non_player]
        # Unemployed seek work in highest-need sector
        unemp = non_player[jobs == JOB_UNEMPLOYED]
        if unemp.size > 0:
            target_job = JOB_FARMER if self.price_food[n] > 6.5 else JOB_SMITH
            switch = unemp[: max(1, unemp.size // 2)]
            self.job[switch] = target_job
        # Ensure minimum 30% farmers so no nation starves itself
        n_farm = int(np.sum(self.job[idx] == JOB_FARMER))
        if n_farm < max(2, int(idx.size * 0.30)):
            cands = non_player[(self.job[non_player] != JOB_FARMER) & (self.job[non_player] != JOB_SOLDIER)]
            if cands.size > 0:
                self.job[cands[: max(1, int(idx.size * 0.05))]] = JOB_FARMER

    def _step_international_trade(self) -> None:
        """Merchants arbitrage food/tool price differences across nations; FX adjusts."""
        N = self.num_nations
        for i in range(N):
            for j in range(i + 1, N):
                if self.at_war[i, j]:
                    continue
                tariff = 0.02 if self.trade_pact[i, j] else 0.08
                # Compare food prices in common FX terms
                pi = self.price_food[i] * self.fx_rate[i]
                pj = self.price_food[j] * self.fx_rate[j]
                if abs(pi - pj) / max(pi, pj, EPS) < (tariff + 0.05):
                    continue
                exporter, importer = (i, j) if pi < pj else (j, i)
                exp_idx = np.flatnonzero(self.nation == exporter)
                imp_idx = np.flatnonzero(self.nation == importer)
                exp_surplus = np.maximum(0.0, self.food[exp_idx] - 2.5)
                tot_surp = float(np.sum(exp_surplus))
                if tot_surp < 2.0:
                    continue
                qty = min(tot_surp * 0.2, float(imp_idx.size) * 0.25)
                val_imp = qty * self.price_food[importer] * (1.0 - tariff)
                # Importer treasury buys food for its citizens; exporter treasury receives payment
                pay_imp = min(val_imp, self.treasury[importer] * 0.04)
                if pay_imp < 1.0:
                    continue
                actual_qty = qty * (pay_imp / (val_imp + EPS))
                # Move food
                self.food[exp_idx] -= (exp_surplus / (tot_surp + EPS)) * actual_qty
                self.food[imp_idx] += actual_qty / imp_idx.size

                # Money settlement:
                if self.configs[exporter].money == "commodity" and self.configs[importer].money == "commodity":
                    # Gold/silver physically flows from importer to exporter!
                    self.treasury[importer] -= pay_imp
                    self.base_money_ledger[importer] -= pay_imp
                    self.treasury[exporter] += pay_imp
                    self.base_money_ledger[exporter] += pay_imp
                else:
                    # FX market adjusts: importer currency weakens, exporter strengthens slightly
                    # Local treasuries settle internally via money changers (base money stays in each nation)
                    self.fx_rate[importer] = float(np.clip(self.fx_rate[importer] * 0.997, 0.2, 5.0))
                    self.fx_rate[exporter] = float(np.clip(self.fx_rate[exporter] * 1.003, 0.2, 5.0))
                # Trade improves bilateral relations
                self.relations[i, j] = min(100.0, self.relations[i, j] + 0.4)
                self.relations[j, i] = self.relations[i, j]

    def _step_wars(self) -> None:
        """Resolve ongoing wars: war financing, battles, weariness & peace treaties."""
        N = self.num_nations
        for i in range(N):
            for j in range(i + 1, N):
                if not self.at_war[i, j]:
                    continue
                self.war_weariness[i, j] += 1.0
                self.war_weariness[j, i] += 1.0

                # War financing per side
                strength = [0.0, 0.0]
                for side_k, n in enumerate((i, j)):
                    cfg = self.configs[n]
                    idx = np.flatnonzero(self.nation == n)
                    spend = min(self.treasury[n] * 0.08, idx.size * self.price_food[n] * 0.6)
                    if spend > 0.0:
                        # Pay soldiers/citizens from treasury (zero-sum base money!)
                        self.treasury[n] -= spend
                        self.cash[idx] += spend / idx.size
                    if cfg.finance == "interest":
                        # Interest nation also issues war debt (and prints fiat if fiat currency)
                        bond = idx.size * self.price_food[n] * 0.25
                        self.war_debt[n] += bond
                        if cfg.money == "fiat":
                            self.treasury[n] += bond
                            self.base_money_ledger[n] += bond
                            self.money_created_cum[n] += bond
                        strength[side_k] = spend + bond * 0.5
                    else:
                        # Islamic nation raises voluntary war gifts/Qard Hasan (no fiat printing unless fiat)
                        gifts = np.minimum(self.cash[idx] * 0.02, self.price_food[n] * 0.4)
                        tot_g = float(np.sum(gifts))
                        self.cash[idx] -= gifts
                        self.treasury[n] += tot_g
                        strength[side_k] = spend + tot_g * 0.9

                # Battle & minor casualties (non-graphic count; pop stays bounded)
                if self.rng.random() < 0.35:
                    loser = i if (strength[0] * self.rng.uniform(0.8, 1.2) < strength[1] * self.rng.uniform(0.8, 1.2)) else j
                    self.casualties_cum[loser] += 1

                # Peace treaty when war weariness is high (>= 14 months) or treasury low
                if (
                    self.war_weariness[i, j] >= 14.0
                    or self.treasury[i] < self.initial_base_money[i] * 0.04
                    or self.treasury[j] < self.initial_base_money[j] * 0.04
                ):
                    self.at_war[i, j] = False
                    self.at_war[j, i] = False
                    self.war_weariness[i, j] = 0.0
                    self.war_weariness[j, i] = 0.0
                    self.relations[i, j] = max(-20.0, self.relations[i, j] + 25.0)
                    self.relations[j, i] = self.relations[i, j]
                    self._log_event(
                        "peace",
                        f"Peace treaty signed between {self.configs[i].name} and {self.configs[j].name}.",
                    )

    def _step_yearly_settlement(self) -> None:
        """Yearly Zakat / Tax, Waqf yield, Central Bank policy/fiat issuance, Ageing, Diplomacy."""
        N = self.num_nations
        for n in range(N):
            cfg = self.configs[n]
            idx = np.flatnonzero(self.nation == n)
            if idx.size == 0:
                continue

            # --- Inflation & Central Bank / Fiat Money Law ---
            self.inflation_yoy[n] = (self.cpi[n] - self.prev_cpi[n]) / max(self.prev_cpi[n], EPS)
            self.prev_cpi[n] = self.cpi[n]

            if cfg.finance == "interest":
                # Taylor rule: raise rate if inflation > 2%, cut if deflation
                target_r = 0.03 + 1.4 * (self.inflation_yoy[n] - 0.02)
                self.policy_rate[n] = float(np.clip(0.5 * self.policy_rate[n] + 0.5 * target_r, 0.005, 0.18))
            else:
                self.policy_rate[n] = 0.0

            if cfg.money == "fiat":
                # Annual fiat issuance (~2.5% base money growth, spent via treasury into economy)
                issue = self.base_money_ledger[n] * 0.018
                self.treasury[n] += issue
                self.base_money_ledger[n] += issue
                self.money_created_cum[n] += issue
                # Slight FX drift toward purchasing power parity
                self.fx_rate[n] = float(np.clip(1.0 / max(self.cpi[n], 0.25), 0.2, 5.0))
            else:
                self.fx_rate[n] = float(np.clip(1.0 / max(self.cpi[n], 0.25), 0.25, 5.0))

            # --- Yearly Redistribution: Zakat + Waqf (Islamic) vs Progressive Tax + Welfare (Interest) ---
            if cfg.finance == "islamic":
                # Zakat: 2.5% of wealth (cash + deposits) above nisab -> welfare_pool (direct to poor)
                nisab = (NISAB_BASE * 0.5) * self.cpi[n]
                wealth_liq = self.cash[idx] + self.deposits[idx] + self.equity[idx]
                above = wealth_liq > nisab
                if np.any(above):
                    a_idx = idx[above]
                    zakat_due = (wealth_liq[above] - nisab) * 0.025
                    # Pay from cash first, then deposits (backed 100% by bank reserves)
                    from_c = np.minimum(self.cash[a_idx], zakat_due)
                    self.cash[a_idx] -= from_c
                    rem = zakat_due - from_c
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

                # Voluntary Waqf / Sadaqah from wealthiest high-trust citizens
                top = (self.cash[idx] > nisab * 3.0) & (self.trust[idx] > 0.55)
                if np.any(top):
                    t_idx = idx[top]
                    gift = self.cash[t_idx] * 0.015
                    self.cash[t_idx] -= gift
                    self.waqf_pool[n] += float(np.sum(gift))
                    self.charity_given[t_idx] += gift
                    self.trust[t_idx] = np.minimum(1.0, self.trust[t_idx] + 0.02)

                # Waqf distributes 5% of pool as public clinic/school stipend to poorest
                if self.waqf_pool[n] > 5.0:
                    waqf_aid = self.waqf_pool[n] * 0.05
                    self.waqf_pool[n] -= waqf_aid
                    self.welfare_pool[n] += waqf_aid
            else:
                # Interest nation: flat/progressive income-proxy cash tax -> treasury & welfare
                median_c = float(np.median(self.cash[idx]))
                tax_rate = np.where(self.cash[idx] > median_c * 2.0, 0.04, 0.015)
                tax = self.cash[idx] * tax_rate
                tot_tax = float(np.sum(tax))
                self.cash[idx] -= tax
                # 55% to treasury (services + war bond interest), 45% to welfare
                self.treasury[n] += tot_tax * 0.55
                self.welfare_pool[n] += tot_tax * 0.45

                # Service war debt interest from treasury
                if self.war_debt[n] > 1.0:
                    svc = min(self.treasury[n] * 0.25, self.war_debt[n] * self.policy_rate[n])
                    self.treasury[n] -= svc
                    # Bondholders are top depositors (wealthy savers!)
                    tot_dep = float(np.sum(self.deposits[idx]))
                    if tot_dep > EPS:
                        self.cash[idx] += (self.deposits[idx] / tot_dep) * svc
                    else:
                        self.cash[idx] += svc / idx.size

            # --- Generational Ageing & Inheritance (prevents wealth freezing in immortal agents) ---
            self.age[idx] += 1.0
            retiring = idx[self.age[idx] >= 75.0]
            if retiring.size > 0:
                for r_i in retiring:
                    self.age[r_i] = 20.0
                    self.generation[r_i] += 1
                    self.health[r_i] = 1.0
                    # Inheritance split: 70% stays with heir, 30% goes to community (heirs/siblings)
                    if self.cash[r_i] > 20.0:
                        split = self.cash[r_i] * 0.30
                        self.cash[r_i] -= split
                        # Distribute to 3 random citizens in same nation (siblings/heirs)
                        heirs = self.rng.choice(idx, size=min(3, idx.size), replace=False)
                        self.cash[heirs] += split / heirs.size
                    if r_i == self.player_idx:
                        msg = f"Generation {int(self.generation[r_i])}: Your heir inherits the household!"
                        self.player_log.append(msg)
                        self._log_event("heir", msg)

            self.gdp_last_year[n] = self.gdp_year_acc[n]
            self.gdp_year_acc[n] = 0.0

        # --- Yearly Diplomacy, Alliances & War Declarations ---
        if N > 1:
            self._step_yearly_diplomacy()

    def _step_yearly_diplomacy(self) -> None:
        N = self.num_nations
        for i in range(N):
            for j in range(i + 1, N):
                if self.at_war[i, j]:
                    continue
                both_islamic = (self.configs[i].finance == "islamic" and self.configs[j].finance == "islamic")

                # Tension rises from inflation/inequality stress; falls with trade & mediation
                stress = 0.5 * (abs(self.inflation_yoy[i]) + abs(self.inflation_yoy[j]))
                drift = self.rng.normal(1.5 if both_islamic else -0.5, 4.0) - stress * 12.0
                self.relations[i, j] = float(np.clip(self.relations[i, j] + drift, -100.0, 100.0))
                self.relations[j, i] = self.relations[i, j]

                rel = self.relations[i, j]
                # Trade pact at rel >= 30
                if rel >= 30.0 and not self.trade_pact[i, j]:
                    self.trade_pact[i, j] = self.trade_pact[j, i] = True
                    self._log_event("pact", f"Trade pact signed: {self.configs[i].name} & {self.configs[j].name}.")
                elif rel < 5.0 and self.trade_pact[i, j]:
                    self.trade_pact[i, j] = self.trade_pact[j, i] = False

                # Defence pact at rel >= 55
                if rel >= 55.0 and not self.defence_pact[i, j]:
                    self.defence_pact[i, j] = self.defence_pact[j, i] = True
                    self._log_event("pact", f"Defence alliance formed: {self.configs[i].name} & {self.configs[j].name}.")
                elif rel < 20.0 and self.defence_pact[i, j]:
                    self.defence_pact[i, j] = self.defence_pact[j, i] = False

                # War declaration (if wars_enabled and relations very low)
                if self.wars_enabled and rel < -30.0:
                    # Two Islamic-finance nations strongly prefer mediation (10x lower war chance!)
                    base_p = 0.012 if both_islamic else 0.14
                    if self.rng.random() < base_p:
                        self.at_war[i, j] = self.at_war[j, i] = True
                        self.trade_pact[i, j] = self.trade_pact[j, i] = False
                        self.defence_pact[i, j] = self.defence_pact[j, i] = False
                        self.wars_fought[i] += 1
                        self.wars_fought[j] += 1
                        self._log_event(
                            "war",
                            f"War declared between {self.configs[i].name} and {self.configs[j].name}!",
                        )
                    elif both_islamic and self.rng.random() < 0.4:
                        self.relations[i, j] = self.relations[j, i] = min(100.0, rel + 15.0)
                        self._log_event(
                            "mediation",
                            f"{self.configs[i].name} & {self.configs[j].name} mediated their border dispute peacefully.",
                        )

    # ------------------------------------------------------------------
    # Metrics & Serialization
    # ------------------------------------------------------------------
    def nation_metrics(self, n: int) -> Dict[str, Any]:
        cfg = self.configs[n]
        idx = np.flatnonzero(self.nation == n)
        net_wealth = np.maximum(0.0, self.cash[idx] + self.deposits[idx] + self.equity[idx] - self.debt[idx])
        gini = compute_gini(net_wealth)
        poverty_line = self.price_food[n] * 6.0
        poverty_rate = float(np.mean(net_wealth < poverty_line)) if idx.size > 0 else 0.0
        base_m = self.nation_base_money_actual(n)
        broad_m2 = float(np.sum(self.cash[idx]) + np.sum(self.deposits[idx]))
        total_debt = float(np.sum(self.debt[idx]) + self.war_debt[n])
        gdp_pc = (self.gdp_last_year[n] if self.tick >= 12 else self.gdp_month[n] * 12.0) / max(idx.size, 1)
        real_gdp_pc = gdp_pc / max(self.cpi[n], EPS)

        allies = [self.configs[j].name for j in range(self.num_nations) if j != n and (self.trade_pact[n, j] or self.defence_pact[n, j])]
        enemies = [self.configs[j].name for j in range(self.num_nations) if j != n and self.at_war[n, j]]

        return {
            "id": n,
            "name": cfg.name,
            "finance": cfg.finance,
            "money": cfg.money,
            "color": cfg.color,
            "banner": cfg.banner,
            "pop": int(idx.size),
            "gini": round(gini, 4),
            "gdp_real_pc": round(real_gdp_pc, 2),
            "gdp_nominal": round(float(self.gdp_last_year[n] if self.tick >= 12 else self.gdp_month[n] * 12.0), 1),
            "cpi": round(float(self.cpi[n]), 3),
            "inflation_pct": round(float(self.inflation_yoy[n] * 100.0), 2),
            "base_money": round(base_m, 1),
            "broad_money_m2": round(broad_m2, 1),
            "bank_reserves": round(float(self.bank_reserves[n]), 1),
            "total_debt": round(total_debt, 1),
            "war_debt": round(float(self.war_debt[n]), 1),
            "poverty_pct": round(poverty_rate * 100.0, 1),
            "policy_rate_pct": round(float(self.policy_rate[n] * 100.0), 2),
            "fx_rate": round(float(self.fx_rate[n]), 3),
            "price_food": round(float(self.price_food[n]), 2),
            "price_tools": round(float(self.price_tools[n]), 2),
            "treasury": round(float(self.treasury[n]), 1),
            "welfare_pool": round(float(self.welfare_pool[n]), 1),
            "waqf_pool": round(float(self.waqf_pool[n]), 1),
            "defaults": int(self.defaults_cum[n]),
            "wars_fought": int(self.wars_fought[n]),
            "casualties": int(self.casualties_cum[n]),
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
                    "inflation_pct": m["inflation_pct"],
                    "broad_money_m2": m["broad_money_m2"],
                    "total_debt": m["total_debt"],
                    "poverty_pct": m["poverty_pct"],
                }
                for m in (self.nation_metrics(i) for i in range(self.num_nations))
            ],
        })

    def pareto_citizens(self, limit: int = 80) -> List[Dict[str, Any]]:
        """Sample citizens (always including player) for end-of-run Pareto scatter (Net Wealth vs Trust/Community)."""
        net_w = np.maximum(0.0, self.cash + self.deposits + self.equity - self.debt)
        step = max(1, self.n_agents // limit)
        sample = list(range(0, self.n_agents, step))[:limit]
        if self.player_idx not in sample:
            sample[0] = self.player_idx
        out = []
        for i in sample:
            ni = int(self.nation[i])
            out.append({
                "id": int(i),
                "is_player": i == self.player_idx,
                "nation": ni,
                "nation_name": self.configs[ni].name,
                "color": self.configs[ni].color,
                "wealth": round(float(net_w[i]), 1),
                "community": round(float(self.charity_given[i] + self.trust[i] * 50.0), 1),
            })
        return out

    def get_state(self, view_nation: Optional[int] = None) -> Dict[str, Any]:
        p = self.player_idx
        pn = int(self.nation[p])
        vn = pn if view_nation is None else int(max(0, min(self.num_nations - 1, view_nation)))
        v_idx = np.flatnonzero(self.nation == vn)
        # Level-of-detail: show up to 40 local citizens on the pixel-art town map
        lod = v_idx[:40].tolist()
        if vn == pn and p not in lod:
            lod = [p] + lod[:39]

        npcs = []
        for i in lod:
            npcs.append({
                "id": int(i),
                "is_player": i == p,
                "job": JOB_NAMES[int(self.job[i])],
                "x": round(float(self.pos_x[i]), 2),
                "y": round(float(self.pos_y[i]), 2),
                "cash": round(float(self.cash[i]), 1),
                "health": round(float(self.health[i]), 2),
                "age": int(self.age[i]),
            })

        p_net = max(0.0, float(self.cash[p] + self.deposits[p] + self.equity[p] - self.debt[p]))
        return {
            "tick": self.tick,
            "total_ticks": self.total_ticks,
            "year": self.tick // 12,
            "month": (self.tick % 12) + 1,
            "finished": self.tick >= self.total_ticks,
            "seed": self.seed,
            "wars_enabled": self.wars_enabled,
            "n_agents": self.n_agents,
            "view_nation": vn,
            "nations": [self.nation_metrics(i) for i in range(self.num_nations)],
            "player": {
                "nation": pn,
                "nation_name": self.configs[pn].name,
                "finance": self.configs[pn].finance,
                "money": self.configs[pn].money,
                "job": JOB_NAMES[int(self.job[p])],
                "age": int(self.age[p]),
                "generation": int(self.generation[p]),
                "cash": round(float(self.cash[p]), 1),
                "deposits": round(float(self.deposits[p]), 1),
                "equity": round(float(self.equity[p]), 1),
                "debt": round(float(self.debt[p]), 1),
                "net_wealth": round(p_net, 1),
                "food": round(float(self.food[p]), 1),
                "tools": round(float(self.tools[p]), 1),
                "trust": round(float(self.trust[p]), 2),
                "charity_given": round(float(self.charity_given[p]), 1),
                "x": round(float(self.pos_x[p]), 2),
                "y": round(float(self.pos_y[p]), 2),
                "log": self.player_log[-6:],
            },
            "npcs": npcs,
            "events": self.events[-12:],
            "history": self.history,
            "pareto": self.pareto_citizens() if self.tick >= 12 else [],
        }


def run_multi_seed_experiment(
    seeds: List[int] = [1, 2, 3, 4, 5],
    npc_per_nation: int = 50,
    wars_enabled: bool = True,
    preset: str = "four_corners",
) -> Dict[str, Any]:
    """Run identical 100-year headless simulations across multiple seeds and average results."""
    per_seed = []
    for s in seeds:
        sim = BalancedNationSim(npc_per_nation=npc_per_nation, seed=s, wars_enabled=wars_enabled, preset=preset)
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
        })
    return {"seeds": seeds, "npc_per_nation": npc_per_nation, "wars_enabled": wars_enabled, "nations": summary}
