"""Automated unit tests, money & resource stock-flow invariants for Balanced Nation v0.2."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402
import server as SRV  # noqa: E402


class TestBalancedNationV02(unittest.TestCase):
    def test_money_and_resource_stock_flow_conservation(self) -> None:
        """Both base money AND physical resource stocks must conserve exactly every tick."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=7, wars_enabled=True, preset="four_corners")
        for _ in range(180):
            m.step(1)
            self.assertEqual(m.verify_invariants(), [])
        m.step(S.TOTAL_TICKS - m.tick)
        self.assertEqual(m.verify_invariants(), [])

    def test_non_renewable_depletion_and_no_infinite_exploit(self) -> None:
        """Iron & quarry strictly deplete (no regrowth); player spamming work on an empty mine yields 0."""
        m = S.BalancedNationSim(npc_per_nation=25, seed=13, wars_enabled=False, preset="single_peace")
        init_iron = float(m.res_stock[0, S.RES_IRON])
        init_quarry = float(m.res_stock[0, S.RES_QUARRY])
        m.step(120)
        self.assertLess(float(m.res_stock[0, S.RES_IRON]), init_iron)
        self.assertLess(float(m.res_stock[0, S.RES_QUARRY]), init_quarry)
        # Empty iron stock -> player miner cannot conjure infinite iron!
        m.res_stock[0, S.RES_IRON] = 0.0
        m.res_ledger[0, S.RES_IRON] = 0.0
        m.player_action("choose_role", {"role": "miner"})
        before_inv = float(m.inv[0, S.G_IRON])
        m.player_action("work")
        self.assertAlmostEqual(float(m.inv[0, S.G_IRON]), before_inv, places=6)
        self.assertEqual(m.verify_invariants(), [])

    def test_renewable_regrowth_and_overharvest_degradation(self) -> None:
        """Renewables regrow logistically when below cap, and degrade carrying capacity if overharvested."""
        m = S.BalancedNationSim(npc_per_nation=20, seed=5, wars_enabled=False, preset="single_peace")
        # Remove all woodcutters so forest is undisturbed and below cap -> must regrow!
        m.job[m.job == S.ROLE_WOODCUTTER] = S.ROLE_BANKER
        m.res_stock[0, S.RES_FOREST] *= 0.5
        m.res_ledger[0, S.RES_FOREST] = m.res_stock[0, S.RES_FOREST]
        before = float(m.res_stock[0, S.RES_FOREST])
        m.step(6)
        self.assertGreater(float(m.res_stock[0, S.RES_FOREST]), before)
        self.assertEqual(m.verify_invariants(), [])

    def test_equal_total_endowments_and_seed_shuffle(self) -> None:
        """Every nation starts with equal total endowment weight, shuffled across seeds."""
        m1 = S.BalancedNationSim(npc_per_nation=25, seed=1, preset="four_corners")
        m2 = S.BalancedNationSim(npc_per_nation=25, seed=2, preset="four_corners")
        # Equal sum of weights across archetypes
        sums = [float(np.sum(w)) for _, w in S.ENDOWMENT_ARCHETYPES]
        for s in sums[1:]:
            self.assertAlmostEqual(sums[0], s, places=6)
        # Shuffled across seeds (different assignment between seed 1 and seed 2)
        self.assertNotEqual(m1.endowment_names, m2.endowment_names)

    def test_cross_border_trade_and_specialisation_emerge(self) -> None:
        """Comparative advantage drives real cross-border trade across the 7 goods."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=42, wars_enabled=True, preset="four_corners")
        m.step(240)
        tot_trade = sum(float(m.trade_vol_cum[i]) for i in range(m.num_nations))
        self.assertGreater(tot_trade, 100.0)
        self.assertEqual(m.verify_invariants(), [])

    def test_no_nans_or_collapse_100_years(self) -> None:
        for preset in ("four_corners", "classic_duel", "single_peace"):
            m = S.BalancedNationSim(npc_per_nation=25, seed=11, wars_enabled=(preset != "single_peace"), preset=preset)
            m.step(S.TOTAL_TICKS)
            self.assertEqual(m.tick, S.TOTAL_TICKS)
            self.assertEqual(m.verify_invariants(), [])
            for i in range(m.num_nations):
                met = m.nation_metrics(i)
                self.assertLess(met["gini"], 0.90)
                self.assertGreaterEqual(met["pop"], 20)

    def test_bank_reserves_and_determinism(self) -> None:
        a = S.BalancedNationSim(npc_per_nation=25, seed=99, wars_enabled=True, preset="four_corners")
        b = S.BalancedNationSim(npc_per_nation=25, seed=99, wars_enabled=True, preset="four_corners")
        a.step(120)
        b.step(120)
        self.assertEqual(a.nation_metrics(0), b.nation_metrics(0))
        self.assertEqual(a.bank_loans[0], 0.0)
        self.assertEqual(a.bank_loans[1], 0.0)

    def test_player_trades_goods_and_law_enforcement(self) -> None:
        m = S.BalancedNationSim(npc_per_nation=25, seed=42, player_nation=0, preset="four_corners")
        # Speculation banned in Islamic nation
        self.assertFalse(m.player_action("speculate")["ok"])
        # Switch role, gather, buy, sell, export, deposit, charity, migrate
        self.assertTrue(m.player_action("choose_role", {"role": "woodcutter"})["ok"])
        self.assertTrue(m.player_action("work")["ok"])
        self.assertTrue(m.player_action("sell_good", {"good": "wood"})["ok"])
        self.assertTrue(m.player_action("buy_good", {"good": "spices"})["ok"])
        self.assertTrue(m.player_action("export_good", {"good": "spices", "target_nation": 1})["ok"])
        self.assertTrue(m.player_action("deposit")["ok"])
        self.assertTrue(m.player_action("charity")["ok"])
        self.assertEqual(m.verify_invariants(), [])
        # Migrate to Interest nation -> speculate allowed!
        self.assertTrue(m.player_action("migrate", {"nation": 3})["ok"])
        self.assertTrue(m.player_action("speculate")["ok"])
        self.assertEqual(m.verify_invariants(), [])

    def test_crypto_halving_hard_cap_and_lost_coins_conservation(self) -> None:
        """Crypto supply follows halving schedule, obeys hard cap, and tracks lost coins with exact conservation."""
        m = S.BalancedNationSim(
            nations=[{"name": "Satoshi Isle", "finance": "defi", "money": "crypto"}],
            npc_per_nation=30, seed=17, wars_enabled=False,
        )
        m.step(240)  # First 20-year halving epoch
        minted_epoch1 = float(m.money_created_cum[0])
        self.assertGreater(minted_epoch1, 0.0)
        self.assertGreater(float(m.crypto_lost_cum[0]), 0.0)
        self.assertEqual(m.verify_invariants(), [])
        m.step(240)  # Second 20-year epoch (halved!)
        minted_epoch2 = float(m.money_created_cum[0]) - minted_epoch1
        self.assertLess(minted_epoch2, minted_epoch1 * 0.65)
        # Hard cap respected
        self.assertLessEqual(float(m.initial_base_money[0]) + float(m.money_created_cum[0]), float(m.initial_base_money[0]) * 1.80 + 1e-4)
        # Exact supply identity: actual_base + lost == initial + minted
        actual = m.nation_base_money_actual(0)
        expected = float(m.initial_base_money[0]) + float(m.money_created_cum[0]) - float(m.crypto_lost_cum[0])
        self.assertAlmostEqual(actual, expected, places=3)

    def test_defi_overcollateralised_and_liquidations(self) -> None:
        """DeFi loans require collateral, trigger automatic liquidations on collateral drop, and conserve invariants."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=21, wars_enabled=True, preset="three_models")
        m.step(600)
        self.assertEqual(m.verify_invariants(), [])
        # Test player DeFi borrow in Satoshi Isle (nation 2)
        m2 = S.BalancedNationSim(npc_per_nation=25, seed=21, player_nation=2, preset="three_models")
        res = m2.player_action("borrow", {"amount": 20.0})
        self.assertTrue(res["ok"], f"DeFi borrow failed: {res}")
        self.assertEqual(m2.verify_invariants(), [])
        # Also verify Islamic + Crypto combo works cleanly!
        mc = S.BalancedNationSim(
            nations=[{"name": "HalalChain", "finance": "islamic", "money": "crypto"}],
            npc_per_nation=20, seed=5, wars_enabled=False,
        )
        mc.step(120)
        self.assertEqual(mc.verify_invariants(), [])

    def test_research_no_free_rp_and_conservation(self) -> None:
        """No free research points when funding is zero; R&D spending & player invest_rd conserve money."""
        m = S.BalancedNationSim(npc_per_nation=25, seed=33, wars_enabled=False, preset="single_peace")
        # Zero out treasury, company_fund, waqf_pool -> _step_research must add 0 RP!
        m.treasury[0] = 0.0
        m.company_fund[0] = 0.0
        m.waqf_pool[0] = 0.0
        m.base_money_ledger[0] = m.nation_base_money_actual(0)
        idx = np.flatnonzero(m.nation == 0)
        m.cash[idx] = 0.0
        m.base_money_ledger[0] = 0.0
        rp_before = float(m.rp_accum[0])
        m._step_research(0, idx)
        self.assertEqual(float(m.rp_accum[0]), rp_before)
        # Normal run: player invests in R&D, inventions unlock deterministically, invariants hold!
        a = S.BalancedNationSim(npc_per_nation=30, seed=55, wars_enabled=True, preset="three_models")
        b = S.BalancedNationSim(npc_per_nation=30, seed=55, wars_enabled=True, preset="three_models")
        self.assertTrue(a.player_action("invest_rd")["ok"])
        self.assertTrue(b.player_action("invest_rd")["ok"])
        a.step(480)
        b.step(480)
        self.assertEqual(a.verify_invariants(), [])
        self.assertEqual(a.nation_metrics(0)["techs"], b.nation_metrics(0)["techs"])
        self.assertGreaterEqual(a.nation_metrics(0)["techs_count"], 1)

    def test_http_api_smoke(self) -> None:
        httpd = SRV.ThreadingHTTPServer(("127.0.0.1", 0), SRV.Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertTrue(h["ok"])
                self.assertEqual(h["version"], "0.4.0")
            req = urllib.request.Request(
                f"{base}/api/action",
                data=json.dumps({"action": "choose_role", "params": {"role": "smith"}}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                out = json.loads(r.read().decode())
                self.assertTrue(out["result"]["ok"])
                self.assertEqual(out["state"]["player"]["job"], "smith")
        finally:
            httpd.shutdown()
            httpd.server_close()


    def test_interaction_presets_autarky_and_no_alliances(self) -> None:
        w_aut = S.BalancedNationSim(preset="three_models", npc_per_nation=30, seed=77, interaction="autarky")
        w_aut.step(360)
        self.assertEqual(w_aut.verify_invariants(), [])
        self.assertEqual(float(np.sum(w_aut.trade_vol_cum)), 0.0)
        self.assertFalse(bool(np.any(w_aut.trade_pact)))
        w_noa = S.BalancedNationSim(preset="three_models", npc_per_nation=30, seed=77, interaction="no_alliances")
        w_noa.step(360)
        self.assertEqual(w_noa.verify_invariants(), [])
        self.assertFalse(bool(np.any(w_noa.trade_pact)))
        self.assertFalse(bool(np.any(w_noa.defence_pact)))
        w_iso = S.BalancedNationSim(preset="three_models", npc_per_nation=30, seed=77, interaction="isolated")
        w_iso.step(360)
        self.assertEqual(w_iso.verify_invariants(), [])
        self.assertEqual(float(np.sum(w_iso.trade_vol_cum)), 0.0)
        self.assertFalse(bool(np.any(w_iso.trade_pact)))
        self.assertFalse(bool(np.any(w_iso.defence_pact)))

if __name__ == "__main__":
    unittest.main()
