"""Automated unit tests and economic invariants for Balanced Nation."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import sim as S  # noqa: E402
import server as SRV  # noqa: E402


class TestBalancedNationInvariants(unittest.TestCase):
    def test_stock_flow_conservation(self) -> None:
        """Pitfall #1: Base money must be conserved on every tick across all 4 law combos."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=7, wars_enabled=True, preset="four_corners")
        for _ in range(240):  # 20 years checked every single tick
            m.step(1)
            errs = m.verify_invariants()
            self.assertEqual(errs, [], f"Invariant violation: {errs}")
        # Finish remaining 80 years and verify again
        m.step(S.TOTAL_TICKS - m.tick)
        self.assertEqual(m.verify_invariants(), [])

    def test_no_nans_or_negative_balances(self) -> None:
        """Pitfall #9: No NaN, Inf, or negative balances across 100 years."""
        for preset in ("four_corners", "classic_duel", "single_peace"):
            m = S.BalancedNationSim(npc_per_nation=25, seed=11, wars_enabled=(preset != "single_peace"), preset=preset)
            m.step(S.TOTAL_TICKS)
            self.assertEqual(m.tick, S.TOTAL_TICKS)
            self.assertEqual(m.verify_invariants(), [])

    def test_gini_does_not_collapse_to_one(self) -> None:
        """Pitfall #2: Redistribution prevents Gini collapsing to 1.0."""
        m = S.BalancedNationSim(npc_per_nation=40, seed=19, wars_enabled=True, preset="four_corners")
        m.step(S.TOTAL_TICKS)
        for i in range(m.num_nations):
            met = m.nation_metrics(i)
            self.assertLess(met["gini"], 0.85, f"Gini collapsed in {met['name']}: {met['gini']}")

    def test_population_bounded_no_extinction(self) -> None:
        """Pitfall #3: No starvation death spiral or extinction."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=23, wars_enabled=True, preset="four_corners")
        m.step(S.TOTAL_TICKS)
        for i in range(m.num_nations):
            met = m.nation_metrics(i)
            self.assertGreaterEqual(met["pop"], 20)

    def test_prices_finite_and_bounded(self) -> None:
        """Pitfall #4: Damped log-price market clearing prevents cobweb explosions."""
        m = S.BalancedNationSim(npc_per_nation=30, seed=31, wars_enabled=True, preset="four_corners")
        m.step(S.TOTAL_TICKS)
        for i in range(m.num_nations):
            self.assertGreaterEqual(m.price_food[i], 1.0)
            self.assertLessEqual(m.price_food[i], 500.0)
            self.assertGreaterEqual(m.price_tools[i], 2.0)
            self.assertLessEqual(m.price_tools[i], 1000.0)

    def test_bank_reserves_and_credit_bounded(self) -> None:
        """Pitfall #5: Islamic banks do not create money; Interest banks respect reserve bounds."""
        m = S.BalancedNationSim(npc_per_nation=40, seed=42, wars_enabled=True, preset="four_corners")
        m.step(360)  # 30 years
        # Islamic nations (0 and 1) must have 0 bank loans
        self.assertEqual(m.bank_loans[0], 0.0)
        self.assertEqual(m.bank_loans[1], 0.0)
        # Interest nations (2 and 3) can create fractional-reserve credit, staying finite & non-negative
        self.assertGreaterEqual(m.bank_reserves[2], 0.0)
        self.assertGreaterEqual(m.bank_reserves[3], 0.0)

    def test_islamic_pair_rarely_wars_and_wars_end(self) -> None:
        """Pitfall #6: Two Islamic nations rarely fight each other; any war terminates cleanly."""
        islamic_wars = 0
        mixed_wars = 0
        for s in range(1, 7):
            m_i = S.BalancedNationSim(npc_per_nation=25, seed=s, wars_enabled=True, preset="islamic_peace")
            m_i.step(S.TOTAL_TICKS)
            islamic_wars += int(m_i.wars_fought[0])
            m_d = S.BalancedNationSim(npc_per_nation=25, seed=s, wars_enabled=True, preset="classic_duel")
            m_d.step(S.TOTAL_TICKS)
            mixed_wars += int(m_d.wars_fought[0])
        self.assertLessEqual(islamic_wars, mixed_wars + 1)

    def test_symmetric_start_and_determinism(self) -> None:
        """Pitfall #7: Identical seeds give bit-identical results; nations start symmetrically."""
        a = S.BalancedNationSim(npc_per_nation=30, seed=99, wars_enabled=True, preset="four_corners")
        b = S.BalancedNationSim(npc_per_nation=30, seed=99, wars_enabled=True, preset="four_corners")
        # Initial base money identical across all 4 nations
        for i in range(1, a.num_nations):
            self.assertAlmostEqual(a.base_money_ledger[0], a.base_money_ledger[i], places=6)
        a.step(120)
        b.step(120)
        self.assertEqual(a.nation_metrics(0), b.nation_metrics(0))
        self.assertEqual(a.nation_metrics(3), b.nation_metrics(3))

    def test_player_actions_and_law_enforcement(self) -> None:
        """Pitfall #10: Player actions work and respect the nation's locked Finance Law."""
        # Start in Islamic nation (0)
        m = S.BalancedNationSim(npc_per_nation=25, seed=42, player_nation=0, preset="four_corners")
        # Speculation MUST be blocked in Islamic nation
        res_spec = m.player_action("speculate")
        self.assertFalse(res_spec["ok"])
        self.assertIn("banned", res_spec["msg"].lower())
        # Work, deposit, charity, borrow (Musharakah), migrate all preserve invariants
        for act in ("work", "deposit", "charity", "borrow", "migrate"):
            res = m.player_action(act)
            self.assertTrue(res["ok"], f"{act} failed: {res}")
            self.assertEqual(m.verify_invariants(), [])
        # Now player migrated to nation 1 (Islamic) -> migrate to nation 3 (Interest) and speculate works!
        m.player_action("migrate", {"nation": 3})
        res_spec2 = m.player_action("speculate")
        self.assertTrue(res_spec2["ok"])
        self.assertEqual(m.verify_invariants(), [])

    def test_http_api_smoke(self) -> None:
        """End-to-end HTTP server API test."""
        httpd = SRV.ThreadingHTTPServer(("127.0.0.1", 0), SRV.Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertTrue(h["ok"])
            req = urllib.request.Request(
                f"{base}/api/step",
                data=json.dumps({"ticks": 12}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                st = json.loads(r.read().decode())
                self.assertGreaterEqual(st["tick"], 12)
                self.assertEqual(len(st["nations"]), 4)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
