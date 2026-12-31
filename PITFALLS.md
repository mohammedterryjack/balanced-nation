# Economy Simulation Pitfalls, Guards & Neutral Calibration Criteria (v0.3)

## Pre-Tuning Neutral Target Ranges (Locked Before v0.3 Calibration)
We calibrate **only on generic stability averaged across ALL models**—never toward any single system winning:
1. **Gini Inequality:** Real-world plausible range **`0.25 – 0.65`** across all models on average.
2. **100-Year Inflation (CPI CAGR):** Gold/Silver commodity roughly **`0 – 2%/yr`**; Fiat notes roughly **`1 – 4%/yr`**; Crypto algorithmic hard-cap with speculative sentiment swings.
3. **Conservation & Scale:** Exact money, resource, and crypto-supply stock-flow conservation (`tol < 1e-4`), zero NaNs/negatives, deterministic per seed, **`>100 ticks/s` at 5,000 NPCs**.
4. **Statistical Rigour:** Evaluate over **20 seeds** with **95% Confidence Intervals** and Welch's t-tests; report honestly which differences are statistically robust (`p < 0.05`) and which are not.

## v0.3 Neutral Realism Mechanisms (Applied Identically to All Nations)
- **Full-Reserve vs. Fractional-Reserve M2 Accounting:** Fixed a v0.2 bug where full-reserve Mudarabah investments double-counted M2 and Interest deposit interest was conjured rather than paid from collected loan interest.
- **Equal Multi-Heir Estate Splitting + Mortality Recycling:** Retiring estates (cash + deposits) split equally among 4 heirs (75% distributed to 3 sibling households, zero-sum).
- **Wealth-Proportional Household Services & Storage Upkeep:** Wealthy households above `1.25×` mean liquid wealth (`cash + deposits`) spend `3.2%/mo` of excess wealth on local services/upkeep paid to non-top households (zero-sum), plus `3%/mo` storage decay on hoarded goods (>4 units).
- **Crypto Supply Accounting:** Algorithmic 20-year halving schedule, `1.8×` hard cap, validator energy upkeep, and permanent lost coins tracked in `crypto_lost_cum` so `actual_base + lost == initial + minted`.
- **Zero-Free-RP Research:** R&D points require real money spent by private R&D companies, government treasuries, or Waqf endowments (paid to Scholars, zero-sum), with diminishing returns (`sqrt(spend)`).

## Automated Guard Tests (`tests/test_sim.py` — 12/12 Passing)
- `test_money_and_resource_stock_flow_conservation`
- `test_non_renewable_depletion_and_no_infinite_exploit`
- `test_renewable_regrowth_and_overharvest_degradation`
- `test_equal_total_endowments_and_seed_shuffle`
- `test_cross_border_trade_and_specialisation_emerge`
- `test_crypto_halving_hard_cap_and_lost_coins_conservation`
- `test_defi_overcollateralised_and_liquidations`
- `test_research_no_free_rp_and_conservation`
- `test_no_nans_or_collapse_100_years`, `test_bank_reserves_and_determinism`, `test_player_trades_goods_and_law_enforcement`, `test_http_api_smoke`
