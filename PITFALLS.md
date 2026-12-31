# Economy Simulation Pitfalls, Guards & Neutral Calibration Criteria (v0.4)

## Pre-Tuning Neutral Target Ranges (Locked Before v0.3 & v0.4 Calibration)
We calibrate **only on generic stability averaged across ALL models**—never toward any single system winning:
1. **Gini Inequality:** Real-world plausible range **`0.25 – 0.65`** across all models on average.
2. **100-Year Inflation (CPI CAGR):** Gold/Silver commodity roughly **`0 – 2%/yr`**; Fiat notes roughly **`1 – 4%/yr`**; Crypto algorithmic hard-cap with speculative sentiment swings.
3. **Tech Tree Progress (v0.4 — locked pre-tuning):** Across ALL nations on average by Year 100, **`40% – 80%`** of the 16-invention, 4-tier tree discovered (**`6.4 – 12.8 / 16`** techs), with visible spread across nations and seeds (never 100% exhaustion for all nations).
4. **Conservation & Scale:** Exact money, resource, and crypto-supply stock-flow conservation (`tol < 1e-4`), zero NaNs/negatives, deterministic per seed, **`>100 ticks/s` at 5,000 NPCs**.
5. **Statistical Rigour:** Evaluate over **20 seeds** (at `150+ NPCs/nation`) across **5 interaction regimes** (`open`, `limited_trade`, `autarky`, `no_alliances`, `isolated`) with **95% Confidence Intervals** and Welch's t-tests; report honestly which differences are statistically robust (`p < 0.05`) and which are not.

## v0.3 & v0.4 Neutral Realism Mechanisms (Applied Identically to All Nations)
- **Full-Reserve vs. Fractional-Reserve M2 Accounting (v0.3):** Fixed Mudarabah M2 double-counting and Interest deposit-interest conjuring (deposit interest is paid strictly from collected loan interest; bank credit capped at `1.45×` base money).
- **Equal Multi-Heir Estate Splitting + Household Services (v0.3):** Retiring estates split equally among 4 heirs (75% to 3 sibling households, zero-sum); wealthy households above `1.25×` mean liquid wealth spend `3.2%/mo` on local services/upkeep (zero-sum); `3%/mo` excess storage decay.
- **Crypto Supply Accounting (v0.3):** Algorithmic 20-year halving schedule, `1.8×` hard cap, validator energy upkeep, and permanent lost coins tracked in `crypto_lost_cum` so `actual_base + lost == initial + minted`.
- **Zero-Free-RP, 4-Tier Tech Tree with Prerequisites (v0.4):** 16 inventions across 4 tiers with steeply rising costs (`90` to `1,350`), explicit prerequisites, surplus-only funding (R&D competes with consumption & investment), diminishing returns (`sqrt(spend)`), 15-year private patents, and slower trade/alliance spillovers (`+12%`, zero when isolated).
- **CPI-Basket Poverty & Total Net Worth (v0.4):** Replaced v0.3's single-good grain-price poverty line (`prices[G_GRAIN] * 6`) and liquid-only net worth with a neutral **CPI-basket poverty line** (`6 * BASE_PRICES[G_GRAIN] * cpi`) evaluated on **total net worth** (`cash + deposits + equity + inv_value - debt`), removing single-good price-spike and "just bought groceries" artefacts while preserving genuine debt/inflation poverty.
- **Constant-Price Real GDP (v0.4):** Replaced market-turnover-only GDP with national-accounts **constant-price Real GDP** (real goods produced valued at `BASE_PRICES` + merchant facilitation value added), eliminating nominal-inflation distortion and bimodal market-freeze variance.

## Automated Guard Tests (`tests/test_sim.py`)
- `test_money_and_resource_stock_flow_conservation`
- `test_non_renewable_depletion_and_no_infinite_exploit`
- `test_renewable_regrowth_and_overharvest_degradation`
- `test_equal_total_endowments_and_seed_shuffle`
- `test_cross_border_trade_and_specialisation_emerge`
- `test_crypto_halving_hard_cap_and_lost_coins_conservation`
- `test_defi_overcollateralised_and_liquidations`
- `test_research_no_free_rp_and_conservation`
- `test_interaction_presets_autarky_and_no_alliances`
- `test_no_nans_or_collapse_100_years`, `test_bank_reserves_and_determinism`, `test_player_trades_goods_and_law_enforcement`, `test_http_api_smoke`
