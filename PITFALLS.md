# Economy Simulation Pitfalls, Guards & Neutral Calibration Criteria

Before building `Balanced Nation` (v0.1 & v0.2), we surveyed failure modes in agent-based economic models (Sugarscape, Mesa, Kato 2022 PLOS One, stock-flow consistent ABMs) and economy/society games (Victoria 3, Dwarf Fortress, EVE Online, RimWorld, Anno, Eco).

## Neutral Calibration Policy (v0.2 Fairness Rule)
**We do NOT tune parameters toward a target outcome for either Islamic or Interest-based finance.**
- All shared parameters (initial cash, household consumption basket, spoilage, retraining cost, shipping cost, extraction yields, regrowth rates, and welfare payout rate) are **identical across all nations**.
- Regional resource endowments have the **exact same total weight** per nation and are **shuffled per seed** so Finance Law is never confounded with geography.
- Finance-law rules use only canonical domain parameters (Islamic: 0% interest, 100% reserve Mudarabah/Musharakah, canonical 2.5% yearly Zakat above canonical 85-unit nisab; Interest: 10% fractional-reserve floor, Taylor-rule central bank policy rate, compounding loans, progressive tax).
- Calibration is restricted strictly to **neutral stability criteria**: (1) exact money & resource stock-flow conservation, (2) zero NaNs/negatives, (3) no population extinction or 95%-one-trade collapse, (4) comparative-advantage trade occurs.

## Pitfalls & Automated Guards (`tests/test_sim.py`)
| # | Pitfall | Guard in Balanced Nation v0.2 | Automated Test |
|---|---|---|---|
| 1 | **Money leakage / accidental creation** | Per-nation base-money stock-flow ledger checked every tick. | `test_money_and_resource_stock_flow_conservation` |
| 2 | **Infinite-resource exploits** | Finite physical resource stocks & resource stock-flow ledger; non-renewables strictly deplete; renewables follow logistic regrowth and degrade carrying capacity if overharvested. | `test_non_renewable_depletion_and_no_infinite_exploit`, `test_renewable_regrowth_and_overharvest_degradation` |
| 3 | **Wealth collapse (Gini → 1)** | Neutral wealth-effect luxury demand, Zakat/tax redistribution, and generational inheritance splitting. | `test_no_nans_or_collapse_100_years` |
| 4 | **Everyone piling into one trade** | Net marginal wage calculation (subtracting crafting input costs) with crowding denominator and retraining friction. | `test_cross_border_trade_and_specialisation_emerge` |
| 5 | **Single-good price-spike monopoly drain** | Price-elastic household demand + substitution bounds so a temporary shortage in one good cannot vacuum 99% of national cash into 2 producers. | `test_no_nans_or_collapse_100_years` |
| 6 | **Geography confounding finance law** | Equal-total-value regional endowment archetypes shuffled per seed across nations. | `test_equal_total_endowments_and_seed_shuffle` |
| 7 | **Credit explosions & bank runs** | 10% reserve floor, Taylor-rule policy rate, orderly default write-off; Islamic banks strictly full-reserve. | `test_bank_reserves_and_determinism` |
| 8 | **Runaway wars** | War weariness triggers peace treaties (conserving global resources on border transfers); Islamic pairs prefer mediation. | `test_no_nans_or_collapse_100_years` |
| 9 | **Performance collapse at 5,000 NPCs** | Vectorised NumPy SoA arrays + 40-NPC LOD rendering (>150 ticks/s at 5,000 NPCs). | `scripts/benchmark.py` |
