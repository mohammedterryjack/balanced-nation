# ⚖️ Balanced Nation

An original top-down pixel-art multi-nation economic society simulator built for the **NVIDIA Jetson Orin Nano**.

Live as one citizen across generations in a world of 1 to 5 nations over **100 years (1,200 monthly ticks)**. Each nation locks its **Finance Law** and **Money Law** at setup:

- **Finance Law:**
  - **Islamic Finance:** No riba (0% interest), full-reserve Mudarabah & Musharakah profit-and-loss sharing, yearly 2.5% Zakat above nisab, voluntary Waqf endowments, Gharar/Maysir speculation banned, strong mediation preference between Islamic nations.
  - **Interest-Based Finance:** Modern fractional-reserve banking (loans create deposits, 10% reserve floor), compounding interest loans, fixed deposit interest, central bank Taylor-rule policy rate, speculation allowed, tax-funded welfare & war bonds.
- **Money Law:**
  - **Gold Dinar & Silver Dirham (Commodity):** Base money grows only through mining/minting and foreign metal trade inflows.
  - **Fiat Notes:** Central bank issues notes annually (~1.8%/yr) and can finance wartime deficits.

## Quick Start (Local)
```bash
python3 app/server.py
# Open http://localhost:8093
```

## Tests, Benchmark & Self-Play Audit
```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 scripts/benchmark.py
python3 scripts/self_play.py
```

## Pitfalls & Economic Invariants
See [PITFALLS.md](PITFALLS.md) for the 10 economy-sim pitfalls researched before building and the automated stock-flow conservation tests that guard every tick.

## Changelog
- **v0.1.0 (MVP):** Vectorised NumPy stock-flow-consistent ABM (500–1,400+ ticks/s up to 5,000 NPCs), original procedural pixel-art town renderer, citizen actions & heir generations, 100-year multi-line charts, Pareto scatter plot, 5-seed headless lab, and 5 rounds of self-play economic calibration.
