# ⚖️ Balanced Nation (v0.2)

An original top-down pixel-art multi-nation economic society simulator built for the **NVIDIA Jetson Orin Nano**.

Live as one citizen across generations in a world of 1 to 5 nations over **100 years (1,200 monthly ticks)**. Each nation locks its **Finance Law** (`Islamic` vs `Interest-Based`) and **Money Law** (`Gold/Silver Commodity` vs `Fiat Notes`) at setup, while finite regional resources drive trade, specialisation, alliances, and resource wars.

## Roles & Professions
Before finalising v0.2's trade system, we compared how major economy & society games handle roles:

| Game / Sim | Role Selection | Fixed or Acquired? | Key Lesson Applied |
|---|---|---|---|
| **Victoria 3** | Broad pop professions | Dynamic switching via qualifications & wages | Citizens switch trades when market wages justify it, with friction to stop thrashing. |
| **Eco** | Specialised professions + tiers | Acquired via practice XP | Practice XP creates real comparative advantage so nations & citizens must trade. |
| **RimWorld / Dwarf Fortress** | Granular labours | Acquired by doing | Doing a trade steadily raises output skill (up to 2.0×). |
| **Banished / Anno / Settlers** | 6–8 crisp roles, 2-tier chains | Assigned per building | Keep goods (7) and roles (8) compact with clear raw→crafted recipes and matching sinks. |
| **Stardew Valley** | Player picks focus anytime | Free player choice | One dropdown to pick/switch your citizen's trade with minimal UI friction. |

**Balanced Nation v0.2 uses 8 acquired trades & 7 goods:**
- **Trades:** 🌾 Farmer (Grain), 🪵 Woodcutter (Wood), 🪨 Quarryman (Stone), ⛏ Miner (Iron + Gold/Silver), 🧵 Weaver (Cloth), 🔧 Smith (Crafts `Iron + Wood → Tools`), ⚖️ Merchant (Spices + Trade facilitation), 🏦 Banker (Mudarabah / Credit).
- **Acquisition:** Practice XP grows your active trade skill; retiring citizens pass **40% of their skill mastery** to their heir (apprenticeship); switching trades costs a small **retraining fee + brief ramp**.

## Limited Resources & Fair Endowments
Each nation has **6 finite resource stocks**: renewable **Farmland**, **Forest**, and **Spice Groves** (logistic regrowth; overharvesting degrades carrying capacity) plus non-renewable **Quarry (Stone)**, **Iron Mine**, and **Gold Vein**. Every nation starts with the **exact same total endowment value** in a distinct regional mix (*Breadbasket*, *Timber & Spice*, *Iron Highlands*, *Trade Oasis*, *Stone Frontier*), **shuffled per seed** so Finance Law is never confounded with geography.

## Quick Start & Tests
```bash
python3 app/server.py              # http://localhost:8093
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 scripts/benchmark.py       # 200 / 1,000 / 5,000 NPCs + 10-seed 100Y experiment
python3 scripts/self_play.py       # Automated citizen strategy audit
```

## Changelog
- **v0.2.0:** Added 7 goods, 8 acquired trades with practice XP & heir apprenticeship, 6 finite renewable/non-renewable resource stocks with strict resource stock-flow conservation, equal-value shuffled regional endowments, cross-border comparative-advantage trade & resource peace treaties, neutral calibration policy (`PITFALLS.md`), 3 switchable map lenses (`Town`, `Wealth Heatmap`, `World Map`), sorted Wealth Distribution view, and a cleaned-up minimalist dashboard.
- **v0.1.0:** Initial MVP with vectorised NumPy stock-flow-consistent ABM, pixel-art town renderer, 100-year charts, Pareto plot, and ARM64 Jetson image.
