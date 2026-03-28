# Trader Performance vs Market Sentiment 📊
### Primetrade.ai — Data Science Intern Assignment

## Overview
This project analyzes how Bitcoin's **Fear & Greed Index** correlates with **trader behavior and profitability** on Hyperliquid (211,224 trades, 32 unique accounts, May 2023–May 2025).

---

## Setup & Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib scikit-learn

# 2. Place data files in the same directory:
#    - historical_data.csv
#    - fear_greed_index.csv

# 3. Run the analysis script
python trader_sentiment_analysis.py

# OR open the Jupyter notebook
jupyter notebook trader_sentiment_analysis.ipynb
```

---

## Methodology

**Data Preparation:**
- Parsed `Timestamp IST` → daily dates; merged with sentiment on `date`
- Classified sentiment broadly as **Fear** / **Greed** (from 5-class original)
- Built daily metrics per account: PnL, win flag, trade count, avg size, long/short ratio, fees

**Analysis Approach:**
- Grouped daily metrics by sentiment regime (Fear vs Greed)
- Segmented traders by leverage proxy (avg daily volume), trading frequency, and win rate
- Cross-tabulated segments × sentiment to find differential effects

---

## Key Insights

| # | Insight | Evidence |
|---|---------|---------|
| 1 | **Fear days yield higher raw PnL but lower win rates** | Avg PnL $5,185 (Fear) vs $3,973 (Greed); win rate 60.4% vs 63.8% |
| 2 | **Traders overtrade on Fear days** | 105 avg trades/day vs 83 on Greed; avg size $8,530 vs $6,199 |
| 3 | **High-leverage traders benefit most from Fear volatility** | $10,874 avg PnL on Fear vs $5,945 on Greed (+83%) |

---

## Strategy Recommendations

**Strategy 1 — Sentiment-Gated Leverage Policy**
- If F&G < 40 → allow full leverage cap for experienced accounts
- If F&G > 60 → throttle leverage to 50% for standard accounts
- Rationale: Fear-volatility rewards skilled risk-takers; Greed markets are more efficient

**Strategy 2 — Trade Frequency Dampener on Fear**
- For Infrequent/Moderate traders: soft cap at 80% of baseline trade count when F&G < 30
- Show real-time "Fear Alert" banner in trading UI
- Expected gain: ~2-4% win rate improvement by eliminating panic trades

---

## Files
| File | Description |
|------|-------------|
| `trader_sentiment_analysis.ipynb` | Main analysis notebook |
| `trader_sentiment_analysis.py` | Standalone Python script |
| `analysis_charts.png` | All visualizations (9 charts) |
| `README.md` | This file |

---

*Submitted for Primetrade.ai Data Science Intern — Round 0*
