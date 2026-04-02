# options-analysis

got into this after noticing some wild call activity on a few tickers right before earnings announcements. not saying anything, just saying it was suspicious. anyway I wanted to be able to detect that kind of thing systematically, so I built this.

## what it does

- pulls full options chains from yfinance for any ticker
- flags unusual options activity: volume/OI ratio > 2x the chain average, large single-strike positioning
- calculates all the standard Greeks (delta, gamma, theta, vega, rho) using Black-Scholes, implemented from scratch with scipy
- tracks put/call ratios over time and plots the trend
- simple CLI dashboard to get a quick overview of unusual activity for any ticker

## how to use it

```bash
pip install -r requirements.txt

# check unusual options activity for a ticker
python dashboard.py TSLA

# or use the modules directly
python -c "
import pandas as pd
from analysis.options_chain import OptionsChain
chain = OptionsChain('AAPL')
unusual = chain.get_unusual_activity()
print(unusual[['strike', 'optionType', 'volume', 'openInterest', 'vol_oi_ratio']].head(10))
"
```

## structure

```
analysis/
  options_chain.py   — fetches and analyzes options chain data
  greeks.py          — Black-Scholes Greeks, vectorized over full chains
  flow_tracker.py    — tracks put/call ratio over time, plots trend
dashboard.py         — CLI overview for a given ticker
```

## things I learned

- vol/OI ratio is noisy as a standalone signal — works better when you also look at where the strikes are relative to the current price
- the Greeks are easier to understand when you implement them yourself vs just importing a library
- yfinance's options data has a small lag, but it's good enough for research purposes

## notes

this is purely educational. I'm not making trades based on it. the "unusual activity" detection is based on simple heuristics, not any kind of ML model (yet).
