"""
dashboard.py — simple CLI dashboard for options flow analysis.
Usage: python dashboard.py TICKER
"""

import sys
import warnings
warnings.filterwarnings("ignore")

from analysis.options_chain import OptionsChain
from analysis.greeks import compute_greeks_for_chain


def print_separator(char="-", width=70):
    print(char * width)


def run_dashboard(ticker: str):
    print_separator("=")
    print(f"  OPTIONS FLOW DASHBOARD — {ticker.upper()}")
    print_separator("=")

    print(f"\nfetching options chain...")
    try:
        chain = OptionsChain(ticker)
    except Exception as e:
        print(f"error: {e}")
        sys.exit(1)

    summary = chain.summary()
    print(f"\nspot price:     ${summary['spot']:.2f}")
    print(f"expiry:         {summary['expiry']}")
    print(f"put/call ratio: {summary['put_call_ratio']} ", end="")
    if summary['put_call_ratio'] > 1.2:
        print("(bearish skew)")
    elif summary['put_call_ratio'] < 0.8:
        print("(bullish skew)")
    else:
        print("(neutral)")

    print(f"\ncall volume:    {summary['total_call_volume']:,}")
    print(f"put volume:     {summary['total_put_volume']:,}")
    print(f"total contracts: {summary['total_contracts']:,}")

    # unusual activity
    unusual = chain.get_unusual_activity(min_volume=50)
    print_separator()
    print(f"\nunusual activity ({len(unusual)} flags):")
    if unusual.empty:
        print("  nothing flagged above threshold")
    else:
        display_cols = [c for c in ["strike", "optionType", "volume", "openInterest", "vol_oi_ratio", "impliedVolatility", "inTheMoney"] if c in unusual.columns]
        unusual_display = unusual[display_cols].head(10)
        unusual_display = unusual_display.rename(columns={
            "vol_oi_ratio": "vol/OI",
            "impliedVolatility": "IV",
            "inTheMoney": "ITM",
            "optionType": "type",
            "openInterest": "OI",
        })
        print(unusual_display.to_string(index=False))

    print_separator()
    print("\nGreeks for unusual options (top 5 by vol/OI):")
    if not unusual.empty:
        top5 = unusual.head(5).copy()
        top5_with_greeks = compute_greeks_for_chain(top5, chain.spot_price)
        greek_cols = [c for c in ["strike", "optionType", "delta", "gamma", "theta", "vega"] if c in top5_with_greeks.columns]
        print(top5_with_greeks[greek_cols].round(4).to_string(index=False))

    print_separator("=")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python dashboard.py TICKER")
        print("example: python dashboard.py AAPL")
        sys.exit(1)

    run_dashboard(sys.argv[1])
