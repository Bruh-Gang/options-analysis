"""
flow_tracker.py — tracks put/call ratio over time for a ticker.
Fetches multiple expiration dates and builds a time series of P/C ratios.
"""

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import yfinance as yf


class FlowTracker:
    """
    Tracks put/call ratio across multiple expirations for a given ticker.
    Gives you a picture of whether options flow is skewing bullish or bearish.
    """

    def __init__(self, ticker: str, n_expirations: int = 6):
        """
        Args:
            ticker: Stock ticker symbol
            n_expirations: How many upcoming expirations to pull data for
        """
        self.ticker = ticker.upper()
        self._yf = yf.Ticker(self.ticker)
        self.n_expirations = n_expirations
        self._history: Optional[pd.DataFrame] = None

    def _get_pc_ratio_for_expiry(self, expiry: str) -> Optional[dict]:
        """Compute put/call ratio for a single expiration date."""
        try:
            chain = self._yf.option_chain(expiry)
            call_vol = chain.calls["volume"].fillna(0).sum()
            put_vol = chain.puts["volume"].fillna(0).sum()
            call_oi = chain.calls["openInterest"].fillna(0).sum()
            put_oi = chain.puts["openInterest"].fillna(0).sum()

            pc_vol = put_vol / call_vol if call_vol > 0 else None
            pc_oi = put_oi / call_oi if call_oi > 0 else None

            return {
                "expiry": expiry,
                "expiry_date": datetime.strptime(expiry, "%Y-%m-%d"),
                "call_volume": int(call_vol),
                "put_volume": int(put_vol),
                "call_oi": int(call_oi),
                "put_oi": int(put_oi),
                "pc_ratio_volume": round(pc_vol, 3) if pc_vol else None,
                "pc_ratio_oi": round(pc_oi, 3) if pc_oi else None,
            }
        except Exception:
            return None

    def build_history(self) -> pd.DataFrame:
        """
        Fetch P/C ratio data for N upcoming expirations.
        Returns a DataFrame, sorted by expiration date.
        """
        expirations = self._yf.options
        if not expirations:
            raise ValueError(f"No options data for {self.ticker}")

        expirations = expirations[:self.n_expirations]
        records = []
        for exp in expirations:
            result = self._get_pc_ratio_for_expiry(exp)
            if result:
                records.append(result)

        self._history = pd.DataFrame(records)
        return self._history

    def plot(self, save_path: Optional[str] = None) -> None:
        """
        Plot put/call ratio by expiration date.
        Shows both volume-based and OI-based P/C ratios.
        """
        if self._history is None:
            self.build_history()

        df = self._history.dropna(subset=["pc_ratio_volume"])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        fig.suptitle(f"{self.ticker} — Put/Call Ratio by Expiration", fontsize=14, y=0.98)

        # P/C volume ratio
        ax1.bar(
            df["expiry_date"],
            df["pc_ratio_volume"],
            color=["#d62728" if r > 1.0 else "#2ca02c" for r in df["pc_ratio_volume"]],
            alpha=0.8,
            width=5,
        )
        ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="P/C = 1.0")
        ax1.set_ylabel("P/C Ratio (Volume)")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3)

        # call vs put volume
        x = np.arange(len(df))
        width = 0.35
        ax2.bar(df["expiry_date"] - pd.Timedelta(days=3), df["call_volume"],
                width=5, label="Call Volume", color="#2ca02c", alpha=0.8)
        ax2.bar(df["expiry_date"] + pd.Timedelta(days=3), df["put_volume"],
                width=5, label="Put Volume", color="#d62728", alpha=0.8)
        ax2.set_ylabel("Total Volume")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3)

        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        plt.xticks(rotation=30)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"saved to {save_path}")
        else:
            plt.show()

        plt.close()
