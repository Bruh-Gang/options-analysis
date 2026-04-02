"""
options_chain.py — fetches and analyzes options chains from yfinance.
Calculates moneyness, volume/OI ratios, and flags unusual activity.
"""

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf


class OptionsChain:
    """
    Fetches full options chain for a ticker and provides analysis methods.
    Combines calls and puts from the nearest expiration by default.
    """

    def __init__(self, ticker: str, expiry: Optional[str] = None):
        """
        Args:
            ticker: Stock ticker symbol (e.g. 'AAPL')
            expiry: Expiration date string 'YYYY-MM-DD'. If None, uses nearest.
        """
        self.ticker = ticker.upper()
        self._yf_ticker = yf.Ticker(self.ticker)
        self.spot_price = self._get_spot()
        self.expiry = expiry or self._get_nearest_expiry()
        self.chain_df = self._build_chain()

    def _get_spot(self) -> float:
        """Get current price from yfinance fast_info."""
        try:
            return self._yf_ticker.fast_info["lastPrice"]
        except Exception:
            hist = self._yf_ticker.history(period="1d")
            return float(hist["Close"].iloc[-1]) if not hist.empty else 100.0

    def _get_nearest_expiry(self) -> str:
        """Return the nearest available expiration date."""
        expirations = self._yf_ticker.options
        if not expirations:
            raise ValueError(f"No options data available for {self.ticker}")
        return expirations[0]

    def _build_chain(self) -> pd.DataFrame:
        """
        Fetch calls and puts, combine into a single DataFrame with
        moneyness and vol/OI ratio columns added.
        """
        opt = self._yf_ticker.option_chain(self.expiry)
        calls = opt.calls.copy()
        puts = opt.puts.copy()

        calls["optionType"] = "call"
        puts["optionType"] = "put"

        df = pd.concat([calls, puts], ignore_index=True)

        # columns we care about
        keep = [
            "contractSymbol", "strike", "optionType",
            "lastPrice", "bid", "ask",
            "volume", "openInterest",
            "impliedVolatility", "inTheMoney",
        ]
        df = df[[c for c in keep if c in df.columns]].copy()

        # fill NaN volume/OI with 0
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(int)
        df["openInterest"] = pd.to_numeric(df["openInterest"], errors="coerce").fillna(0).astype(int)

        # moneyness: strike / spot
        df["moneyness"] = (df["strike"] / self.spot_price).round(4)

        # time to expiry in years
        expiry_dt = datetime.strptime(self.expiry, "%Y-%m-%d")
        df["time_to_expiry"] = max((expiry_dt - datetime.now()).days / 365.0, 1 / 365)

        # vol/OI ratio — how much volume relative to open interest
        # handle OI = 0 to avoid div by zero
        df["vol_oi_ratio"] = np.where(
            df["openInterest"] > 0,
            df["volume"] / df["openInterest"],
            np.where(df["volume"] > 0, 999.0, 0.0),  # no OI but has volume = unusual
        )

        return df

    def get_unusual_activity(self, min_volume: int = 100) -> pd.DataFrame:
        """
        Flag options where volume/OI ratio is > 2x the chain average.
        Also filters out super low-volume noise.

        Args:
            min_volume: minimum volume threshold to consider

        Returns:
            DataFrame of unusual options, sorted by vol/OI ratio descending.
        """
        df = self.chain_df.copy()
        df = df[df["volume"] >= min_volume]

        if df.empty:
            return df

        avg_ratio = df["vol_oi_ratio"].replace(999.0, np.nan).mean()
        threshold = max(avg_ratio * 2, 1.0) if not np.isnan(avg_ratio) else 1.0

        unusual = df[df["vol_oi_ratio"] >= threshold].copy()
        unusual = unusual.sort_values("vol_oi_ratio", ascending=False)

        return unusual

    def put_call_ratio(self) -> float:
        """
        Calculate put/call ratio by total volume.
        > 1 = bearish sentiment, < 1 = bullish.
        """
        call_vol = self.chain_df[self.chain_df["optionType"] == "call"]["volume"].sum()
        put_vol = self.chain_df[self.chain_df["optionType"] == "put"]["volume"].sum()
        if call_vol == 0:
            return float("inf")
        return round(put_vol / call_vol, 3)

    def summary(self) -> dict:
        """Quick summary stats for the chain."""
        return {
            "ticker": self.ticker,
            "spot": self.spot_price,
            "expiry": self.expiry,
            "total_contracts": len(self.chain_df),
            "total_call_volume": int(self.chain_df[self.chain_df["optionType"] == "call"]["volume"].sum()),
            "total_put_volume": int(self.chain_df[self.chain_df["optionType"] == "put"]["volume"].sum()),
            "put_call_ratio": self.put_call_ratio(),
            "unusual_count": len(self.get_unusual_activity()),
        }
