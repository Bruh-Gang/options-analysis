"""
greeks.py — Black-Scholes Greeks calculated from scratch using scipy.stats.
Works on individual options or vectorized over a full options chain DataFrame.

I implemented this manually instead of using a library because I wanted to
actually understand where the formulas come from. The math is surprisingly
accessible once you see it laid out.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def _d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    d1 in the Black-Scholes formula.
    S = spot, K = strike, T = time to expiry (years), r = risk-free rate, sigma = IV.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """d2 = d1 - sigma * sqrt(T)."""
    return _d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


def delta(S, K, T, r, sigma, option_type: str = "call") -> float:
    """
    Delta: sensitivity of option price to $1 move in underlying.
    Call delta ∈ (0, 1), put delta ∈ (-1, 0).
    """
    d1 = _d1(S, K, T, r, sigma)
    if option_type == "call":
        return float(norm.cdf(d1))
    else:
        return float(norm.cdf(d1) - 1)


def gamma(S, K, T, r, sigma) -> float:
    """
    Gamma: rate of change of delta per $1 move in underlying.
    Same for calls and puts. Highest for ATM options.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, T, r, sigma)
    return float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))


def theta(S, K, T, r, sigma, option_type: str = "call") -> float:
    """
    Theta: time decay, option price change per day passing.
    Divided by 365 to get daily theta. Usually negative.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, T, r, sigma)
    d2 = d1 - sigma * np.sqrt(T)

    # theta per year
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == "call":
        term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
        theta_annual = term1 + term2
    else:
        term2 = r * K * np.exp(-r * T) * norm.cdf(-d2)
        theta_annual = term1 + term2

    return float(theta_annual / 365)  # convert to daily


def vega(S, K, T, r, sigma) -> float:
    """
    Vega: sensitivity to 1% change in implied volatility.
    Divided by 100 to express per 1% IV change.
    Same for calls and puts.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, T, r, sigma)
    return float(S * norm.pdf(d1) * np.sqrt(T) / 100)


def rho(S, K, T, r, sigma, option_type: str = "call") -> float:
    """
    Rho: sensitivity to 1% change in risk-free rate.
    Divided by 100 to express per 1% rate change.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d2 = _d2(S, K, T, r, sigma)
    if option_type == "call":
        return float(K * T * np.exp(-r * T) * norm.cdf(d2) / 100)
    else:
        return float(-K * T * np.exp(-r * T) * norm.cdf(-d2) / 100)


def compute_greeks_for_chain(
    chain_df: pd.DataFrame,
    spot: float,
    r: float = 0.05,
) -> pd.DataFrame:
    """
    Vectorized Greeks calculation for a full options chain DataFrame.

    Args:
        chain_df: DataFrame with columns: strike, optionType,
                  impliedVolatility, time_to_expiry
        spot: current spot price of the underlying
        r: risk-free rate (default 5%)

    Returns:
        chain_df with delta, gamma, theta, vega, rho columns added.
    """
    df = chain_df.copy()

    # vectorized calculation — apply row by row (fast enough for options chains)
    greeks_rows = []
    for _, row in df.iterrows():
        K = row["strike"]
        T = row.get("time_to_expiry", 0.1)
        sigma = row.get("impliedVolatility", 0.3)
        opt_type = row.get("optionType", "call")

        if pd.isna(sigma) or sigma <= 0:
            sigma = 0.3  # fallback IV

        greeks_rows.append({
            "delta": delta(spot, K, T, r, sigma, opt_type),
            "gamma": gamma(spot, K, T, r, sigma),
            "theta": theta(spot, K, T, r, sigma, opt_type),
            "vega": vega(spot, K, T, r, sigma),
            "rho": rho(spot, K, T, r, sigma, opt_type),
        })

    greeks_df = pd.DataFrame(greeks_rows, index=df.index)
    return pd.concat([df, greeks_df], axis=1)
