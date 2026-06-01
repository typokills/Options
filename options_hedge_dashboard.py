"""
options_hedge_dashboard.py

Streamlit dashboard for options hedge selection using Yahoo Finance data.

Run:
    pip install streamlit yfinance pandas numpy scipy plotly
    streamlit run options_hedge_dashboard.py

Purpose:
    Research-only dashboard to compare listed option implied vols versus a fitted IV curve,
    estimate hedge cost, and visualize hedge payoff/effective hedge percentage under
    underlying price moves.

Disclaimer:
    This tool is for research and education only. It is not investment advice.

TODO:
    - Check how Bloomberg calculates listed option delta and align assumptions where useful.
    - Validate delta-adjusted hedge sizing against broker/platform analytics.
    - Add explicit handling for American exercise and discrete dividends if needed.
    - Add exportable hedge summary for selected option and sizing assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.interpolate import UnivariateSpline


CONTRACT_MULTIPLIER = 100
DEFAULT_TICKER = "SPY"


# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------

@dataclass
class SelectedOption:
    strike: float
    option_type: Literal["calls", "puts"]
    mid: float
    bid: float
    ask: float
    implied_volatility: float
    fitted_iv: Optional[float]
    iv_residual: Optional[float]
    volume: Optional[float]
    open_interest: Optional[float]


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def get_ticker_object(ticker: str) -> yf.Ticker:
    """Create a Yahoo Finance ticker object."""
    return yf.Ticker(ticker.upper().strip())


@st.cache_data(ttl=300, show_spinner=False)
def get_spot_price(ticker: str) -> float:
    """
    Pull current or latest available spot price.

    yfinance fast_info is usually quickest. Fall back to recent close if unavailable.
    """
    tk = yf.Ticker(ticker.upper().strip())

    try:
        price = tk.fast_info.get("last_price", None)
        if price is not None and np.isfinite(price) and price > 0:
            return float(price)
    except Exception:
        pass

    hist = tk.history(period="5d", interval="1d", auto_adjust=False)
    if hist.empty or "Close" not in hist.columns:
        raise ValueError(f"Unable to retrieve spot price for {ticker}.")

    close = hist["Close"].dropna()
    if close.empty:
        raise ValueError(f"Unable to retrieve valid close price for {ticker}.")

    return float(close.iloc[-1])


@st.cache_data(ttl=300, show_spinner=False)
def get_expiries(ticker: str) -> list[str]:
    """Return available Yahoo option expiry dates."""
    tk = yf.Ticker(ticker.upper().strip())
    expiries = list(tk.options)
    return expiries


@st.cache_data(ttl=300, show_spinner=False)
def get_option_chain(ticker: str, expiry: str, option_type: str) -> pd.DataFrame:
    """Pull option chain for the selected expiry and option type."""
    tk = yf.Ticker(ticker.upper().strip())
    chain = tk.option_chain(expiry)

    if option_type == "calls":
        df = chain.calls.copy()
    else:
        df = chain.puts.copy()

    df["option_type"] = option_type
    df["expiry"] = expiry
    return df


# --------------------------------------------------------------------------------------
# Cleaning and analytics
# --------------------------------------------------------------------------------------

def calculate_dte(expiry: str) -> int:
    """Calculate calendar days to expiry."""
    expiry_date = datetime.strptime(expiry, "%Y-%m-%d").date()
    return max((expiry_date - date.today()).days, 0)


def clean_option_chain(
    raw: pd.DataFrame,
    spot: float,
    remove_zero_bid_ask: bool = True,
    max_bid_ask_pct: Optional[float] = None,
    min_open_interest: int = 0,
    min_volume: int = 0,
) -> pd.DataFrame:
    """
    Clean option chain and add useful columns.

    - mid = average of bid and ask where both are available
    - moneyness = strike / spot
    - notional_per_contract = strike * multiplier
    - bid_ask_spread_pct = (ask - bid) / mid
    """
    if raw.empty:
        return raw.copy()

    df = raw.copy()

    needed = ["strike", "bid", "ask", "impliedVolatility"]
    for col in needed:
        if col not in df.columns:
            df[col] = np.nan

    numeric_cols = [
        "strike",
        "bid",
        "ask",
        "lastPrice",
        "impliedVolatility",
        "volume",
        "openInterest",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["strike", "impliedVolatility"])
    df = df[df["impliedVolatility"] > 0]

    if remove_zero_bid_ask:
        df = df[(df["bid"] > 0) & (df["ask"] > 0)]

    df["mid"] = np.where(
        (df["bid"] > 0) & (df["ask"] > 0),
        (df["bid"] + df["ask"]) / 2.0,
        df.get("lastPrice", np.nan),
    )

    df = df.dropna(subset=["mid"])
    df = df[df["mid"] > 0]

    df["moneyness"] = df["strike"] / spot
    df["notional_per_contract"] = df["strike"] * CONTRACT_MULTIPLIER
    df["dollar_delta_proxy_per_contract"] = spot * CONTRACT_MULTIPLIER

    df["bid_ask_spread"] = df["ask"] - df["bid"]
    df["bid_ask_spread_pct"] = np.where(
        df["mid"] > 0,
        df["bid_ask_spread"] / df["mid"],
        np.nan,
    )

    if "openInterest" in df.columns:
        df = df[df["openInterest"].fillna(0) >= min_open_interest]

    if "volume" in df.columns:
        df = df[df["volume"].fillna(0) >= min_volume]

    if max_bid_ask_pct is not None:
        df = df[df["bid_ask_spread_pct"].fillna(np.inf) <= max_bid_ask_pct]

    return df.sort_values("strike").reset_index(drop=True)


def get_option_filter_diagnostics(
    raw: pd.DataFrame,
    remove_zero_bid_ask: bool,
    max_bid_ask_pct: Optional[float],
    min_open_interest: int,
    min_volume: int,
) -> pd.DataFrame:
    """Return row counts after each option-chain cleaning step."""
    diagnostics: list[dict[str, object]] = []

    def add_step(step: str, rows: int) -> None:
        diagnostics.append({"Filter step": step, "Rows remaining": rows})

    df = raw.copy()
    add_step("Raw option chain", len(df))

    needed = ["strike", "bid", "ask", "impliedVolatility"]
    for col in needed:
        if col not in df.columns:
            df[col] = np.nan

    numeric_cols = [
        "strike",
        "bid",
        "ask",
        "lastPrice",
        "impliedVolatility",
        "volume",
        "openInterest",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["strike", "impliedVolatility"])
    df = df[df["impliedVolatility"] > 0]
    add_step("Valid strike and IV", len(df))

    if remove_zero_bid_ask:
        df = df[(df["bid"] > 0) & (df["ask"] > 0)]
        add_step("Positive bid and ask", len(df))

    df["mid"] = np.where(
        (df["bid"] > 0) & (df["ask"] > 0),
        (df["bid"] + df["ask"]) / 2.0,
        df.get("lastPrice", np.nan),
    )
    df = df.dropna(subset=["mid"])
    df = df[df["mid"] > 0]
    add_step("Positive mid price", len(df))

    df["bid_ask_spread"] = df["ask"] - df["bid"]
    df["bid_ask_spread_pct"] = np.where(
        df["mid"] > 0,
        df["bid_ask_spread"] / df["mid"],
        np.nan,
    )

    if "openInterest" in df.columns:
        df = df[df["openInterest"].fillna(0) >= min_open_interest]
        add_step(f"Open interest >= {min_open_interest}", len(df))

    if "volume" in df.columns:
        df = df[df["volume"].fillna(0) >= min_volume]
        add_step(f"Volume >= {min_volume}", len(df))

    if max_bid_ask_pct is not None:
        df = df[df["bid_ask_spread_pct"].fillna(np.inf) <= max_bid_ask_pct]
        add_step(f"Bid-ask spread <= {max_bid_ask_pct:.0%} of mid", len(df))

    return pd.DataFrame(diagnostics)


def fit_iv_curve(
    df: pd.DataFrame,
    smoothing: float = 0.002,
    min_points: int = 6,
) -> pd.DataFrame:
    """
    Fit a smooth IV curve.

    Uses UnivariateSpline when enough observations are available.
    Falls back to polynomial fit for sparse data.
    """
    out = df.copy()

    if out.empty or len(out) < 3:
        out["fitted_iv"] = np.nan
        out["iv_residual"] = np.nan
        return out

    fit_df = out[["strike", "impliedVolatility"]].dropna().sort_values("strike")
    fit_df = fit_df.groupby("strike", as_index=False)["impliedVolatility"].median()

    x = fit_df["strike"].to_numpy(dtype=float)
    y = fit_df["impliedVolatility"].to_numpy(dtype=float)

    if len(x) < 3:
        out["fitted_iv"] = np.nan
        out["iv_residual"] = np.nan
        return out

    try:
        if len(x) >= min_points:
            # Scale smoothing by sample length to keep behavior stable across chains.
            spline = UnivariateSpline(x, y, s=smoothing * len(x))
            fitted = spline(out["strike"].to_numpy(dtype=float))
        else:
            degree = min(2, len(x) - 1)
            coeffs = np.polyfit(x, y, deg=degree)
            fitted = np.polyval(coeffs, out["strike"].to_numpy(dtype=float))

        fitted = np.maximum(fitted, 0.0001)
        out["fitted_iv"] = fitted
        out["iv_residual"] = out["impliedVolatility"] - out["fitted_iv"]

    except Exception:
        out["fitted_iv"] = np.nan
        out["iv_residual"] = np.nan

    return out


def calculate_cost_metrics(
    selected_mid: float,
    contracts: int,
    portfolio_notional: float,
    hedge_pct: float,
    delta_adjusted_notional_per_contract: Optional[float],
    option_delta: Optional[float],
) -> dict[str, float]:
    """Calculate option premium and hedge cost metrics."""
    total_premium = selected_mid * CONTRACT_MULTIPLIER * contracts
    amount_hedged = portfolio_notional * hedge_pct
    actual_hedged_notional = (
        contracts * delta_adjusted_notional_per_contract
        if delta_adjusted_notional_per_contract is not None
        else np.nan
    )

    cost_bps_total_notional = (
        total_premium / portfolio_notional * 10_000 if portfolio_notional > 0 else np.nan
    )
    cost_pct_hedged_amount = (
        total_premium / amount_hedged if amount_hedged > 0 else np.nan
    )

    return {
        "selected_mid": selected_mid,
        "total_premium": total_premium,
        "amount_hedged": amount_hedged,
        "option_delta": option_delta,
        "delta_adjusted_notional_per_contract": delta_adjusted_notional_per_contract,
        "actual_hedged_notional": actual_hedged_notional,
        "actual_hedge_pct": (
            actual_hedged_notional / portfolio_notional
            if portfolio_notional > 0 and np.isfinite(actual_hedged_notional)
            else np.nan
        ),
        "cost_bps_total_notional": cost_bps_total_notional,
        "cost_pct_hedged_amount": cost_pct_hedged_amount,
        "approx_notional_protected": actual_hedged_notional,
    }


def normal_cdf(value: float) -> float:
    """Calculate the standard normal CDF."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def black_scholes_delta(
    spot: float,
    strike: float,
    dte: int,
    implied_volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: Literal["calls", "puts"],
) -> Optional[float]:
    """Calculate Black-Scholes delta from option-chain IV."""
    if (
        spot <= 0
        or strike <= 0
        or dte <= 0
        or implied_volatility <= 0
        or not np.isfinite(implied_volatility)
    ):
        return None

    time_to_expiry = dte / 365.0
    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * implied_volatility ** 2) * time_to_expiry
    ) / (implied_volatility * math.sqrt(time_to_expiry))
    carry_discount = math.exp(-dividend_yield * time_to_expiry)

    if option_type == "calls":
        return carry_discount * normal_cdf(d1)

    return carry_discount * (normal_cdf(d1) - 1.0)


def calculate_delta_adjusted_notional_per_contract(
    option_delta: Optional[float],
    spot: float,
) -> Optional[float]:
    """Calculate absolute delta-adjusted notional per listed option contract."""
    if option_delta is None or not np.isfinite(option_delta) or spot <= 0:
        return None

    return abs(option_delta) * spot * CONTRACT_MULTIPLIER


def calculate_contracts_for_delta_hedge(
    portfolio_notional: float,
    hedge_pct: float,
    delta_adjusted_notional_per_contract: Optional[float],
) -> int:
    """Calculate contracts needed to meet a delta-adjusted hedge target."""
    target_notional = portfolio_notional * hedge_pct
    if (
        target_notional <= 0
        or delta_adjusted_notional_per_contract is None
        or delta_adjusted_notional_per_contract <= 0
    ):
        return 0

    return int(math.ceil(target_notional / delta_adjusted_notional_per_contract))


def format_optional_number(value: Optional[float], fmt: str) -> str:
    """Format a number or show N/A when unavailable."""
    if value is None or not np.isfinite(value):
        return "N/A"
    return format(value, fmt)


def parse_portfolio_notional(value: str) -> Optional[float]:
    """Parse a comma-formatted portfolio notional input."""
    try:
        parsed = float(value.replace(",", "").strip())
    except ValueError:
        return None

    if not np.isfinite(parsed) or parsed <= 0:
        return None

    return parsed


def option_payoff_at_expiry(
    terminal_prices: np.ndarray,
    strike: float,
    option_type: Literal["calls", "puts"],
) -> np.ndarray:
    """Intrinsic payoff at expiry per share."""
    if option_type == "calls":
        return np.maximum(terminal_prices - strike, 0.0)
    return np.maximum(strike - terminal_prices, 0.0)


def hedge_effectiveness_simulation(
    spot: float,
    strike: float,
    option_type: Literal["calls", "puts"],
    selected_mid: float,
    contracts: int,
    portfolio_notional: float,
    hedge_pct_target: float,
    move_min: float = -0.40,
    move_max: float = 0.40,
    n: int = 161,
) -> pd.DataFrame:
    """
    Simulate payoff and effective hedge percentage across underlying price moves.

    For puts:
        Portfolio loss under downside move is approximated as notional * abs(move).
        Effective hedge percentage = option payoff / portfolio loss.

    For calls:
        Portfolio upside exposure to hedge is approximated as notional * positive move.
        Effective hedge percentage = option payoff / portfolio move exposure.

    This keeps the chart intuitive for both puts and calls.
    """
    moves = np.linspace(move_min, move_max, n)
    terminal_prices = spot * (1.0 + moves)

    gross_payoff_per_share = option_payoff_at_expiry(terminal_prices, strike, option_type)
    net_payoff_per_share = gross_payoff_per_share - selected_mid

    gross_payoff_total = gross_payoff_per_share * CONTRACT_MULTIPLIER * contracts
    net_payoff_total = net_payoff_per_share * CONTRACT_MULTIPLIER * contracts

    if option_type == "puts":
        exposure_at_risk = portfolio_notional * np.maximum(-moves, 0.0)
    else:
        exposure_at_risk = portfolio_notional * np.maximum(moves, 0.0)

    effective_hedge_pct_gross = np.where(
        exposure_at_risk > 0,
        gross_payoff_total / exposure_at_risk,
        np.nan,
    )
    effective_hedge_pct_net = np.where(
        exposure_at_risk > 0,
        net_payoff_total / exposure_at_risk,
        np.nan,
    )

    target_amount = portfolio_notional * hedge_pct_target

    return pd.DataFrame(
        {
            "underlying_move_pct": moves,
            "terminal_price": terminal_prices,
            "gross_payoff_total": gross_payoff_total,
            "net_payoff_total": net_payoff_total,
            "gross_payoff_pct_notional": gross_payoff_total / portfolio_notional,
            "net_payoff_pct_notional": net_payoff_total / portfolio_notional,
            "effective_hedge_pct_gross": effective_hedge_pct_gross,
            "effective_hedge_pct_net": effective_hedge_pct_net,
            "target_hedged_amount": target_amount,
        }
    )


# --------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------

def plot_iv_curve(
    df: pd.DataFrame,
    selected_strike: float,
    spot: float,
    cheap_threshold: float,
) -> go.Figure:
    """Plot actual IV dots and fitted IV curve."""
    fig = go.Figure()

    if df.empty:
        fig.update_layout(title="No option data available")
        return fig

    plot_df = df.sort_values("strike").copy()

    if "openInterest" in plot_df.columns and plot_df["openInterest"].notna().any():
        oi = plot_df["openInterest"].fillna(0)
        if (oi > 0).any():
            fig.add_trace(
                go.Bar(
                    x=plot_df["strike"],
                    y=oi,
                    name="Open interest",
                    marker_color="rgba(107, 114, 128, 0.22)",
                    hovertemplate=(
                        "Strike: %{x:.2f}<br>"
                        "Open interest: %{y:,.0f}<extra></extra>"
                    ),
                    yaxis="y2",
                )
            )

    # Classify residuals.
    plot_df["iv_label"] = "Near fitted curve"
    plot_df.loc[plot_df["iv_residual"] <= -cheap_threshold, "iv_label"] = "Cheap IV vs fit"
    plot_df.loc[plot_df["iv_residual"] >= cheap_threshold, "iv_label"] = "Rich IV vs fit"

    for label in ["Cheap IV vs fit", "Near fitted curve", "Rich IV vs fit"]:
        sub = plot_df[plot_df["iv_label"] == label]
        if sub.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=sub["strike"],
                y=sub["impliedVolatility"],
                mode="markers",
                name=label,
                customdata=np.stack(
                    [
                        sub["mid"],
                        sub["iv_residual"],
                        sub.get("volume", pd.Series(index=sub.index, dtype=float)).fillna(0),
                        sub.get("openInterest", pd.Series(index=sub.index, dtype=float)).fillna(0),
                        sub["bid_ask_spread_pct"].fillna(np.nan),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "Strike: %{x:.2f}<br>"
                    "Actual IV: %{y:.2%}<br>"
                    "Mid: %{customdata[0]:.2f}<br>"
                    "IV residual: %{customdata[1]:.2%}<br>"
                    "Volume: %{customdata[2]:,.0f}<br>"
                    "Open interest: %{customdata[3]:,.0f}<br>"
                    "Bid-ask % mid: %{customdata[4]:.1%}<extra></extra>"
                ),
            )
        )

    if "fitted_iv" in plot_df.columns and plot_df["fitted_iv"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=plot_df["strike"],
                y=plot_df["fitted_iv"],
                mode="lines",
                name="Fitted IV curve",
                hovertemplate="Strike: %{x:.2f}<br>Fitted IV: %{y:.2%}<extra></extra>",
            )
        )

    fig.add_vline(
        x=selected_strike,
        line_dash="dash",
        line_color="#2563EB",
        annotation_text="Selected strike",
        annotation_position="top",
    )
    fig.add_vline(
        x=spot,
        line_dash="dot",
        line_color="red",
        annotation_text="Spot",
        annotation_position="bottom",
    )

    strikes = plot_df["strike"].dropna().to_numpy(dtype=float)
    tick_count = min(12, len(strikes))
    if tick_count > 0:
        tick_idx = np.linspace(0, len(strikes) - 1, tick_count, dtype=int)
        tick_vals = np.unique(strikes[tick_idx])
        tick_text = [f"{strike:,.0f}<br>{strike / spot:.1%}" for strike in tick_vals]
    else:
        tick_vals = None
        tick_text = None

    fig.update_layout(
        title="Implied Volatility Smile / Skew",
        xaxis=dict(
            title="Strike price<br>Moneyness",
            tickmode="array" if tick_vals is not None else "auto",
            tickvals=tick_vals,
            ticktext=tick_text,
        ),
        yaxis=dict(
            title="Implied volatility",
            tickformat=".1%",
        ),
        yaxis2=dict(
            title="Open interest",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
        ),
        legend_title_text="IV classification",
        hovermode="closest",
        height=600,
        bargap=0.05,
    )

    return fig


def plot_hedge_effectiveness(
    sim: pd.DataFrame,
    option_type: str,
    hedge_pct_target: Optional[float] = None,
    target_marker_moves: Optional[np.ndarray] = None,
    selected_target_move: Optional[float] = None,
) -> go.Figure:
    """Plot hedge payoff and effective hedge percentage versus underlying price move."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=sim["underlying_move_pct"],
            y=sim["gross_payoff_pct_notional"],
            mode="lines",
            name="Gross option payoff / portfolio notional",
            hovertemplate="Move: %{x:.1%}<br>Gross payoff: %{y:.2%}<extra></extra>",
            yaxis="y1",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim["underlying_move_pct"],
            y=sim["net_payoff_pct_notional"],
            mode="lines",
            name="Net option payoff / portfolio notional",
            hovertemplate="Move: %{x:.1%}<br>Net payoff: %{y:.2%}<extra></extra>",
            yaxis="y1",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim["underlying_move_pct"],
            y=sim["effective_hedge_pct_gross"],
            mode="lines",
            name="Effective hedge % gross",
            hovertemplate="Move: %{x:.1%}<br>Effective hedge: %{y:.1%}<extra></extra>",
            yaxis="y2",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim["underlying_move_pct"],
            y=sim["effective_hedge_pct_net"],
            mode="lines",
            name="Effective hedge % net of premium",
            hovertemplate="Move: %{x:.1%}<br>Effective hedge net: %{y:.1%}<extra></extra>",
            yaxis="y2",
        )
    )

    if hedge_pct_target is not None:
        if target_marker_moves is None:
            target_marker_moves = (
                np.array([-0.40, -0.30, -0.20, -0.10])
                if option_type == "puts"
                else np.array([0.10, 0.20, 0.30, 0.40])
            )
        fig.add_trace(
            go.Scatter(
                x=sim["underlying_move_pct"],
                y=np.full(len(sim), hedge_pct_target),
                mode="lines",
                name="Hedge percentage target",
                line=dict(dash="dash", color="#4B5563"),
                hovertemplate="Move: %{x:.1%}<br>Hedge target: %{y:.1%}<extra></extra>",
                yaxis="y2",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=target_marker_moves,
                y=np.full(len(target_marker_moves), hedge_pct_target),
                mode="markers",
                name="Target markers",
                marker=dict(symbol="triangle-down", size=9, color="#4B5563"),
                hovertemplate="Move: %{x:.0%}<br>Hedge target: %{y:.1%}<extra></extra>",
                yaxis="y2",
            )
        )
        if selected_target_move is not None:
            fig.add_trace(
                go.Scatter(
                    x=[selected_target_move],
                    y=[hedge_pct_target],
                    mode="markers",
                    name="Selected target move",
                    marker=dict(symbol="diamond", size=12, color="red"),
                    hovertemplate="Move: %{x:.0%}<br>Hedge target: %{y:.1%}<extra></extra>",
                    yaxis="y2",
                )
            )

    fig.add_hline(y=0, line_dash="dot")
    fig.add_vline(x=0, line_dash="dot")

    relevant_side = "downside" if option_type == "puts" else "upside"

    fig.update_layout(
        title=f"Hedge Effectiveness Across Underlying Price Moves ({relevant_side} focus)",
        xaxis=dict(title="Underlying price move", tickformat=".0%"),
        yaxis=dict(
            title="Option payoff / portfolio notional",
            tickformat=".1%",
            side="left",
        ),
        yaxis2=dict(
            title="Effective hedge percentage",
            tickformat=".0%",
            overlaying="y",
            side="right",
        ),
        hovermode="x unified",
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    return fig


def calculate_multileg_payoff(
    legs: pd.DataFrame,
    spot: float,
    move_min: float = -0.40,
    move_max: float = 0.40,
    n: int = 161,
) -> pd.DataFrame:
    """Calculate total expiry payoff for an editable multi-leg option structure."""
    moves = np.linspace(move_min, move_max, n)
    terminal_prices = spot * (1.0 + moves)
    total_payoff = np.zeros_like(terminal_prices, dtype=float)

    for _, leg in legs.iterrows():
        side_multiplier = 1.0 if leg["side"] == "Long" else -1.0
        intrinsic = option_payoff_at_expiry(
            terminal_prices,
            float(leg["strike"]),
            leg["option_type"],
        )
        leg_payoff = (
            side_multiplier
            * (intrinsic - float(leg["premium"]))
            * CONTRACT_MULTIPLIER
            * int(leg["contracts"])
        )
        total_payoff += leg_payoff

    return pd.DataFrame(
        {
            "underlying_move_pct": moves,
            "terminal_price": terminal_prices,
            "total_payoff": total_payoff,
        }
    )


def calculate_multileg_total_premium(legs: pd.DataFrame) -> float:
    """Calculate net premium outlay for included option legs."""
    total_premium = 0.0
    for _, leg in legs.iterrows():
        side_multiplier = 1.0 if leg["side"] == "Long" else -1.0
        total_premium += (
            side_multiplier
            * float(leg["premium"])
            * CONTRACT_MULTIPLIER
            * int(leg["contracts"])
        )

    return total_premium


def plot_multileg_payoff(payoff: pd.DataFrame) -> go.Figure:
    """Plot total payoff for the included option legs."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=payoff["underlying_move_pct"],
            y=payoff["total_payoff"],
            mode="lines",
            name="Total payoff",
            hovertemplate=(
                "Move: %{x:.1%}<br>"
                "Terminal price: %{customdata:,.2f}<br>"
                "Total payoff: $%{y:,.0f}<extra></extra>"
            ),
            customdata=payoff["terminal_price"],
        )
    )
    fig.add_hline(y=0, line_dash="dot")
    fig.add_vline(x=0, line_dash="dot")
    fig.update_layout(
        title="Dynamic Multi-Leg Payoff at Expiry",
        xaxis=dict(title="Underlying price move", tickformat=".0%"),
        yaxis=dict(title="Total payoff", tickprefix="$", separatethousands=True),
        hovermode="x unified",
        height=520,
    )
    return fig


def render_payoff_legs_editor(
    selected: SelectedOption,
    contracts: int,
    expiry: str,
) -> pd.DataFrame:
    """Render editable payoff legs and return valid included rows."""
    base_rows = [
        {
            "Include": True,
            "side": "Long",
            "option_type": selected.option_type,
            "strike": selected.strike,
            "contracts": contracts,
            "premium": selected.mid,
        }
    ]
    base_rows.extend(
        {
            "Include": False,
            "side": "Long",
            "option_type": selected.option_type,
            "strike": np.nan,
            "contracts": 0,
            "premium": np.nan,
        }
        for _ in range(4)
    )

    edited = st.data_editor(
        pd.DataFrame(base_rows),
        width="stretch",
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Include": st.column_config.CheckboxColumn("Include"),
            "side": st.column_config.SelectboxColumn(
                "Side",
                options=["Long", "Short"],
                required=True,
            ),
            "option_type": st.column_config.SelectboxColumn(
                "Option type",
                options=["puts", "calls"],
                required=True,
            ),
            "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "contracts": st.column_config.NumberColumn(
                "Contracts",
                min_value=0,
                step=1,
                format="%d",
            ),
            "premium": st.column_config.NumberColumn(
                "Premium",
                min_value=0.0,
                step=0.01,
                format="%.2f",
            ),
        },
        key=f"payoff_legs_{expiry}_{selected.option_type}_{selected.strike}_{contracts}",
    )

    included = edited[edited["Include"]].copy()
    required_cols = ["side", "option_type", "strike", "contracts", "premium"]
    valid_mask = included[required_cols].notna().all(axis=1)
    valid_mask &= included["contracts"] > 0
    valid_mask &= included["premium"] >= 0
    invalid_count = len(included) - int(valid_mask.sum())
    if invalid_count:
        st.warning(
            f"{invalid_count} included payoff leg has incomplete or invalid data. "
            "Included legs require strike, premium, and contracts greater than 0. "
            "Invalid leg values are treated as N/A and excluded from the payoff chart."
        )

    return included[valid_mask].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------------------

def render_header() -> None:
    st.set_page_config(
        page_title="Options Hedge Selection Dashboard",
        page_icon="📉",
        layout="wide",
    )

    st.title("Options Hedge Selection Dashboard")
    st.caption(
        "Research-only tool using Yahoo Finance option-chain data. "
        "Compares actual implied vols versus a fitted IV curve and estimates hedge cost/effectiveness."
    )


def render_sidebar() -> dict:
    """Render dashboard controls."""
    st.sidebar.header("Inputs")

    ticker = st.sidebar.text_input("Ticker", value=DEFAULT_TICKER).upper().strip()
    option_type = st.sidebar.radio("Option type", ["puts", "calls"], horizontal=True)

    portfolio_notional_text = st.sidebar.text_input(
        "Portfolio notional amount",
        value=f"{1_000_000:,.2f}",
    )
    portfolio_notional = parse_portfolio_notional(portfolio_notional_text)
    if portfolio_notional is None:
        st.sidebar.error("Portfolio notional amount must be a positive number.")

    expiry, dte = choose_expiry(ticker) if ticker else (None, None)

    hedge_key = "hedge_pct_target_input"
    target_move_options = list(range(20, -21, -5))
    default_target_move = -5 if option_type == "puts" else 5
    toggle_key = "target_move_pct_toggle"
    input_key = "target_move_pct_input"
    option_type_key = "target_move_option_type"
    option_type_changed = st.session_state.get(option_type_key) != option_type
    if option_type_changed:
        st.session_state[option_type_key] = option_type
        st.session_state[toggle_key] = default_target_move
        st.session_state[input_key] = default_target_move
        st.session_state[hedge_key] = abs(default_target_move)
    elif toggle_key not in st.session_state:
        st.session_state[toggle_key] = default_target_move
    if input_key not in st.session_state:
        st.session_state[input_key] = default_target_move
    if hedge_key not in st.session_state:
        st.session_state[hedge_key] = abs(st.session_state[input_key])

    hedge_pct_input = st.sidebar.slider(
        "Delta-adjusted hedge exposure target",
        min_value=0,
        max_value=100,
        step=1,
        format="%d%%",
        key=hedge_key,
    )
    hedge_pct = hedge_pct_input / 100.0

    def sync_target_move_from_toggle() -> None:
        selected_move = st.session_state[toggle_key]
        st.session_state[input_key] = selected_move
        st.session_state[hedge_key] = abs(selected_move)

    def sync_target_move_from_input() -> None:
        rounded = int(round(st.session_state[input_key] / 5.0) * 5)
        rounded = min(20, max(-20, rounded))
        st.session_state[input_key] = rounded
        st.session_state[toggle_key] = rounded
        st.session_state[hedge_key] = abs(rounded)

    st.sidebar.segmented_control(
        "Target move marker / hedge % quick set",
        target_move_options,
        format_func=lambda value: f"{value:+d}%",
        key=toggle_key,
        on_change=sync_target_move_from_toggle,
    )
    st.sidebar.number_input(
        "Target move marker keyboard input (%)",
        min_value=-20,
        max_value=20,
        step=5,
        key=input_key,
        on_change=sync_target_move_from_input,
    )
    target_marker_move_pct = st.session_state[input_key] / 100.0
    strike_selector_container = st.sidebar.container()
    rate_inputs_container = st.sidebar.container()

    st.sidebar.divider()
    st.sidebar.subheader("Liquidity and fitting filters")

    remove_zero_bid_ask = st.sidebar.checkbox("Remove zero bid/ask options", value=True)

    max_bid_ask_pct = st.sidebar.slider(
        "Maximum bid-ask spread as % of mid",
        min_value=0.05,
        max_value=2.00,
        value=0.75,
        step=0.05,
        format="%.0f%%",
    )

    min_open_interest = st.sidebar.number_input(
        "Minimum open interest",
        min_value=0,
        value=0,
        step=10,
    )

    min_volume = st.sidebar.number_input(
        "Minimum volume",
        min_value=0,
        value=0,
        step=10,
    )

    smoothing = st.sidebar.slider(
        "IV curve smoothing",
        min_value=0.000,
        max_value=0.050,
        value=0.002,
        step=0.001,
        format="%.3f",
    )

    cheap_threshold = st.sidebar.slider(
        "IV residual threshold",
        min_value=0.005,
        max_value=0.100,
        value=0.020,
        step=0.005,
        format="%.3f IV",
    )

    return {
        "ticker": ticker,
        "option_type": option_type,
        "expiry": expiry,
        "dte": dte,
        "strike_selector_container": strike_selector_container,
        "rate_inputs_container": rate_inputs_container,
        "portfolio_notional": portfolio_notional,
        "hedge_pct": hedge_pct,
        "target_marker_move_pct": target_marker_move_pct,
        "remove_zero_bid_ask": remove_zero_bid_ask,
        "max_bid_ask_pct": max_bid_ask_pct,
        "min_open_interest": int(min_open_interest),
        "min_volume": int(min_volume),
        "smoothing": smoothing,
        "cheap_threshold": cheap_threshold,
    }


def choose_expiry(ticker: str) -> Tuple[Optional[str], Optional[int]]:
    """Render expiry selector after retrieving available expiries."""
    try:
        expiries = get_expiries(ticker)
    except Exception as exc:
        st.error(f"Could not retrieve option expiries for {ticker}: {exc}")
        return None, None

    if not expiries:
        st.error(f"No listed option expiries found for {ticker}.")
        return None, None

    dte_map = {exp: calculate_dte(exp) for exp in expiries}
    labels = [f"{exp} | {dte_map[exp]} DTE" for exp in expiries]
    label_to_expiry = dict(zip(labels, expiries))

    quick_dte = st.sidebar.radio(
        "Quick DTE",
        ["Manual", "1M", "3M", "6M"],
        horizontal=True,
    )
    target_dte_map = {"1M": 30, "3M": 90, "6M": 180}
    if quick_dte in target_dte_map:
        target_dte = target_dte_map[quick_dte]
        expiry = min(expiries, key=lambda exp: abs(dte_map[exp] - target_dte))
        dte = dte_map[expiry]
        st.sidebar.caption(f"Using closest listed expiry: {expiry} | {dte} DTE")
        return expiry, dte
    else:
        selected_label = st.sidebar.selectbox("Expiry / DTE", labels, index=0)
        expiry = label_to_expiry[selected_label]
        dte = dte_map[expiry]
        return expiry, dte


def choose_strike(df: pd.DataFrame, spot: float, container=None) -> Optional[float]:
    """Render chosen strike selector."""
    if df.empty:
        return None

    strikes = sorted(df["strike"].dropna().unique().tolist())
    if not strikes:
        return None

    strike_values = np.array(strikes, dtype=float)
    ui = container if container is not None else st.sidebar
    quick_moneyness = ui.segmented_control(
        "Quick strike moneyness",
        list(range(10, -11, -1)),
        default=0,
        format_func=lambda value: f"{value:+d}%",
    )
    target_strike = spot * (1.0 + quick_moneyness / 100.0)
    strike_idx = int(np.argmin(np.abs(strike_values - target_strike)))
    strike_key = "chosen_option_strike"
    quick_key = "chosen_option_strike_quick_moneyness"
    if (
        st.session_state.get(quick_key) != quick_moneyness
        or st.session_state.get(strike_key) not in strikes
    ):
        st.session_state[strike_key] = strikes[strike_idx]
        st.session_state[quick_key] = quick_moneyness

    selected_strike = ui.selectbox(
        "Chosen option strike",
        strikes,
        index=strike_idx,
        format_func=lambda x: f"{x:,.2f} ({x / spot:.1%})",
        key=strike_key,
    )

    return float(selected_strike)


def render_rate_inputs(container=None) -> Tuple[float, float]:
    """Render rate inputs after strike selection."""
    ui = container if container is not None else st.sidebar
    risk_free_rate = ui.number_input(
        "Risk-free rate",
        min_value=-0.05,
        max_value=0.25,
        value=0.04,
        step=0.0025,
        format="%.4f",
    )

    dividend_yield = ui.number_input(
        "Dividend yield",
        min_value=0.0,
        max_value=0.25,
        value=0.00,
        step=0.0025,
        format="%.4f",
    )

    return risk_free_rate, dividend_yield


def selected_option_from_row(row: pd.Series, option_type: str) -> SelectedOption:
    """Build a selected option object from an option-chain row."""
    return SelectedOption(
        strike=float(row["strike"]),
        option_type=option_type,
        mid=float(row["mid"]),
        bid=float(row.get("bid", np.nan)),
        ask=float(row.get("ask", np.nan)),
        implied_volatility=float(row.get("impliedVolatility", np.nan)),
        fitted_iv=(
            float(row["fitted_iv"])
            if pd.notna(row.get("fitted_iv", np.nan))
            else None
        ),
        iv_residual=(
            float(row["iv_residual"])
            if pd.notna(row.get("iv_residual", np.nan))
            else None
        ),
        volume=(
            float(row["volume"])
            if pd.notna(row.get("volume", np.nan))
            else None
        ),
        open_interest=(
            float(row["openInterest"])
            if pd.notna(row.get("openInterest", np.nan))
            else None
        ),
    )


def render_hedge_option_selector(
    df: pd.DataFrame,
    default_strike: float,
) -> pd.Series:
    """Display an editable option-chain selector and return the checked row."""
    table = df.reset_index(drop=True).copy()
    default_idx = int(np.argmin(np.abs(table["strike"].to_numpy(dtype=float) - default_strike)))
    table.insert(0, "Select", False)

    cols = [
        "Select",
        "contractSymbol",
        "strike",
        "mid",
        "bid",
        "ask",
        "bid_ask_spread_pct",
        "impliedVolatility",
        "fitted_iv",
        "iv_residual",
        "volume",
        "openInterest",
        "moneyness",
    ]
    cols = [col for col in cols if col in table.columns]
    display = table[cols].copy()

    pct_display_cols = [
        "bid_ask_spread_pct",
        "impliedVolatility",
        "fitted_iv",
        "iv_residual",
    ]
    pct_display_cols = [col for col in pct_display_cols if col in display.columns]
    display[pct_display_cols] = display[pct_display_cols] * 100.0

    edited = st.data_editor(
        display,
        width="stretch",
        hide_index=True,
        disabled=[col for col in display.columns if col != "Select"],
        column_config={
            "Select": st.column_config.CheckboxColumn("Select"),
            "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "mid": st.column_config.NumberColumn("Mid", format="%.2f"),
            "bid": st.column_config.NumberColumn("Bid", format="%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="%.2f"),
            "bid_ask_spread_pct": st.column_config.NumberColumn("Bid-ask % mid", format="%.1f%%"),
            "impliedVolatility": st.column_config.NumberColumn("Actual IV", format="%.2f%%"),
            "fitted_iv": st.column_config.NumberColumn("Fitted IV", format="%.2f%%"),
            "iv_residual": st.column_config.NumberColumn("Actual - fitted IV", format="%.2f%%"),
            "moneyness": st.column_config.NumberColumn("Moneyness", format="%.3f"),
        },
        key="hedge_option_selector",
    )

    selected_positions = edited.index[edited["Select"]].tolist()
    if not selected_positions:
        st.info("No option selected in the table. Using the sidebar strike selection.")
        return table.iloc[default_idx]

    if len(selected_positions) > 1:
        st.info("Multiple options selected. Using the first checked row.")

    return table.iloc[int(selected_positions[0])]


def render_summary_metrics(
    spot: float,
    expiry: str,
    dte: int,
    selected: SelectedOption,
    costs: dict[str, float],
    contracts: int,
) -> None:
    """Display headline dashboard metrics."""
    actual_hedged = costs["actual_hedged_notional"]
    actual_hedged_text = (
        f"${actual_hedged:,.0f}" if np.isfinite(actual_hedged) else "N/A"
    )
    actual_hedge_pct = costs["actual_hedge_pct"]
    actual_hedge_pct_text = (
        f"{actual_hedge_pct:.2%}" if np.isfinite(actual_hedge_pct) else "N/A"
    )
    option_delta = costs["option_delta"]
    option_delta_text = (
        f"{option_delta:.3f}"
        if option_delta is not None and np.isfinite(option_delta)
        else "N/A"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Spot price", f"{spot:,.2f}")
    col1.metric("Selected expiry / DTE", f"{expiry} / {dte}d")

    col2.metric("Selected strike", f"{selected.strike:,.2f}")
    col2.metric("Selected mid price", f"{selected.mid:,.2f}")

    col3.metric("Contracts", f"{contracts:,}")
    col3.metric("Total premium", f"${costs['total_premium']:,.0f}")

    col4.metric("Cost in bps of notional", f"{costs['cost_bps_total_notional']:,.1f} bps")

    st.info(
        f"Approximate option premium outlay: **${costs['total_premium']:,.0f}**. "
        f"Delta-adjusted hedge target: **${costs['amount_hedged']:,.0f}**. "
        f"Auto-calculated contracts cover about "
        f"**{actual_hedged_text}** delta-adjusted notional "
        f"(**{actual_hedge_pct_text}** of portfolio notional). "
        f"Selected option delta: **{option_delta_text}**. "
        f"Reference contract multiplier: **{CONTRACT_MULTIPLIER}**."
    )


def render_mispricing_table(df: pd.DataFrame) -> None:
    """Display ranked IV residual table."""
    if df.empty or "iv_residual" not in df.columns:
        st.warning("No IV residual data available.")
        return

    table = df.copy()
    table["option_buying_candidate"] = table["iv_residual"] < 0
    table["premium_per_contract"] = table["mid"] * CONTRACT_MULTIPLIER

    cols = [
        "contractSymbol",
        "strike",
        "mid",
        "premium_per_contract",
        "bid",
        "ask",
        "bid_ask_spread_pct",
        "impliedVolatility",
        "fitted_iv",
        "iv_residual",
        "volume",
        "openInterest",
        "moneyness",
        "option_buying_candidate",
    ]
    cols = [c for c in cols if c in table.columns]

    table = table[cols].sort_values("iv_residual", ascending=True).reset_index(drop=True)
    pct_display_cols = [
        "bid_ask_spread_pct",
        "impliedVolatility",
        "fitted_iv",
        "iv_residual",
    ]
    pct_display_cols = [col for col in pct_display_cols if col in table.columns]
    table[pct_display_cols] = table[pct_display_cols] * 100.0

    st.subheader("IV Mispricing Ranking")
    st.caption(
        "Negative residual = actual IV is below fitted IV, i.e. potentially cheaper IV for option buyers. "
        "Check liquidity before treating any option as actionable."
    )

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "mid": st.column_config.NumberColumn("Mid", format="%.2f"),
            "premium_per_contract": st.column_config.NumberColumn(
                "Premium / contract", format="$%.0f"
            ),
            "bid": st.column_config.NumberColumn("Bid", format="%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="%.2f"),
            "bid_ask_spread_pct": st.column_config.NumberColumn("Bid-ask % mid", format="%.1f%%"),
            "impliedVolatility": st.column_config.NumberColumn("Actual IV", format="%.2f%%"),
            "fitted_iv": st.column_config.NumberColumn("Fitted IV", format="%.2f%%"),
            "iv_residual": st.column_config.NumberColumn("Actual - fitted IV", format="%.2f%%"),
            "moneyness": st.column_config.NumberColumn("Moneyness", format="%.3f"),
            "option_buying_candidate": st.column_config.CheckboxColumn("Cheap IV vs fit"),
        },
    )


def main() -> None:
    render_header()
    inputs = render_sidebar()

    ticker = inputs["ticker"]

    if not ticker:
        st.warning("Enter a valid ticker.")
        return

    if inputs["portfolio_notional"] is None:
        st.error("Enter a valid portfolio notional amount.")
        return

    expiry = inputs["expiry"]
    dte = inputs["dte"]
    if expiry is None or dte is None:
        return

    with st.spinner("Loading Yahoo Finance data..."):
        try:
            spot = get_spot_price(ticker)
            raw_chain = get_option_chain(ticker, expiry, inputs["option_type"])
        except Exception as exc:
            st.error(f"Could not load Yahoo Finance data for {ticker}: {exc}")
            return

    clean_chain = clean_option_chain(
        raw_chain,
        spot=spot,
        remove_zero_bid_ask=inputs["remove_zero_bid_ask"],
        max_bid_ask_pct=inputs["max_bid_ask_pct"],
        min_open_interest=inputs["min_open_interest"],
        min_volume=inputs["min_volume"],
    )

    if clean_chain.empty:
        st.warning(
            "No options remain after cleaning and liquidity filters. "
            "Relax filters or choose another expiry."
        )
        diagnostics = get_option_filter_diagnostics(
            raw_chain,
            remove_zero_bid_ask=inputs["remove_zero_bid_ask"],
            max_bid_ask_pct=inputs["max_bid_ask_pct"],
            min_open_interest=inputs["min_open_interest"],
            min_volume=inputs["min_volume"],
        )
        st.write("Filter diagnostics:")
        st.dataframe(diagnostics, width="stretch", hide_index=True)
        st.info(
            "Try lowering minimum open interest/volume, increasing maximum bid-ask spread, "
            "unchecking zero bid/ask removal, or selecting a more liquid expiry."
        )
        st.write("Raw chain preview:")
        st.dataframe(raw_chain.head(50), width="stretch")
        return

    fitted_chain = fit_iv_curve(clean_chain, smoothing=inputs["smoothing"])

    selected_strike = choose_strike(
        fitted_chain,
        spot,
        container=inputs["strike_selector_container"],
    )
    if selected_strike is None:
        st.warning("No strikes available after cleaning.")
        return
    inputs["risk_free_rate"], inputs["dividend_yield"] = render_rate_inputs(
        container=inputs["rate_inputs_container"],
    )

    selected_row = fitted_chain.iloc[
        (fitted_chain["strike"] - selected_strike).abs().argsort()[:1]
    ].iloc[0]

    selected = selected_option_from_row(selected_row, inputs["option_type"])

    selected_delta = black_scholes_delta(
        spot=spot,
        strike=selected.strike,
        dte=dte,
        implied_volatility=selected.implied_volatility,
        risk_free_rate=inputs["risk_free_rate"],
        dividend_yield=inputs["dividend_yield"],
        option_type=inputs["option_type"],
    )
    selected_delta_notional = calculate_delta_adjusted_notional_per_contract(
        selected_delta,
        spot,
    )

    contracts = calculate_contracts_for_delta_hedge(
        portfolio_notional=inputs["portfolio_notional"],
        hedge_pct=inputs["hedge_pct"],
        delta_adjusted_notional_per_contract=selected_delta_notional,
    )

    costs = calculate_cost_metrics(
        selected_mid=selected.mid,
        contracts=contracts,
        portfolio_notional=inputs["portfolio_notional"],
        hedge_pct=inputs["hedge_pct"],
        delta_adjusted_notional_per_contract=selected_delta_notional,
        option_delta=selected_delta,
    )

    render_summary_metrics(
        spot=spot,
        expiry=expiry,
        dte=dte,
        selected=selected,
        costs=costs,
        contracts=contracts,
    )

    if contracts == 0 and costs["amount_hedged"] > 0:
        st.warning(
            "Selected option delta-adjusted notional is N/A or zero, so contracts could "
            "not be calculated from the hedge percentage target."
        )

    if selected.iv_residual is not None:
        if selected.iv_residual < 0:
            st.success(
                f"Selected option IV is **{abs(selected.iv_residual):.2%} below** "
                "the fitted curve. This is cheaper versus the fitted smile, subject to liquidity."
            )
        elif selected.iv_residual > 0:
            st.warning(
                f"Selected option IV is **{selected.iv_residual:.2%} above** "
                "the fitted curve. This is richer versus the fitted smile."
            )
        else:
            st.info("Selected option IV is close to the fitted curve.")

    tab1, tab2, tab3 = st.tabs(
        ["IV smile / skew", "Hedge effectiveness", "Option chain table"]
    )

    with tab1:
        fig_iv = plot_iv_curve(
            fitted_chain,
            selected_strike=selected.strike,
            spot=spot,
            cheap_threshold=inputs["cheap_threshold"],
        )
        st.plotly_chart(fig_iv, width="stretch")
        render_mispricing_table(fitted_chain)

    with tab2:
        option_chain_col, payoff_builder_col = st.columns([1.15, 1.0])

        with option_chain_col:
            st.subheader("Option Chain Selector")
            hedge_selected_row = render_hedge_option_selector(
                fitted_chain,
                default_strike=selected.strike,
            )

        hedge_selected = selected_option_from_row(hedge_selected_row, inputs["option_type"])
        hedge_delta = black_scholes_delta(
            spot=spot,
            strike=hedge_selected.strike,
            dte=dte,
            implied_volatility=hedge_selected.implied_volatility,
            risk_free_rate=inputs["risk_free_rate"],
            dividend_yield=inputs["dividend_yield"],
            option_type=inputs["option_type"],
        )
        hedge_delta_notional = calculate_delta_adjusted_notional_per_contract(
            hedge_delta,
            spot,
        )
        hedge_contracts = calculate_contracts_for_delta_hedge(
            portfolio_notional=inputs["portfolio_notional"],
            hedge_pct=inputs["hedge_pct"],
            delta_adjusted_notional_per_contract=hedge_delta_notional,
        )
        diag1, diag2, diag3 = st.columns(3)
        diag1.metric("Selected option delta", format_optional_number(hedge_delta, ".3f"))
        diag2.metric(
            "Delta-adjusted notional / contract",
            (
                f"${format_optional_number(hedge_delta_notional, ',.0f')}"
                if hedge_delta_notional is not None and np.isfinite(hedge_delta_notional)
                else "N/A"
            ),
        )
        diag3.metric("Hedge contracts for chart", f"{hedge_contracts:,}")
        if hedge_contracts == 0 and inputs["hedge_pct"] > 0:
            st.warning(
                "Selected option delta-adjusted notional is N/A or zero, so contracts "
                "could not be calculated from the hedge percentage target. "
                "The hedge effectiveness chart is N/A until a valid delta and contract count are available."
            )

        with payoff_builder_col:
            st.subheader("Multi-Leg Payoff Builder")
            payoff_legs = render_payoff_legs_editor(
                hedge_selected,
                hedge_contracts,
                expiry,
            )
            if payoff_legs.empty:
                st.warning("No valid payoff legs selected. Payoff chart is N/A.")
            else:
                total_payoff_premium = calculate_multileg_total_premium(payoff_legs)
                premium_label = (
                    "Net premium outlay"
                    if total_payoff_premium >= 0
                    else "Net premium credit"
                )
                st.metric(premium_label, f"${abs(total_payoff_premium):,.0f}")

        if hedge_contracts > 0:
            sim = hedge_effectiveness_simulation(
                spot=spot,
                strike=hedge_selected.strike,
                option_type=inputs["option_type"],
                selected_mid=hedge_selected.mid,
                contracts=hedge_contracts,
                portfolio_notional=inputs["portfolio_notional"],
                hedge_pct_target=inputs["hedge_pct"],
            )
            fig_hedge = plot_hedge_effectiveness(
                sim,
                option_type=inputs["option_type"],
                hedge_pct_target=inputs["hedge_pct"],
                target_marker_moves=np.arange(-0.20, 0.201, 0.05),
                selected_target_move=inputs["target_marker_move_pct"],
            )
            st.plotly_chart(fig_hedge, width="stretch")
        else:
            sim = pd.DataFrame()

        if not payoff_legs.empty:
            payoff = calculate_multileg_payoff(payoff_legs, spot)
            fig_payoff = plot_multileg_payoff(payoff)
            st.plotly_chart(fig_payoff, width="stretch")

        st.subheader("Hedge Simulation Data")
        if sim.empty:
            st.warning("Hedge simulation data is N/A because hedge contracts are 0.")
        else:
            sim_display = sim.copy()
            pct_display_cols = [
                "underlying_move_pct",
                "gross_payoff_pct_notional",
                "net_payoff_pct_notional",
                "effective_hedge_pct_gross",
                "effective_hedge_pct_net",
            ]
            sim_display[pct_display_cols] = sim_display[pct_display_cols] * 100.0

            st.dataframe(
                sim_display,
                width="stretch",
                hide_index=True,
                column_config={
                    "underlying_move_pct": st.column_config.NumberColumn(
                        "Underlying move", format="%.1f%%"
                    ),
                    "terminal_price": st.column_config.NumberColumn(
                        "Terminal price", format="%.2f"
                    ),
                    "gross_payoff_total": st.column_config.NumberColumn(
                        "Gross payoff", format="$%.0f"
                    ),
                    "net_payoff_total": st.column_config.NumberColumn(
                        "Net payoff", format="$%.0f"
                    ),
                    "gross_payoff_pct_notional": st.column_config.NumberColumn(
                        "Gross payoff / notional", format="%.2f%%"
                    ),
                    "net_payoff_pct_notional": st.column_config.NumberColumn(
                        "Net payoff / notional", format="%.2f%%"
                    ),
                    "effective_hedge_pct_gross": st.column_config.NumberColumn(
                        "Effective hedge % gross", format="%.1f%%"
                    ),
                    "effective_hedge_pct_net": st.column_config.NumberColumn(
                        "Effective hedge % net", format="%.1f%%"
                    ),
                    "target_hedged_amount": st.column_config.NumberColumn(
                        "Target hedged amount", format="$%.0f"
                    ),
                },
            )

    with tab3:
        st.subheader("Cleaned Option Chain")
        st.dataframe(fitted_chain, width="stretch", hide_index=True)

        csv = fitted_chain.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download cleaned option chain as CSV",
            data=csv,
            file_name=f"{ticker}_{expiry}_{inputs['option_type']}_option_chain.csv",
            mime="text/csv",
        )

    with st.expander("Methodology notes"):
        st.markdown(
            f"""
            - **Mid price** = `(bid + ask) / 2` when bid and ask are positive.
            - **Option delta** is estimated with Black-Scholes using Yahoo IV, DTE, risk-free rate, and dividend yield.
            - **Delta-adjusted notional per contract** = `abs(delta) * spot * {CONTRACT_MULTIPLIER}`.
            - **Number of contracts** = rounded up from `amount hedged / delta-adjusted notional per contract`.
            - **Total premium** = `mid price × {CONTRACT_MULTIPLIER} × number of contracts`.
            - **Cost in bps** = `total premium / portfolio notional × 10,000`.
            - **Amount hedged** = `portfolio notional × hedge percentage target`.
            - **IV residual** = `actual Yahoo implied volatility - fitted implied volatility`.
            - For option buyers, a **negative IV residual** means the option's IV is below the fitted smile,
              which may indicate cheaper volatility versus nearby strikes.
            - Hedge effectiveness uses expiry payoff and does not model path dependency, early exercise,
              changing volatility, changing rates, dividends, slippage, or transaction costs.
            - Risk-free rate and dividend yield are used in the Black-Scholes delta estimate;
              Yahoo's supplied IV is used directly.
            """
        )


if __name__ == "__main__":
    main()
