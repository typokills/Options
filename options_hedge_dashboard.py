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
) -> dict[str, float]:
    """Calculate option premium and hedge cost metrics."""
    total_premium = selected_mid * CONTRACT_MULTIPLIER * contracts
    amount_hedged = portfolio_notional * hedge_pct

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
        "cost_bps_total_notional": cost_bps_total_notional,
        "cost_pct_hedged_amount": cost_pct_hedged_amount,
        "approx_notional_protected": contracts * CONTRACT_MULTIPLIER * selected_mid,
    }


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
    move_min: float = -0.30,
    move_max: float = 0.30,
    n: int = 121,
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

def plot_iv_curve(df: pd.DataFrame, selected_strike: float, cheap_threshold: float) -> go.Figure:
    """Plot actual IV dots and fitted IV curve."""
    fig = go.Figure()

    if df.empty:
        fig.update_layout(title="No option data available")
        return fig

    plot_df = df.sort_values("strike").copy()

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
        annotation_text="Selected strike",
        annotation_position="top",
    )

    fig.update_layout(
        title="Implied Volatility Smile / Skew",
        xaxis_title="Strike price",
        yaxis_title="Implied volatility",
        yaxis_tickformat=".1%",
        legend_title_text="IV classification",
        hovermode="closest",
        height=600,
    )

    return fig


def plot_hedge_effectiveness(sim: pd.DataFrame, option_type: str) -> go.Figure:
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

    portfolio_notional = st.sidebar.number_input(
        "Portfolio notional amount",
        min_value=1_000.0,
        value=1_000_000.0,
        step=50_000.0,
        format="%.2f",
    )

    contracts = st.sidebar.number_input(
        "Number of option contracts",
        min_value=1,
        value=10,
        step=1,
    )

    hedge_pct = st.sidebar.slider(
        "Hedge percentage target",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.01,
        format="%.0f%%",
    )

    risk_free_rate = st.sidebar.number_input(
        "Risk-free rate",
        min_value=-0.05,
        max_value=0.25,
        value=0.04,
        step=0.0025,
        format="%.4f",
    )

    dividend_yield = st.sidebar.number_input(
        "Dividend yield",
        min_value=0.0,
        max_value=0.25,
        value=0.00,
        step=0.0025,
        format="%.4f",
    )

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
        format="%.1% IV",
    )

    return {
        "ticker": ticker,
        "option_type": option_type,
        "portfolio_notional": portfolio_notional,
        "contracts": int(contracts),
        "hedge_pct": hedge_pct,
        "risk_free_rate": risk_free_rate,
        "dividend_yield": dividend_yield,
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

    selected_label = st.sidebar.selectbox("Expiry / DTE", labels, index=0)
    expiry = label_to_expiry[selected_label]
    dte = dte_map[expiry]

    return expiry, dte


def choose_strike(df: pd.DataFrame, spot: float) -> Optional[float]:
    """Render chosen strike selector."""
    if df.empty:
        return None

    strikes = sorted(df["strike"].dropna().unique().tolist())
    if not strikes:
        return None

    atm_idx = int(np.argmin(np.abs(np.array(strikes) - spot)))
    selected_strike = st.sidebar.selectbox(
        "Chosen option strike",
        strikes,
        index=atm_idx,
        format_func=lambda x: f"{x:.2f}",
    )

    return float(selected_strike)


def render_summary_metrics(
    spot: float,
    expiry: str,
    dte: int,
    selected: SelectedOption,
    costs: dict[str, float],
    contracts: int,
) -> None:
    """Display headline dashboard metrics."""
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Spot price", f"{spot:,.2f}")
    col1.metric("Selected expiry / DTE", f"{expiry} / {dte}d")

    col2.metric("Selected strike", f"{selected.strike:,.2f}")
    col2.metric("Selected mid price", f"{selected.mid:,.2f}")

    col3.metric("Contracts", f"{contracts:,}")
    col3.metric("Total premium", f"${costs['total_premium']:,.0f}")

    col4.metric("Cost in bps of notional", f"{costs['cost_bps_total_notional']:,.1f} bps")
    col4.metric("Cost as % of hedged amount", f"{costs['cost_pct_hedged_amount']:.2%}")

    st.info(
        f"Approximate option premium outlay: **${costs['total_premium']:,.0f}**. "
        f"Amount hedged based on target: **${costs['amount_hedged']:,.0f}**. "
        f"Reference contract multiplier: **{CONTRACT_MULTIPLIER}**."
    )


def render_mispricing_table(df: pd.DataFrame) -> None:
    """Display ranked IV residual table."""
    if df.empty or "iv_residual" not in df.columns:
        st.warning("No IV residual data available.")
        return

    table = df.copy()
    table["option_buying_candidate"] = table["iv_residual"] < 0

    cols = [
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
        "option_buying_candidate",
    ]
    cols = [c for c in cols if c in table.columns]

    table = table[cols].sort_values("iv_residual", ascending=True).reset_index(drop=True)

    st.subheader("IV Mispricing Ranking")
    st.caption(
        "Negative residual = actual IV is below fitted IV, i.e. potentially cheaper IV for option buyers. "
        "Check liquidity before treating any option as actionable."
    )

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "mid": st.column_config.NumberColumn("Mid", format="%.2f"),
            "bid": st.column_config.NumberColumn("Bid", format="%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="%.2f"),
            "bid_ask_spread_pct": st.column_config.NumberColumn("Bid-ask % mid", format="%.1%"),
            "impliedVolatility": st.column_config.NumberColumn("Actual IV", format="%.2%"),
            "fitted_iv": st.column_config.NumberColumn("Fitted IV", format="%.2%"),
            "iv_residual": st.column_config.NumberColumn("Actual - fitted IV", format="%.2%"),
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

    expiry, dte = choose_expiry(ticker)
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
        st.write("Raw chain preview:")
        st.dataframe(raw_chain.head(50), use_container_width=True)
        return

    fitted_chain = fit_iv_curve(clean_chain, smoothing=inputs["smoothing"])

    selected_strike = choose_strike(fitted_chain, spot)
    if selected_strike is None:
        st.warning("No strikes available after cleaning.")
        return

    selected_row = fitted_chain.iloc[
        (fitted_chain["strike"] - selected_strike).abs().argsort()[:1]
    ].iloc[0]

    selected = SelectedOption(
        strike=float(selected_row["strike"]),
        option_type=inputs["option_type"],
        mid=float(selected_row["mid"]),
        bid=float(selected_row.get("bid", np.nan)),
        ask=float(selected_row.get("ask", np.nan)),
        implied_volatility=float(selected_row.get("impliedVolatility", np.nan)),
        fitted_iv=(
            float(selected_row["fitted_iv"])
            if pd.notna(selected_row.get("fitted_iv", np.nan))
            else None
        ),
        iv_residual=(
            float(selected_row["iv_residual"])
            if pd.notna(selected_row.get("iv_residual", np.nan))
            else None
        ),
        volume=(
            float(selected_row["volume"])
            if pd.notna(selected_row.get("volume", np.nan))
            else None
        ),
        open_interest=(
            float(selected_row["openInterest"])
            if pd.notna(selected_row.get("openInterest", np.nan))
            else None
        ),
    )

    costs = calculate_cost_metrics(
        selected_mid=selected.mid,
        contracts=inputs["contracts"],
        portfolio_notional=inputs["portfolio_notional"],
        hedge_pct=inputs["hedge_pct"],
    )

    render_summary_metrics(
        spot=spot,
        expiry=expiry,
        dte=dte,
        selected=selected,
        costs=costs,
        contracts=inputs["contracts"],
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
            cheap_threshold=inputs["cheap_threshold"],
        )
        st.plotly_chart(fig_iv, use_container_width=True)
        render_mispricing_table(fitted_chain)

    with tab2:
        sim = hedge_effectiveness_simulation(
            spot=spot,
            strike=selected.strike,
            option_type=inputs["option_type"],
            selected_mid=selected.mid,
            contracts=inputs["contracts"],
            portfolio_notional=inputs["portfolio_notional"],
            hedge_pct_target=inputs["hedge_pct"],
        )
        fig_hedge = plot_hedge_effectiveness(sim, option_type=inputs["option_type"])
        st.plotly_chart(fig_hedge, use_container_width=True)

        st.subheader("Hedge Simulation Data")
        st.dataframe(
            sim,
            use_container_width=True,
            hide_index=True,
            column_config={
                "underlying_move_pct": st.column_config.NumberColumn(
                    "Underlying move", format="%.1%%"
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
                    "Gross payoff / notional", format="%.2%%"
                ),
                "net_payoff_pct_notional": st.column_config.NumberColumn(
                    "Net payoff / notional", format="%.2%%"
                ),
                "effective_hedge_pct_gross": st.column_config.NumberColumn(
                    "Effective hedge % gross", format="%.1%%"
                ),
                "effective_hedge_pct_net": st.column_config.NumberColumn(
                    "Effective hedge % net", format="%.1%%"
                ),
                "target_hedged_amount": st.column_config.NumberColumn(
                    "Target hedged amount", format="$%.0f"
                ),
            },
        )

    with tab3:
        st.subheader("Cleaned Option Chain")
        st.dataframe(fitted_chain, use_container_width=True, hide_index=True)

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
            - **Total premium** = `mid price × {CONTRACT_MULTIPLIER} × number of contracts`.
            - **Cost in bps** = `total premium / portfolio notional × 10,000`.
            - **Amount hedged** = `portfolio notional × hedge percentage target`.
            - **IV residual** = `actual Yahoo implied volatility - fitted implied volatility`.
            - For option buyers, a **negative IV residual** means the option's IV is below the fitted smile,
              which may indicate cheaper volatility versus nearby strikes.
            - Hedge effectiveness uses expiry payoff and does not model path dependency, early exercise,
              changing volatility, changing rates, dividends, slippage, or transaction costs.
            - Risk-free rate and dividend yield are included as dashboard inputs for future model extensions;
              Yahoo's supplied IV is used directly in this version.
            """
        )


if __name__ == "__main__":
    main()
