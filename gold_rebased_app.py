#-- PURPOSE
#-- A single-file Python app that fetches gold prices in USD, then converts to AUD and GBP,
#-- and displays all three as a Plotly chart in a small Flask web server.
#-- The chart is **rebased each calendar year on Jan 1** (0% at Jan 1) and shows
#-- percentage change within each year.
#--
#-- You can add more assets later, but this file focuses on the default requirement:
#-- show GOLD in AUD, USD, GBP on load, rebased annually.
#--
#-- HOW TO RUN (step-by-step):
#-- 1) Install dependencies:
#--    pip install yfinance Flask plotly pandas numpy pytz
#-- 2) Save this file as gold_rebased_app.py (or rebased.py if you prefer — just be consistent)
#-- 3) Run:
#--    python gold_rebased_app.py
#-- 4) Open the browser at the printed URL (e.g., http://127.0.0.1:5000)
#--
#-- NOTES:
#-- - Uses ~5 years of data in memory, RAM-only. No database.
#-- - Aligns to daily calendar and limits forward-fill using the built-in pandas limit (no fancy groupby).
#-- - Darwin timezone used for “today” and for defining Jan 1 rebases.
#-- - Calculator-replicable formulas are inside the code near the conversion step.

#-- IMPORTS
from __future__ import annotations
import datetime as dt
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from flask import Flask, Response
import plotly.graph_objs as go

#-- CONFIG
DARWIN_TZ = pytz.timezone("Australia/Darwin")
YEARS_BACK = 5     #-- Keep 5 years in memory
MAX_FFILL_DAYS = 3 #-- limit forward-fill to small gaps (weekends/holidays)

#-- DATA TYPES
@dataclass
class GoldSeries:
    #-- Gold priced in three currencies, indexed by date (daily)
    xau_usd: pd.Series  # USD per oz
    xau_aud: pd.Series  # AUD per oz
    xau_gbp: pd.Series  # GBP per oz

#-- UTILS: Date range helpers

def darwin_today_date() -> dt.date:
    return dt.datetime.now(DARWIN_TZ).date()

def start_date_5y(today: dt.date) -> dt.date:
    try:
        return today.replace(year=today.year - YEARS_BACK)
    except ValueError:
        return today - dt.timedelta(days=365 * YEARS_BACK)

#-- DATA FETCHING

def fetch_yf_series(ticker: str, start: dt.date, end: dt.date) -> pd.Series:
    s_str, e_str = start.isoformat(), (end + dt.timedelta(days=1)).isoformat()
    hist = yf.Ticker(ticker).history(start=s_str, end=e_str, auto_adjust=False)
    if hist.empty:
        return pd.Series(dtype=float, name=ticker)
    ser = hist["Close"].copy()
    ser.index = ser.index.tz_localize(None)
    ser.index = pd.to_datetime(ser.index.date)
    ser.name = ticker
    return ser

def get_first_nonempty(tickers: List[str], start: dt.date, end: dt.date) -> pd.Series:
    for t in tickers:
        s = fetch_yf_series(t, start, end)
        if not s.empty:
            if t != tickers[0]:
                print(f"[INFO] Using fallback ticker: {t}")
            return s
    return pd.Series(dtype=float)

#-- CORE

def get_gold_series_5y() -> GoldSeries:
    today = darwin_today_date()
    start = start_date_5y(today)
    end = today

    xauusd = get_first_nonempty(["XAUUSD=X", "GC=F"], start, end)
    audusd = fetch_yf_series("AUDUSD=X", start, end)
    if audusd.empty:
        usdaud = fetch_yf_series("USDAUD=X", start, end)
        audusd = 1.0 / usdaud if not usdaud.empty else pd.Series(dtype=float, name="AUDUSD=X")
    gbpusd = fetch_yf_series("GBPUSD=X", start, end)
    if gbpusd.empty:
        usdgbp = fetch_yf_series("USDGBP=X", start, end)
        gbpusd = 1.0 / usdgbp if not usdgbp.empty else pd.Series(dtype=float, name="GBPUSD=X")

    daily_idx = pd.date_range(start=start, end=end, freq="D", name="date")
    df = pd.concat([xauusd, audusd, gbpusd], axis=1).reindex(daily_idx)

    rename_map = {}
    for c in df.columns:
        if c in ("XAUUSD=X", "GC=F"): rename_map[c] = "XAUUSD"
        elif c == "AUDUSD=X": rename_map[c] = "AUDUSD"
        elif c == "USDAUD=X": rename_map[c] = "AUDUSD_inverted"
        elif c == "GBPUSD=X": rename_map[c] = "GBPUSD"
        elif c == "USDGBP=X": rename_map[c] = "GBPUSD_inverted"
    df = df.rename(columns=rename_map)

    if "AUDUSD" not in df.columns and "AUDUSD_inverted" in df.columns:
        df["AUDUSD"] = 1.0 / df["AUDUSD_inverted"]
    if "GBPUSD" not in df.columns and "GBPUSD_inverted" in df.columns:
        df["GBPUSD"] = 1.0 / df["GBPUSD_inverted"]

    need = [c for c in ["XAUUSD", "AUDUSD", "GBPUSD"]]
    df = df[need]
    df_ff = df.ffill(limit=MAX_FFILL_DAYS)

    USD_per_AUD = 1.0 / df_ff["AUDUSD"]
    USD_per_GBP = 1.0 / df_ff["GBPUSD"]

    xau_usd = df_ff["XAUUSD"]
    xau_aud = xau_usd * USD_per_AUD
    xau_gbp = xau_usd * USD_per_GBP

    return GoldSeries(
        xau_usd=xau_usd.astype(float),
        xau_aud=xau_aud.astype(float),
        xau_gbp=xau_gbp.astype(float),
    )

#-- REBASING

def rebase_annually_to_percent(series: pd.Series) -> pd.Series:
    s = series.copy()
    s.index = pd.to_datetime(s.index)

    def _rebase_year(group: pd.Series) -> pd.Series:
        base_idx = group.first_valid_index()
        if base_idx is None:
            return group
        base_val = group.loc[base_idx]
        if pd.isna(base_val) or base_val == 0:
            return group
        return ((group / base_val) - 1.0) * 100.0

    return s.groupby(s.index.year, group_keys=False).apply(_rebase_year)

#-- PLOTTING

def build_plot(gold: GoldSeries) -> go.Figure:
    r_usd = rebase_annually_to_percent(gold.xau_usd)
    r_aud = rebase_annually_to_percent(gold.xau_aud)
    r_gbp = rebase_annually_to_percent(gold.xau_gbp)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r_aud.index, y=r_aud.values, mode="lines", name="Gold in AUD (rebased Jan 1)"))
    fig.add_trace(go.Scatter(x=r_usd.index, y=r_usd.values, mode="lines", name="Gold in USD (rebased Jan 1)"))
    fig.add_trace(go.Scatter(x=r_gbp.index, y=r_gbp.values, mode="lines", name="Gold in GBP (rebased Jan 1)"))

    fig.update_layout(
        title="Gold priced in AUD / USD / GBP — rebased to 0% at each Jan 1  - by Sean Trewartha",
        xaxis_title="Date",
        yaxis_title="% change since Jan 1",
        hovermode="x unified",
        legend_title_text="Series",
        margin=dict(l=40, r=20, t=60, b=40),
        autosize=True,
        height=900
    )

    fig.add_hline(y=0, line_width=1, line_dash="dash")
    return fig

#-- ERROR PAGE
def render_error_page(msg: str) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Error</title></head>
    <body style='font-family:sans-serif;max-width:900px;margin:40px auto;'>
      <h2>Could not build chart</h2>
      <p>{msg}</p>
    </body></html>"""

#-- FLASK APP
app = Flask(__name__)

@app.route("/")
def index() -> Response:
    try:
        gold = get_gold_series_5y()
        if gold.xau_usd.dropna().empty:
            return Response(render_error_page("Gold USD series empty"), mimetype="text/html")
        fig = build_plot(gold)
        html = f"""
        <!DOCTYPE html>
        <html lang='en'>
        <head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>
        <title>Gold (AUD / USD / GBP) — Yearly Rebase</title></head>
        <body>
        <div style='width:100%;height:95vh;margin:0 auto;font-family:sans-serif;'>
            <h2>Gold (AUD / USD / GBP) — Yearly Rebase</h2>
            <p>Rebased to 0% at each Jan 1. Data window: last {YEARS_BACK} years.</p>
            {fig.to_html(full_html=False, include_plotlyjs='cdn')}
        </div>
        </body></html>"""
        return Response(html, mimetype="text/html")
    except Exception as e:
        return Response(render_error_page(str(e)), mimetype="text/html")

if __name__ == "__main__":
    print("Running on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
