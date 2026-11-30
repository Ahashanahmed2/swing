#!/usr/bin/env python3
"""
Daily signals from the tested model only. No votes from untested models.
The explanation is built from the same numbers the model saw; it never changes a signal.
"""
import argparse
import os

import joblib
import numpy as np

from train_signal import add_features, load_prices


def explain(r):
    trend = "উপরে" if r.dist_sma50 > 0 else "নিচে"
    rsi = "বেশি কেনা অঞ্চলে" if r.rsi_14 > 70 else "বেশি বিক্রি অঞ্চলে" if r.rsi_14 < 30 else "মাঝামাঝি"
    return (f"৫ দিনে {r.ret_5:+.1%}, ২০ দিনে {r.ret_20:+.1%}; দাম ৫০ দিনের গড়ের {trend} "
            f"({r.dist_sma50:+.1%}); RSI {r.rsi_14:.0f} ({rsi}); ভলিউম গড়ের {r.vol_ratio:.1f} গুণ; "
            f"বাজার ৫ দিনে {r.mkt_ret_5:+.1%}")


def pick_day(df, min_value, lookback=5):
    """
    Latest day with enough usable symbols. A half-saved or odd last day must not
    stop the pipeline. Prints the counts so the reason is visible in the log.
    """
    history = df[["ret_20", "dist_sma50"]].notna().all(axis=1)
    usable = history & (df["avg_value_20"] >= min_value)
    t = df.assign(history=history, usable=usable).groupby("date").agg(
        rows=("symbol", "size"), history=("history", "sum"), usable=("usable", "sum")).tail(25)
    print("Last days (rows / enough history / also liquid):")
    print(t.tail(lookback).to_string())
    need = max(1, 0.5 * t["usable"].median())
    good = t.tail(lookback)
    good = good[good["usable"] >= need]
    if good.empty:
        raise SystemExit(f"No recent day has enough usable symbols (need {need:.0f}). "
                         "Check mongodb.csv for the dates above.")
    day = good.index[-1]
    if day != t.index[-1]:
        print(f"WARNING: latest day {t.index[-1]:%Y-%m-%d} is incomplete; "
              f"signals use {day:%Y-%m-%d}")
    return day, df[(df["date"] == day) & usable]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./csv/mongodb.csv")
    p.add_argument("--model", default="./csv/signal_model/model.joblib")
    p.add_argument("--out", default="./output/ai_signal/FINAL_AI_SIGNALS.csv")
    args = p.parse_args()

    saved = joblib.load(args.model)
    s = saved["settings"]
    df = add_features(load_prices(args.data))
    # only symbols that traded on that day, have 50 days of history and are liquid
    last, d = pick_day(df, s["min_value"])
    d = d.copy()

    d["prob"] = saved["model"].predict_proba(d[saved["features"]])[:, 1]
    d = d.sort_values("prob", ascending=False)
    buy = (d["prob"] >= saved["threshold"]) & (np.arange(len(d)) < s["top_k"])
    d["final_signal"] = np.where(buy, "BUY", "NO TRADE")
    d["status"] = "APPROVED" if saved["approved"] else "PAPER ONLY"
    d["final_combined_score"] = (d["prob"] * 100).round(1)
    d["current_price"] = d["close"]
    d["max_entry_price"] = (d["close"] * (1 + s["max_gap"])).round(2)
    d["exit_after_days"] = s["horizon"]
    d["explanation"] = [explain(r) for r in d.itertuples()]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["symbol", "date", "current_price", "high", "final_signal", "final_combined_score",
            "status", "max_entry_price", "exit_after_days", "explanation"]
    d[cols].to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{last:%Y-%m-%d}: {int(buy.sum())} BUY of {len(d)} symbols | "
          f"{d['status'].iloc[0]} -> {args.out}")


if __name__ == "__main__":
    main()
