"""
Weather Data Insights - analysis.py
Uses: numpy, pandas, matplotlib
Generates statistical summaries, moving averages, detects heatwaves and spikes,
and saves summary outputs and plots into the project folder.
Run: python analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Paths
DATA_CSV = "weather_data_2025.csv"
OUT_DIR = "outputs"

def load_data(path=DATA_CSV):
    df = pd.read_csv(path, parse_dates=["date"])
    return df

def basic_stats(df):
    stats = {}
    stats["temp_max_mean"] = np.mean(df["temp_max_C"])
    stats["temp_min_mean"] = np.mean(df["temp_min_C"])
    stats["temp_max_std"] = np.std(df["temp_max_C"], ddof=1)
    stats["temp_min_std"] = np.std(df["temp_min_C"], ddof=1)
    stats["humidity_mean"] = np.mean(df["humidity_%"])
    stats["total_precip_mm"] = np.sum(df["precip_mm"])
    return stats

def moving_average(df, window=7):
    df = df.copy()
    df["temp_max_ma"] = df["temp_max_C"].rolling(window=window, center=True, min_periods=1).mean()
    df["temp_min_ma"] = df["temp_min_C"].rolling(window=window, center=True, min_periods=1).mean()
    return df

def detect_heatwaves(df, threshold=35, min_days=3):
    """
    Detect periods where temp_max_C >= threshold for at least min_days consecutive days.
    Returns list of (start_date, end_date, duration_days)
    """
    mask = df["temp_max_C"] >= threshold
    heatwaves = []
    in_run = False
    start_idx = None
    for i, val in enumerate(mask):
        if val and not in_run:
            in_run = True
            start_idx = i
        elif not val and in_run:
            end_idx = i - 1
            duration = end_idx - start_idx + 1
            if duration >= min_days:
                heatwaves.append((df.loc[start_idx, "date"].date(), df.loc[end_idx, "date"].date(), duration))
            in_run = False
    # handle trailing run
    if in_run:
        end_idx = len(mask) - 1
        duration = end_idx - start_idx + 1
        if duration >= min_days:
            heatwaves.append((df.loc[start_idx, "date"].date(), df.loc[end_idx, "date"].date(), duration))
    return heatwaves

def detect_spikes(df, z_thresh=2.5):
    """Detect days where temp_max_C is a z-score >= z_thresh"""
    arr = df["temp_max_C"].values
    z = (arr - np.mean(arr)) / np.std(arr, ddof=1)
    spikes = df.loc[np.abs(z) >= z_thresh, ["date", "temp_max_C"]]
    return spikes

def save_summary(stats, heatwaves, spikes, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("Weather Data Insights - Summary\\n")
        f.write("===============================\\n\\n")
        for k, v in stats.items():
            f.write(f"{k}: {v}\\n")
        f.write("\\nHeatwave periods (start, end, duration_days):\\n")
        if heatwaves:
            for hw in heatwaves:
                f.write(str(hw) + "\\n")
        else:
            f.write("None\\n")
        f.write("\\nSpike days (z-score >= threshold):\\n")
        if not spikes.empty:
            f.write(spikes.to_string(index=False) + "\\n")
        else:
            f.write("None\\n")
    print("Summary saved to", summary_path)

def make_plots(df, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    # 1) Temperature trend with moving average
    plt.figure()
    plt.plot(df["date"], df["temp_max_C"])
    plt.plot(df["date"], df["temp_max_ma"])
    plt.xlabel("Date")
    plt.ylabel("Temp max (C)")
    plt.title("Daily Max Temperature and 7-day Moving Average")
    plt.savefig(os.path.join(out_dir, "temp_trend.png"))
    plt.close()

    # 2) Precipitation bar chart (monthly aggregated)
    monthly = df.copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.to_period("M")
    monthly_agg = monthly.groupby("month")["precip_mm"].sum().reset_index()
    plt.figure()
    plt.bar(monthly_agg["month"].astype(str), monthly_agg["precip_mm"])
    plt.xlabel("Month")
    plt.ylabel("Total precipitation (mm)")
    plt.title("Monthly Precipitation")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "monthly_precip.png"))
    plt.close()

    # 3) Humidity distribution histogram
    plt.figure()
    plt.hist(df["humidity_%"].dropna(), bins=20)
    plt.xlabel("Humidity (%)")
    plt.ylabel("Frequency")
    plt.title("Humidity Distribution")
    plt.savefig(os.path.join(out_dir, "humidity_hist.png"))
    plt.close()

    print("Plots saved to", out_dir)

def main():
    df = load_data()
    stats = basic_stats(df)
    df_ma = moving_average(df, window=7)
    heatwaves = detect_heatwaves(df_ma, threshold=35, min_days=3)
    spikes = detect_spikes(df_ma, z_thresh=2.5)
    save_summary(stats, heatwaves, spikes)
    make_plots(df_ma)
    # also save processed csv
    df_ma.to_csv(os.path.join(OUT_DIR, "weather_data_processed.csv"), index=False)
    print("Processed data saved.")

if __name__ == "__main__":
    main()
