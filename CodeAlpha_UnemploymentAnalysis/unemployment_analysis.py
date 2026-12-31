"""
CodeAlpha Data Science - Task 2: Unemployment Analysis with Python
Goal: Clean, explore, and visualize unemployment trends in India,
      measure the COVID-19 lockdown impact, find seasonal/state patterns,
      and highlight policy insights.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Unemployment_in_India.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    # 1. Load & clean dataset
    df_raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    print("=== TASK 2: UNEMPLOYMENT ANALYSIS WITH PYTHON ===")
    print(f"Raw dataset shape: {df_raw.shape}")
    print(f"Raw column names: {list(df_raw.columns)}")

    df = df_raw.copy()
    df.columns = df.columns.str.strip()
    print(f"Missing rows before cleaning: {df.isnull().any(axis=1).sum()}")

    # Remove blank rows and strip whitespace from text columns
    df = df.dropna().copy()
    for col in ["Region", "Frequency", "Area"]:
        df[col] = df[col].astype(str).str.strip()
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True)

    # Rename columns for readability
    df = df.rename(columns={
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
    })

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Period"] = np.where(df["Date"] < "2020-03-01", "Pre-COVID (May 2019–Feb 2020)", "COVID Period (Mar–Jun 2020)")

    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Unique states/UTs: {df['Region'].nunique()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nOverall summary statistics:")
    print(df[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].describe().round(2))

    # 2. Monthly unemployment trend (Overall, Rural, Urban)
    monthly = df.groupby(["Date", "Area"])["Unemployment_Rate"].mean().unstack()
    monthly_all = df.groupby("Date")["Unemployment_Rate"].mean()

    print("\n--- Monthly Average Unemployment Rate (%) ---")
    for dt, val in monthly_all.items():
        rural = monthly.loc[dt, "Rural"] if "Rural" in monthly.columns else np.nan
        urban = monthly.loc[dt, "Urban"] if "Urban" in monthly.columns else np.nan
        print(f"  {dt.strftime('%Y-%m')}: Overall={val:5.2f}% | Rural={rural:5.2f}% | Urban={urban:5.2f}%")

    peak_date = monthly_all.idxmax()
    peak_val = monthly_all.max()
    print(f"\nPeak unemployment month: {peak_date.strftime('%B %Y')} ({peak_val:.2f}%)")

    plt.figure(figsize=(10, 5))
    plt.plot(monthly_all.index, monthly_all.values, marker="o", linewidth=2.5, label="Overall India", color="#1F4E78")
    if "Urban" in monthly.columns:
        plt.plot(monthly.index, monthly["Urban"], marker="s", linestyle="--", label="Urban", color="#E45756")
    if "Rural" in monthly.columns:
        plt.plot(monthly.index, monthly["Rural"], marker="^", linestyle="--", label="Rural", color="#54A24B")
    plt.axvline(pd.Timestamp("2020-03-25"), color="gray", linestyle=":", linewidth=1.8, label="COVID-19 Lockdown Start")
    plt.title("India Average Unemployment Rate Over Time (2019–2020)")
    plt.xlabel("Date")
    plt.ylabel("Estimated Unemployment Rate (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "unemployment_trend.png"), dpi=150)
    plt.close()

    # 3. Pre-COVID vs COVID impact (including Rural vs Urban)
    pre_df = df[df["Date"] < "2020-03-01"]
    covid_df = df[df["Date"] >= "2020-03-01"]
    lockdown_df = df[(df["Date"] >= "2020-04-01") & (df["Date"] <= "2020-05-31")]

    print("\n--- COVID-19 Impact Comparison ---")
    print(f"Pre-COVID avg (May 2019–Feb 2020): {pre_df['Unemployment_Rate'].mean():.2f}%")
    print(f"COVID period avg (Mar–Jun 2020):   {covid_df['Unemployment_Rate'].mean():.2f}%")
    print(f"Peak lockdown avg (Apr–May 2020):  {lockdown_df['Unemployment_Rate'].mean():.2f}%")
    print(f"Overall Rural avg: {df[df['Area'] == 'Rural']['Unemployment_Rate'].mean():.2f}%")
    print(f"Overall Urban avg: {df[df['Area'] == 'Urban']['Unemployment_Rate'].mean():.2f}%")

    area_period = df.groupby(["Period", "Area"])["Unemployment_Rate"].mean().reset_index()
    print("\nArea x Period average unemployment (%):")
    print(area_period.to_string(index=False))

    plt.figure(figsize=(8, 4.8))
    sns.barplot(data=area_period, x="Period", y="Unemployment_Rate", hue="Area", palette=["#54A24B", "#E45756"])
    plt.title("Unemployment Rate: Pre-COVID vs COVID Period (Rural vs Urban)")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "covid_rural_urban_comparison.png"), dpi=150)
    plt.close()

    # 4. State-wise unemployment & biggest COVID jumps
    state_avg = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
    print("\nTop 5 Highest Average Unemployment States/UTs:")
    for st, val in state_avg.head(5).items():
        print(f"  {st:25s}: {val:.2f}%")
    print("\nBottom 5 Lowest Average Unemployment States/UTs:")
    for st, val in state_avg.tail(5).items():
        print(f"  {st:25s}: {val:.2f}%")

    state_compare = pd.DataFrame({
        "Pre_COVID": pre_df.groupby("Region")["Unemployment_Rate"].mean(),
        "Lockdown_Apr_May": lockdown_df.groupby("Region")["Unemployment_Rate"].mean(),
    }).dropna()
    state_compare["Increase_pp"] = state_compare["Lockdown_Apr_May"] - state_compare["Pre_COVID"]
    state_compare = state_compare.sort_values("Increase_pp", ascending=False)
    state_compare.round(2).to_csv(os.path.join(OUTPUT_DIR, "state_covid_impact.csv"))

    print("\nTop 5 States/UTs with Largest Jump (Pre-COVID -> Apr–May 2020):")
    for st, row in state_compare.head(5).iterrows():
        print(f"  {st:25s}: {row['Pre_COVID']:5.2f}% -> {row['Lockdown_Apr_May']:5.2f}% (+{row['Increase_pp']:5.2f} pp)")

    plt.figure(figsize=(10, 7))
    state_sorted = state_avg.sort_values(ascending=True)
    colors = ["#E45756" if v >= state_avg.median() else "#4C78A8" for v in state_sorted.values]
    state_sorted.plot(kind="barh", color=colors)
    plt.title("Average Unemployment Rate by State/UT (May 2019–Jun 2020)")
    plt.xlabel("Average Unemployment Rate (%)")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "state_wise_unemployment.png"), dpi=150)
    plt.close()

    # 5. Seasonal / Monthly pattern heatmap (Year x Month)
    pivot_ym = df.pivot_table(
        values="Unemployment_Rate",
        index="Year",
        columns="Month",
        aggfunc="mean",
    )
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot_ym.columns = [month_labels[m - 1] for m in pivot_ym.columns]

    plt.figure(figsize=(10, 3.5))
    sns.heatmap(pivot_ym, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, cbar_kws={"label": "Unemployment (%)"})
    plt.title("Monthly Unemployment Heatmap (Year × Month)")
    plt.xlabel("Month")
    plt.ylabel("Year")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "monthly_heatmap.png"), dpi=150)
    plt.close()

    print(f"\nSaved plots and summary tables to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
