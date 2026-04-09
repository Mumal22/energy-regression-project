# ============================================================
# PHASE 1: Problem Definition & Dataset Setup
# Project: Energy Consumption Forecasting
# Dataset: UCI Energy Consumption (Steel Industry)
# ============================================================

# --- INSTALL REQUIRED LIBRARIES ---
# Run this in terminal before starting:
# pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
#             optuna shap streamlit mlflow torch torchvision torchaudio

# ============================================================
# DATASET INFO
# ============================================================
# Name    : Steel Industry Energy Consumption Dataset
# Source  : UCI ML Repository (free, no signup needed)
# URL     : https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption
# Direct  : https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip
#
# Rows    : ~35,000 records (15-min intervals over 1 year)
# Target  : Usage_kWh (continuous — perfect for regression)
# Features: 10 input features including:
#   - Lagging/Leading current reactive power
#   - CO2 emissions (tCO2)
#   - Lead/Lag current power factor
#   - NSM (Number of Seconds from midnight)
#   - Week status (weekday/weekend)
#   - Day of week
#   - Load type (Light, Medium, Maximum)
# ============================================================

import pandas as pd
import numpy as np
import os

# ── Download helper ──────────────────────────────────────────
def download_dataset():
    """
    Downloads the dataset from UCI.
    If automatic download fails, follow the manual instructions printed below.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=851)
        df = dataset.data.features.copy()
        df['Usage_kWh'] = dataset.data.targets.values
        df.to_csv('energy_data.csv', index=False)
        print("✅ Dataset downloaded successfully via ucimlrepo!")
        return df
    except Exception:
        print("⚠️  ucimlrepo not available. Loading from CSV fallback...")
        print("\n📥 MANUAL DOWNLOAD (takes 30 seconds):")
        print("   1. Go to: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption")
        print("   2. Click 'Download' → extract the zip")
        print("   3. Rename the .csv file to 'energy_data.csv'")
        print("   4. Place it in the same folder as this script")
        return None


def load_and_preview(filepath='energy_data.csv'):
    """Load dataset and show a quick summary."""
    df = pd.read_csv(filepath)

    print("=" * 55)
    print("  ENERGY CONSUMPTION DATASET — QUICK OVERVIEW")
    print("=" * 55)
    print(f"  Shape       : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Target col  : Usage_kWh")
    print(f"  Target range: {df['Usage_kWh'].min():.2f} – {df['Usage_kWh'].max():.2f} kWh")
    print(f"  Missing vals: {df.isnull().sum().sum()}")
    print()
    print("  Column names:")
    for col in df.columns:
        print(f"    • {col}  [{df[col].dtype}]")
    print("=" * 55)
    return df


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # Step 1: Try auto-download
    os.system("pip install ucimlrepo -q")
    df = download_dataset()

    # Step 2: Load and preview
    if df is None:
        # Wait for manual download then load
        print("\nAfter placing energy_data.csv, run: python phase1_setup.py again")
    else:
        df = load_and_preview()
        print("\n✅ Phase 1 complete. Proceed to Phase 2 (EDA).")