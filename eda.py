# ============================================================
# PHASE 2: Exploratory Data Analysis & Feature Engineering
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Style config ─────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d2e',
    'axes.edgecolor':   '#2d3154',
    'axes.labelcolor':  '#c8cde8',
    'xtick.color':      '#8892b0',
    'ytick.color':      '#8892b0',
    'text.color':       '#e8eaf6',
    'grid.color':       '#2d3154',
    'grid.alpha':       0.5,
    'font.family':      'DejaVu Sans',
})
ACCENT = '#7c83fd'
GREEN  = '#5af78e'
PINK   = '#ff6ac1'
ORANGE = '#ffb86c'

# ─────────────────────────────────────────────────────────────
# 2.1  Load & Basic Checks
# ─────────────────────────────────────────────────────────────
def load_data(path='energy_data.csv'):
    df = pd.read_csv(path)

    # Rename columns for easier use
    rename = {
        'Lagging_Current_Reactive.Power_kVarh': 'lag_react_power',
        'Leading_Current_Reactive_Power_kVarh': 'lead_react_power',
        'CO2(tCO2)':                            'co2',
        'Lagging_Current_Power_Factor':          'lag_pf',
        'Leading_Current_Power_Factor':          'lead_pf',
        'NSM':                                   'nsm',
        'WeekStatus':                            'week_status',
        'Day_of_week':                           'day_of_week',
        'Load_Type':                             'load_type',
    }
    df.rename(columns=rename, inplace=True)

    # Parse date if present
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
    if date_cols:
        df['datetime'] = pd.to_datetime(df[date_cols[0]], dayfirst=True)
        df.drop(columns=date_cols, inplace=True)

    print(f"Loaded: {df.shape[0]:,} rows | Missing: {df.isnull().sum().sum()}")
    return df


# ─────────────────────────────────────────────────────────────
# 2.2  EDA Plots
# ─────────────────────────────────────────────────────────────
def run_eda(df):
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#0f1117')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # -- Target distribution
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.hist(df['Usage_kWh'], bins=80, color=ACCENT, alpha=0.85, edgecolor='none')
    ax1.axvline(df['Usage_kWh'].median(), color=PINK, lw=1.5, ls='--', label=f"Median={df['Usage_kWh'].median():.1f}")
    ax1.set_title('Target Distribution — Usage_kWh', fontsize=13, color='white', pad=10)
    ax1.legend(fontsize=9)
    ax1.set_xlabel('kWh')

    # -- Log-transformed target
    ax2 = fig.add_subplot(gs[0, 2])
    log_vals = np.log1p(df['Usage_kWh'])
    ax2.hist(log_vals, bins=60, color=GREEN, alpha=0.85, edgecolor='none')
    ax2.set_title('Log(Usage_kWh) — more normal', fontsize=11, color='white', pad=10)
    ax2.set_xlabel('log(kWh + 1)')

    # -- Correlation heatmap
    ax3 = fig.add_subplot(gs[1, :2])
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=ax3, cmap='coolwarm', center=0,
                annot=True, fmt='.2f', annot_kws={'size': 8},
                linewidths=0.3, linecolor='#0f1117',
                cbar_kws={'shrink': 0.7})
    ax3.set_title('Feature Correlation Matrix', fontsize=13, color='white', pad=10)
    ax3.tick_params(labelsize=8, rotation=30)

    # -- Load type vs target
    ax4 = fig.add_subplot(gs[1, 2])
    if 'load_type' in df.columns:
        order = df.groupby('load_type')['Usage_kWh'].median().sort_values().index
        colors = [ACCENT, ORANGE, PINK]
        for i, lt in enumerate(order):
            vals = df[df['load_type'] == lt]['Usage_kWh']
            ax4.boxplot(vals, positions=[i], widths=0.5,
                        patch_artist=True,
                        boxprops=dict(facecolor=colors[i % 3], alpha=0.7),
                        medianprops=dict(color='white', lw=2),
                        whiskerprops=dict(color='#8892b0'),
                        capprops=dict(color='#8892b0'),
                        flierprops=dict(marker='.', color='#8892b0', markersize=2))
        ax4.set_xticks(range(len(order)))
        ax4.set_xticklabels(order, rotation=15, fontsize=9)
        ax4.set_title('Usage by Load Type', fontsize=11, color='white', pad=10)

    # -- Hourly pattern
    ax5 = fig.add_subplot(gs[2, :])
    if 'nsm' in df.columns:
        df['hour'] = (df['nsm'] // 3600).astype(int)
        hourly = df.groupby('hour')['Usage_kWh'].agg(['mean', 'std'])
        ax5.fill_between(hourly.index,
                         hourly['mean'] - hourly['std'],
                         hourly['mean'] + hourly['std'],
                         alpha=0.25, color=ACCENT)
        ax5.plot(hourly.index, hourly['mean'], color=ACCENT, lw=2.5, label='Mean kWh')
        ax5.set_title('Hourly Energy Consumption Pattern (avg ± 1 std)', fontsize=13, color='white', pad=10)
        ax5.set_xlabel('Hour of Day')
        ax5.set_ylabel('kWh')
        ax5.set_xticks(range(0, 24, 2))
        ax5.legend()

    plt.suptitle('Energy Consumption — EDA Dashboard', fontsize=16,
                 color='white', y=1.01, fontweight='bold')
    plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight',
                facecolor='#0f1117')
    print("✅ EDA plots saved → eda_plots.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 2.3  Feature Engineering
# ─────────────────────────────────────────────────────────────
def engineer_features(df):
    """Create meaningful new features from existing ones."""

    # --- Time features from NSM (seconds from midnight) ---
    if 'nsm' in df.columns:
        df['hour']       = (df['nsm'] // 3600).astype(int)
        df['minute']     = ((df['nsm'] % 3600) // 60).astype(int)
        # Cyclical encoding — captures continuity across midnight
        df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)

    # --- Power factor interaction ---
    if 'lag_pf' in df.columns and 'lead_pf' in df.columns:
        df['pf_ratio']   = df['lag_pf'] / (df['lead_pf'] + 1e-5)
        df['pf_product'] = df['lag_pf'] * df['lead_pf']

    # --- Reactive power ratio ---
    if 'lag_react_power' in df.columns and 'lead_react_power' in df.columns:
        df['react_ratio']= df['lag_react_power'] / (df['lead_react_power'] + 1e-5)
        df['total_react']= df['lag_react_power'] + df['lead_react_power']

    # --- CO2 per unit energy (efficiency proxy) ---
    if 'co2' in df.columns:
        df['co2_intensity'] = df['co2'] / (df['Usage_kWh'] + 1e-5)

    # --- Weekend flag ---
    if 'week_status' in df.columns:
        df['is_weekend'] = (df['week_status'] == 'Weekend').astype(int)

    # --- Encode categorical columns ---
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    if 'datetime' in df.columns:
        cat_cols = [c for c in cat_cols if c != 'datetime']

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # --- Drop leakage-prone columns ---
    drop_cols = ['datetime', 'co2_intensity']  # co2_intensity uses target
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    print(f"✅ Feature engineering done. Shape: {df.shape}")
    print(f"   New features added: hour, hour_sin, hour_cos, pf_ratio,")
    print(f"   pf_product, react_ratio, total_react, is_weekend")
    return df


# ─────────────────────────────────────────────────────────────
# 2.4  Train/Val/Test Split
# ─────────────────────────────────────────────────────────────
def split_data(df, target='Usage_kWh', test_size=0.15, val_size=0.15):
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=[target])
    y = df[target]

    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42)

    # Then split validation from remaining
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42)

    print(f"✅ Data split complete:")
    print(f"   Train : {X_train.shape[0]:,} rows")
    print(f"   Val   : {X_val.shape[0]:,} rows")
    print(f"   Test  : {X_test.shape[0]:,} rows")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    run_eda(df)
    df = engineer_features(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Save for next phases
    import joblib
    joblib.dump((X_train, X_val, X_test, y_train, y_val, y_test), 'splits.pkl')
    df.to_csv('processed_data.csv', index=False)
    print("\n✅ Phase 2 complete. Splits saved → splits.pkl")