# ============================================================
# PHASE 5: Evaluation & Explainability (SHAP)
# ============================================================
# Install: pip install shap

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, mean_absolute_percentage_error)

# ── Style ────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d2e',
    'axes.edgecolor': '#2d3154',   'axes.labelcolor': '#c8cde8',
    'xtick.color': '#8892b0',      'ytick.color': '#8892b0',
    'text.color': '#e8eaf6',       'grid.color': '#2d3154',
    'grid.alpha': 0.4,
})
ACCENT, GREEN, PINK, ORANGE = '#7c83fd', '#5af78e', '#ff6ac1', '#ffb86c'


# ─────────────────────────────────────────────────────────────
# 5.1  Load Data & Models
# ─────────────────────────────────────────────────────────────
X_train, X_val, X_test, y_train, y_val, y_test = joblib.load('splits.pkl')
X_test = X_test.fillna(X_test.median())

# Load best tuned model (prefer XGBoost tuned, fall back to XGBoost base)
try:
    model = joblib.load('model_xgboost_tuned.pkl')
    model_name = 'XGBoost (Tuned)'
    print("✅ Loaded tuned XGBoost model")
except FileNotFoundError:
    model = joblib.load('model_xgb.pkl')
    model_name = 'XGBoost (Base)'
    print("✅ Loaded base XGBoost model (run Phase 4 for tuned version)")


# ─────────────────────────────────────────────────────────────
# 5.2  Comprehensive Metrics
# ─────────────────────────────────────────────────────────────
def full_evaluation(model, X_test, y_test, name):
    preds = model.predict(X_test)

    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    mape  = mean_absolute_percentage_error(y_test, preds) * 100
    # Adjusted R²
    n, p  = len(y_test), X_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    print("\n" + "="*55)
    print(f"  TEST SET EVALUATION — {name}")
    print("="*55)
    print(f"  RMSE      : {rmse:.4f} kWh")
    print(f"  MAE       : {mae:.4f} kWh")
    print(f"  MAPE      : {mape:.2f}%")
    print(f"  R²        : {r2:.4f}")
    print(f"  Adj R²    : {adj_r2:.4f}")
    print("="*55)

    return preds, {'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2, 'adj_r2': adj_r2}


# ─────────────────────────────────────────────────────────────
# 5.3  Diagnostic Plots
# ─────────────────────────────────────────────────────────────
def diagnostic_plots(y_true, y_pred, name='Model'):
    residuals = y_true.values - y_pred

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#0f1117')
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # -- Predicted vs Actual
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.scatter(y_true, y_pred, alpha=0.25, s=8, color=ACCENT)
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax1.plot([mn, mx], [mn, mx], color=PINK, lw=1.5, ls='--', label='Perfect fit')
    ax1.set_xlabel('Actual kWh');  ax1.set_ylabel('Predicted kWh')
    ax1.set_title('Predicted vs Actual', fontsize=13, color='white')
    ax1.legend()

    # -- Residuals vs Predicted
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.scatter(y_pred, residuals, alpha=0.25, s=8, color=ORANGE)
    ax2.axhline(0, color=PINK, lw=1.5, ls='--')
    ax2.set_xlabel('Predicted kWh');  ax2.set_ylabel('Residual')
    ax2.set_title('Residuals vs Predicted', fontsize=11, color='white')

    # -- Residual distribution
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(residuals, bins=60, color=GREEN, alpha=0.8, edgecolor='none')
    ax3.axvline(0, color=PINK, lw=1.5, ls='--')
    ax3.set_title('Residual Distribution', fontsize=11, color='white')
    ax3.set_xlabel('Residual')

    # -- Q-Q Plot
    ax4 = fig.add_subplot(gs[1, 1])
    from scipy import stats
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist='norm')
    ax4.scatter(osm, osr, alpha=0.3, s=8, color=ACCENT)
    line_x = np.array([min(osm), max(osm)])
    ax4.plot(line_x, slope * line_x + intercept, color=PINK, lw=1.5)
    ax4.set_title(f'Q-Q Plot (R={r:.3f})', fontsize=11, color='white')
    ax4.set_xlabel('Theoretical quantiles');  ax4.set_ylabel('Sample quantiles')

    # -- Prediction error histogram
    ax5 = fig.add_subplot(gs[1, 2])
    pct_errors = np.abs(residuals / (y_true.values + 1e-5)) * 100
    ax5.hist(pct_errors, bins=50, color='#ff6ac1', alpha=0.8, edgecolor='none')
    ax5.axvline(np.median(pct_errors), color=GREEN, lw=1.5, ls='--',
                label=f'Median={np.median(pct_errors):.1f}%')
    ax5.set_title('Absolute % Error Distribution', fontsize=11, color='white')
    ax5.set_xlabel('% Error');  ax5.legend(fontsize=9)

    plt.suptitle(f'Model Diagnostics — {name}', fontsize=15,
                 color='white', y=1.01, fontweight='bold')
    plt.savefig('diagnostics.png', dpi=150, bbox_inches='tight',
                facecolor='#0f1117')
    print("✅ Diagnostic plots saved → diagnostics.png")
    plt.close()


# ─────────────────────────────────────────────────────────────
# 5.4  SHAP Explainability
# ─────────────────────────────────────────────────────────────
def shap_analysis(model, X_test, feature_names=None):
    print("\n  Computing SHAP values (this may take ~30 seconds)...")

    # Use TreeExplainer for XGBoost/LightGBM/RF (fast)
    explainer   = shap.TreeExplainer(model)
    # Use a sample for speed — increase for final report
    X_sample    = X_test.sample(min(2000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(X_sample)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7),
                             facecolor='#0f1117')

    # --- Plot 1: Summary bar (global feature importance) ---
    plt.sca(axes[0])
    shap.summary_plot(shap_values, X_sample, plot_type='bar',
                      max_display=15, show=False,
                      color='#7c83fd')
    axes[0].set_facecolor('#1a1d2e')
    axes[0].set_title('Top 15 Features by Mean |SHAP|',
                      color='white', fontsize=13, pad=12)
    axes[0].tick_params(colors='#8892b0', labelsize=9)

    # --- Plot 2: Beeswarm (value + direction) ---
    plt.sca(axes[1])
    shap.summary_plot(shap_values, X_sample, max_display=15, show=False)
    axes[1].set_facecolor('#1a1d2e')
    axes[1].set_title('SHAP Value Distribution per Feature',
                      color='white', fontsize=13, pad=12)
    axes[1].tick_params(colors='#8892b0', labelsize=9)

    plt.suptitle('SHAP Explainability Dashboard', fontsize=16,
                 color='white', y=1.02, fontweight='bold')
    plt.tight_layout()
    plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight',
                facecolor='#0f1117')
    print("✅ SHAP plots saved → shap_summary.png")
    plt.close()

    # --- Single prediction explanation ---
    print("\n  SHAP waterfall for sample prediction #0:")
    shap_exp = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=X_sample.iloc[0].values,
        feature_names=X_sample.columns.tolist())

    plt.figure(facecolor='#0f1117')
    shap.plots.waterfall(shap_exp, show=False)
    plt.savefig('shap_waterfall.png', dpi=150, bbox_inches='tight',
                facecolor='#0f1117')
    print("✅ Waterfall plot saved → shap_waterfall.png")
    plt.close()

    return shap_values, X_sample


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    preds, metrics = full_evaluation(model, X_test, y_test, model_name)
    diagnostic_plots(y_test, preds, name=model_name)
    shap_vals, X_sample = shap_analysis(model, X_test)

    print("\n✅ Phase 5 complete. Proceed to Phase 6 (Deployment).")
    print("   Key outputs: diagnostics.png, shap_summary.png, shap_waterfall.png")