# ============================================================
# PHASE 6: Streamlit Deployment App (Render-ready)
# Run: streamlit run app.py
# ============================================================

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Consumption Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; color: #e8eaf6; }
    [data-testid="stSidebar"]          { background: #1a1d2e; border-right: 1px solid #2d3154; }
    .prediction-box {
        background: #1a1d2e; border: 2px solid #7c83fd;
        border-radius: 16px; padding: 30px; text-align: center;
    }
    .prediction-value { font-size: 3.5rem; font-weight: 800; color: #7c83fd; }
    .prediction-unit  { font-size: 1.2rem; color: #8892b0; }
    h1, h2, h3 { color: #e8eaf6; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Auto-Train if no model exists (for Render)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    """Load existing model or train a fresh one if not found."""

    # ── Try loading saved model first ──
    for path in ['model_xgboost_tuned.pkl', 'model_xgb.pkl']:
        if os.path.exists(path):
            model   = joblib.load(path)
            X_train = joblib.load('splits.pkl')[0] if os.path.exists('splits.pkl') else None
            return model, X_train, 'XGBoost (loaded)'

    # ── No model found → train from scratch ──
    st.info("No saved model found. Training a new model — this takes ~2 minutes...")

    import warnings
    warnings.filterwarnings('ignore')

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing   import LabelEncoder
    import xgboost as xgb

    # Load data
    if not os.path.exists('energy_data.csv'):
        st.error("energy_data.csv not found. Please upload it to the project.")
        return None, None, 'Error'

    df = pd.read_csv('energy_data.csv')

    # Rename columns
    df.rename(columns={
        'Lagging_Current_Reactive.Power_kVarh': 'lag_react_power',
        'Leading_Current_Reactive_Power_kVarh': 'lead_react_power',
        'CO2(tCO2)':                            'co2',
        'Lagging_Current_Power_Factor':          'lag_pf',
        'Leading_Current_Power_Factor':          'lead_pf',
        'NSM':                                   'nsm',
        'WeekStatus':                            'week_status',
        'Day_of_week':                           'day_of_week',
        'Load_Type':                             'load_type',
    }, inplace=True)

    # Drop date
    df.drop(columns=[c for c in df.columns if 'date' in c.lower()], inplace=True)

    # Feature engineering
    df['hour']       = (df['nsm'] // 3600).astype(int)
    df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)
    df['pf_ratio']   = df['lag_pf'] / (df['lead_pf'] + 1e-5)
    df['pf_product'] = df['lag_pf'] * df['lead_pf']
    df['react_ratio']= df['lag_react_power'] / (df['lead_react_power'] + 1e-5)
    df['total_react']= df['lag_react_power'] + df['lead_react_power']
    df['is_weekend'] = (df['week_status'] == 'Weekend').astype(int)

    df = pd.get_dummies(df, columns=['week_status', 'day_of_week', 'load_type'], drop_first=True)
    df = df.fillna(df.median(numeric_only=True))

    X = df.drop(columns=['Usage_kWh'])
    y = df['Usage_kWh']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train XGBoost
    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, eval_metric='rmse'
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Save for next load
    joblib.dump(model,   'model_xgb.pkl')
    joblib.dump(X_train, 'X_train_cols.pkl')

    return model, X_train, 'XGBoost (freshly trained)'


# ─────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model, X_train_ref, model_name = get_model()


# ─────────────────────────────────────────────────────────────
# Sidebar — Inputs
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Input Parameters")
    st.markdown("---")

    lag_react   = st.slider("Lagging Reactive Power (kVArh)", 0.0, 100.0, 30.0, 0.5)
    lead_react  = st.slider("Leading Reactive Power (kVArh)", 0.0, 100.0, 20.0, 0.5)
    co2         = st.slider("CO₂ Emissions (tCO₂)", 0.0, 0.1, 0.02, 0.001, format="%.3f")
    lag_pf      = st.slider("Lagging Power Factor",  0.0, 100.0, 75.0, 0.5)
    lead_pf     = st.slider("Leading Power Factor",  0.0, 100.0, 85.0, 0.5)
    st.markdown("---")
    hour        = st.slider("Hour of Day", 0, 23, 14)
    week_status = st.radio("Week Status", ["Weekday", "Weekend"])
    day         = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday",
                                                "Thursday","Friday","Saturday","Sunday"])
    load_type   = st.selectbox("Load Type", ["Light_Load","Medium_Load","Maximum_Load"])
    st.markdown("---")
    predict_btn = st.button("🔮 Predict Energy Usage", use_container_width=True)


# ─────────────────────────────────────────────────────────────
# Build Input Row
# ─────────────────────────────────────────────────────────────
def build_input():
    nsm        = hour * 3600
    is_weekend = 1 if week_status == "Weekend" else 0
    base = {
        'lag_react_power':  lag_react,
        'lead_react_power': lead_react,
        'co2':              co2,
        'lag_pf':           lag_pf,
        'lead_pf':          lead_pf,
        'nsm':              nsm,
        'hour':             hour,
        'hour_sin':         np.sin(2 * np.pi * hour / 24),
        'hour_cos':         np.cos(2 * np.pi * hour / 24),
        'pf_ratio':         lag_pf / (lead_pf + 1e-5),
        'pf_product':       lag_pf * lead_pf,
        'react_ratio':      lag_react / (lead_react + 1e-5),
        'total_react':      lag_react + lead_react,
        'is_weekend':       is_weekend,
    }
    for d in ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]:
        base[f'day_of_week_{d}'] = 1 if day == d else 0
    for lt in ["Light_Load","Medium_Load","Maximum_Load"]:
        base[f'load_type_{lt}'] = 1 if load_type == lt else 0

    X = pd.DataFrame([base])

    # Align columns to training schema
    if X_train_ref is not None:
        for col in X_train_ref.columns:
            if col not in X.columns:
                X[col] = 0
        X = X[X_train_ref.columns]

    return X


# ─────────────────────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────────────────────
st.markdown("# ⚡ Energy Consumption Forecasting")
st.markdown(f"*Model: {model_name}*")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Performance", "🔍 SHAP Explainability"])

# ── Tab 1: Prediction ────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### Input Summary")
        st.dataframe(pd.DataFrame({
            "Parameter": ["Lagging React Power","Leading React Power","CO₂",
                          "Lagging PF","Leading PF","Hour","Day","Load Type"],
            "Value":     [f"{lag_react} kVArh", f"{lead_react} kVArh", f"{co2:.3f} tCO₂",
                          f"{lag_pf}", f"{lead_pf}", f"{hour}:00",
                          f"{day} ({week_status})", load_type],
        }), use_container_width=True, hide_index=True)

    with col_right:
        if predict_btn:
            if model is None:
                st.error("Model not loaded. Check if energy_data.csv is present.")
            else:
                X_input    = build_input()
                prediction = max(0, model.predict(X_input)[0])

                if prediction < 20:   cat, cat_col = "Low Load",    "#5af78e"
                elif prediction < 50: cat, cat_col = "Medium Load", "#ffb86c"
                else:                 cat, cat_col = "High Load",   "#ff6ac1"

                st.markdown(f"""
                <div class="prediction-box">
                    <div class="prediction-unit">Predicted Usage</div>
                    <div class="prediction-value">{prediction:.2f}</div>
                    <div class="prediction-unit">kWh</div>
                    <br>
                    <span style="background:{cat_col}22;color:{cat_col};
                                 border:1px solid {cat_col};border-radius:20px;
                                 padding:6px 16px;font-size:0.9rem;">
                        {cat}
                    </span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Set parameters in the sidebar and click **Predict Energy Usage**.")

# ── Tab 2: Model Performance ─────────────────────────────────
with tab2:
    st.markdown("### Model Comparison")

    if os.path.exists('model_results.csv'):
        results_df = pd.read_csv('model_results.csv')
        st.dataframe(results_df.sort_values('RMSE'), use_container_width=True)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#0f1117')
        colors = ['#7c83fd','#5af78e','#ffb86c','#ff6ac1','#ff5555']
        for ax, metric in zip(axes, ['RMSE','MAE','R2']):
            ax.set_facecolor('#1a1d2e')
            vals = results_df[metric]
            bars = ax.bar(results_df['model'], vals,
                          color=colors[:len(results_df)], alpha=0.85, edgecolor='none')
            ax.set_title(metric, color='white', fontsize=13)
            ax.tick_params(colors='#8892b0', rotation=20, labelsize=8)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() * 1.01,
                        f'{bar.get_height():.3f}',
                        ha='center', va='bottom', color='white', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
    else:
        # Show live metrics if no CSV
        if model is not None and os.path.exists('energy_data.csv'):
            st.info("No model_results.csv found. Showing live metrics on a data sample...")
            from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
            df_sample = pd.read_csv('energy_data.csv').sample(500, random_state=42)
            st.write("Run evaluation.py locally to see full model comparison.")
        else:
            st.info("Run evaluation.py locally to generate model comparison results.")

    for img, caption in [
        ('diagnostics.png',    'Diagnostic Plots'),
        ('shap_summary.png',   'SHAP Summary'),
    ]:
        if os.path.exists(img):
            st.image(img, caption=caption, use_column_width=True)

# ── Tab 3: SHAP ──────────────────────────────────────────────
with tab3:
    st.markdown("### Why did the model predict this?")
    st.markdown("SHAP explains which features pushed the prediction higher or lower.")

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists('shap_summary.png'):
            st.image('shap_summary.png', caption='Global Feature Importance', use_column_width=True)
        else:
            st.info("Run evaluation.py locally to generate SHAP plots.")
    with col2:
        if os.path.exists('shap_waterfall.png'):
            st.image('shap_waterfall.png', caption='Single Prediction Explanation', use_column_width=True)
        else:
            st.info("Run evaluation.py locally to generate SHAP waterfall.")

    if model is not None:
        st.markdown("---")
        st.markdown("### Live SHAP for Current Input")
        if st.button("Compute SHAP for this input"):
            with st.spinner("Computing SHAP values..."):
                X_input   = build_input()
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_input)
                shap_df   = pd.DataFrame({
                    'Feature':       X_input.columns,
                    'SHAP Value':    shap_vals[0],
                    'Feature Value': X_input.iloc[0].values,
                }).sort_values('SHAP Value', key=abs, ascending=False).head(15)

                fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0f1117')
                ax.set_facecolor('#1a1d2e')
                bar_colors = ['#ff6ac1' if v > 0 else '#5af78e' for v in shap_df['SHAP Value']]
                ax.barh(shap_df['Feature'], shap_df['SHAP Value'],
                        color=bar_colors, alpha=0.85, edgecolor='none')
                ax.axvline(0, color='white', lw=0.8, ls='--')
                ax.set_xlabel('SHAP Value', color='#c8cde8')
                ax.set_title('Feature Contributions for This Prediction',
                             color='white', fontsize=13)
                ax.tick_params(colors='#8892b0', labelsize=9)
                plt.tight_layout()
                st.pyplot(fig)

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8892b0;font-size:0.85rem;'>"
    "Final Year Project — Energy Consumption Forecasting | "
    "Built with XGBoost + SHAP + Streamlit"
    "</div>",
    unsafe_allow_html=True
)