# ============================================================
# PHASE 6: Streamlit Deployment App
# Run: streamlit run phase6_app.py
# ============================================================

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
# Custom CSS (dark premium theme)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; color: #e8eaf6; }
    [data-testid="stSidebar"]          { background: #1a1d2e; border-right: 1px solid #2d3154; }
    .metric-card {
        background: #1a1d2e; border: 1px solid #2d3154; border-radius: 12px;
        padding: 20px; text-align: center; margin: 4px;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #7c83fd; }
    .metric-label { font-size: 0.85rem; color: #8892b0; margin-top: 4px; }
    .prediction-box {
        background: linear-gradient(135deg, #1a1d2e, #0f1117);
        border: 2px solid #7c83fd; border-radius: 16px;
        padding: 30px; text-align: center;
    }
    .prediction-value { font-size: 3.5rem; font-weight: 800; color: #7c83fd; }
    .prediction-unit  { font-size: 1.2rem; color: #8892b0; }
    h1, h2, h3 { color: #e8eaf6; }
    .stSlider > div > div > div { background: #7c83fd; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load Model & Data
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model_xgboost_tuned.pkl')
        return model, 'XGBoost (Tuned)'
    except:
        try:
            model = joblib.load('model_xgb.pkl')
            return model, 'XGBoost (Base)'
        except:
            return None, 'No model found'

@st.cache_data
def load_results():
    try:
        return pd.read_csv('model_results.csv')
    except:
        return None

model, model_name = load_model()


# ─────────────────────────────────────────────────────────────
# Sidebar — User Inputs
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Input Parameters")
    st.markdown("---")

    lag_react  = st.slider("Lagging Reactive Power (kVArh)", 0.0, 100.0, 30.0, 0.5)
    lead_react = st.slider("Leading Reactive Power (kVArh)", 0.0, 100.0, 20.0, 0.5)
    co2        = st.slider("CO₂ Emissions (tCO₂)", 0.0, 0.1, 0.02, 0.001, format="%.3f")
    lag_pf     = st.slider("Lagging Power Factor", 0.0, 100.0, 75.0, 0.5)
    lead_pf    = st.slider("Leading Power Factor", 0.0, 100.0, 85.0, 0.5)

    st.markdown("---")
    hour       = st.slider("Hour of Day", 0, 23, 14)
    week_status = st.radio("Week Status", ["Weekday", "Weekend"])
    day        = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday",
                                               "Thursday","Friday","Saturday","Sunday"])
    load_type  = st.selectbox("Load Type", ["Light_Load", "Medium_Load", "Maximum_Load"])

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Energy Usage", use_container_width=True)


# ─────────────────────────────────────────────────────────────
# Build Input DataFrame
# ─────────────────────────────────────────────────────────────
def build_input():
    nsm = hour * 3600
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

    # One-hot encode (match training schema)
    for d in ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]:
        base[f'day_of_week_{d}'] = 1 if day == d else 0

    for lt in ["Light_Load", "Medium_Load", "Maximum_Load"]:
        base[f'load_type_{lt}'] = 1 if load_type == lt else 0

    return pd.DataFrame([base])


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
        input_data = {
            "Parameter": ["Lagging React Power", "Leading React Power", "CO₂",
                          "Lagging PF", "Leading PF", "Hour", "Day", "Load Type"],
            "Value": [f"{lag_react} kVArh", f"{lead_react} kVArh", f"{co2:.3f} tCO₂",
                      f"{lag_pf}", f"{lead_pf}", f"{hour}:00",
                      f"{day} ({week_status})", load_type],
        }
        st.dataframe(pd.DataFrame(input_data), use_container_width=True, hide_index=True)

    with col_right:
        if predict_btn or model is not None:
            if model is None:
                st.error("No model loaded. Run Phase 3 first.")
            else:
                X_input = build_input()

                # Align columns with training data
                try:
                    _, _, X_test, _, _, _ = joblib.load('splits.pkl')
                    missing = set(X_test.columns) - set(X_input.columns)
                    for col in missing:
                        X_input[col] = 0
                    X_input = X_input[X_test.columns]
                except:
                    pass

                prediction = model.predict(X_input)[0]
                prediction = max(0, prediction)

                # Categorize
                if prediction < 20:    cat, cat_col = "Low Load",    "#5af78e"
                elif prediction < 50:  cat, cat_col = "Medium Load", "#ffb86c"
                else:                  cat, cat_col = "High Load",   "#ff6ac1"

                st.markdown(f"""
                <div class="prediction-box">
                    <div class="prediction-unit">Predicted Usage</div>
                    <div class="prediction-value">{prediction:.2f}</div>
                    <div class="prediction-unit">kWh</div>
                    <br>
                    <span style="background:{cat_col}22; color:{cat_col};
                                 border:1px solid {cat_col}; border-radius:20px;
                                 padding:6px 16px; font-size:0.9rem;">
                        {cat}
                    </span>
                </div>
                """, unsafe_allow_html=True)

# ── Tab 2: Model Performance ─────────────────────────────────
with tab2:
    results_df = load_results()
    if results_df is not None:
        st.markdown("### Model Comparison")
        st.dataframe(results_df.sort_values('RMSE'), use_container_width=True)

        # Bar chart
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#0f1117')
        colors = ['#7c83fd', '#5af78e', '#ffb86c', '#ff6ac1', '#ff5555']
        for ax, metric in zip(axes, ['RMSE', 'MAE', 'R2']):
            ax.set_facecolor('#1a1d2e')
            bars = ax.bar(results_df['model'], results_df[metric],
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

        try:
            st.image('diagnostics.png', caption='Diagnostic Plots', use_column_width=True)
        except:
            st.info("Run Phase 5 to generate diagnostic plots.")
    else:
        st.info("Run Phase 3 to generate model comparison results.")

# ── Tab 3: SHAP ──────────────────────────────────────────────
with tab3:
    st.markdown("### Why did the model predict this?")
    st.markdown("""
    SHAP (SHapley Additive exPlanations) explains *which features* pushed the
    prediction higher or lower, and by how much.
    """)

    col1, col2 = st.columns(2)
    with col1:
        try:
            st.image('shap_summary.png', caption='Global Feature Importance (SHAP)', use_column_width=True)
        except:
            st.info("Run Phase 5 to generate SHAP plots.")
    with col2:
        try:
            st.image('shap_waterfall.png', caption='Individual Prediction Explanation', use_column_width=True)
        except:
            st.info("Run Phase 5 to generate SHAP waterfall plot.")

    if model is not None:
        st.markdown("---")
        st.markdown("### Live SHAP for Current Input")
        if st.button("Compute SHAP for this input"):
            with st.spinner("Computing SHAP values..."):
                X_input = build_input()
                try:
                    _, _, X_test, _, _, _ = joblib.load('splits.pkl')
                    missing = set(X_test.columns) - set(X_input.columns)
                    for col in missing:
                        X_input[col] = 0
                    X_input = X_input[X_test.columns]
                except:
                    pass

                explainer   = shap.TreeExplainer(model)
                shap_vals   = explainer.shap_values(X_input)
                shap_df     = pd.DataFrame({
                    'Feature': X_input.columns,
                    'SHAP Value': shap_vals[0],
                    'Feature Value': X_input.iloc[0].values
                }).sort_values('SHAP Value', key=abs, ascending=False).head(15)

                fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0f1117')
                ax.set_facecolor('#1a1d2e')
                colors = ['#ff6ac1' if v > 0 else '#5af78e' for v in shap_df['SHAP Value']]
                ax.barh(shap_df['Feature'], shap_df['SHAP Value'],
                        color=colors, alpha=0.85, edgecolor='none')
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
    "<div style='text-align:center; color:#8892b0; font-size:0.85rem;'>"
    "Final Year Project — Energy Consumption Forecasting | "
    "Built with XGBoost + SHAP + Streamlit"
    "</div>",
    unsafe_allow_html=True
)