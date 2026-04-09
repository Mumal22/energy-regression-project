# ============================================================
# PHASE 4: Hyperparameter Tuning with Optuna + MLflow Tracking
# ============================================================
# Install: pip install optuna mlflow

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

import optuna
import mlflow
import mlflow.xgboost
import mlflow.lightgbm
import xgboost  as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ─────────────────────────────────────────────────────────────
# 4.1  Load Data
# ─────────────────────────────────────────────────────────────
X_train, X_val, X_test, y_train, y_val, y_test = joblib.load('splits.pkl')
X_train = X_train.fillna(X_train.median())
X_val   = X_val.fillna(X_train.median())
X_test  = X_test.fillna(X_train.median())

# Combine train + val for cross-validation tuning
import pandas as pd
X_full = pd.concat([X_train, X_val])
y_full = pd.concat([y_train, y_val])
print(f"✅ Full training set for CV: {X_full.shape}")


# ─────────────────────────────────────────────────────────────
# 4.2  Cross-Validation Scorer
# ─────────────────────────────────────────────────────────────
def cv_rmse(model, X, y, n_splits=5):
    """Returns mean CV RMSE across k folds."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    for tr_idx, vl_idx in kf.split(X):
        Xtr, Xvl = X.iloc[tr_idx], X.iloc[vl_idx]
        ytr, yvl = y.iloc[tr_idx], y.iloc[vl_idx]
        model.fit(Xtr, ytr)
        preds  = model.predict(Xvl)
        scores.append(mean_squared_error(yvl, preds) ** 0.5)
    return np.mean(scores)


# ─────────────────────────────────────────────────────────────
# 4.3  Optuna Objective — XGBoost
# ─────────────────────────────────────────────────────────────
def xgb_objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 200, 1000),
        'max_depth':         trial.suggest_int('max_depth', 3, 10),
        'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample':         trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha':         trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda':        trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'min_child_weight':  trial.suggest_int('min_child_weight', 1, 20),
        'random_state': 42, 'n_jobs': -1, 'eval_metric': 'rmse',
    }
    model = xgb.XGBRegressor(**params)
    return cv_rmse(model, X_full, y_full, n_splits=5)


# ─────────────────────────────────────────────────────────────
# 4.4  Optuna Objective — LightGBM
# ─────────────────────────────────────────────────────────────
def lgb_objective(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 200, 1000),
        'num_leaves':       trial.suggest_int('num_leaves', 20, 150),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_samples':trial.suggest_int('min_child_samples', 5, 100),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'random_state': 42, 'n_jobs': -1, 'verbose': -1,
    }
    model = lgb.LGBMRegressor(**params)
    return cv_rmse(model, X_full, y_full, n_splits=5)


# ─────────────────────────────────────────────────────────────
# 4.5  Run Tuning with MLflow Logging
# ─────────────────────────────────────────────────────────────
def tune_model(name, objective, n_trials=50):
    print(f"\n{'='*55}")
    print(f"  TUNING {name} — {n_trials} trials")
    print(f"{'='*55}")

    study = optuna.create_study(
        direction='minimize',
        study_name=f'{name}_study',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10))

    study.optimize(objective, n_trials=n_trials,
                   show_progress_bar=True, n_jobs=1)

    best_params = study.best_params
    best_rmse   = study.best_value

    print(f"\n  Best CV RMSE : {best_rmse:.4f}")
    print(f"  Best params  : {best_params}")

    # Log to MLflow
    with mlflow.start_run(run_name=f'{name}_tuned'):
        mlflow.log_params(best_params)
        mlflow.log_metric('best_cv_rmse', best_rmse)

        # Retrain on full train set with best params
        if 'XGBoost' in name:
            final_model = xgb.XGBRegressor(**best_params, random_state=42)
        else:
            final_model = lgb.LGBMRegressor(**best_params, random_state=42, verbose=-1)

        final_model.fit(X_train, y_train)

        # Evaluate on val and test
        for split_name, Xs, ys in [('val', X_val, y_val), ('test', X_test, y_test)]:
            preds = final_model.predict(Xs)
            rmse  = mean_squared_error(ys, preds) ** 0.5
            r2    = r2_score(ys, preds)
            mlflow.log_metric(f'{split_name}_rmse', rmse)
            mlflow.log_metric(f'{split_name}_r2',   r2)
            print(f"  {split_name.upper()} RMSE={rmse:.4f}  R²={r2:.4f}")

        # Save model
        save_path = f'model_{name.lower().replace(" ","_")}_tuned.pkl'
        joblib.dump(final_model, save_path)
        mlflow.log_artifact(save_path)
        print(f"  Model saved → {save_path}")

    return final_model, best_params


# ─────────────────────────────────────────────────────────────
# 4.6  Learning Curves (to detect overfitting)
# ─────────────────────────────────────────────────────────────
def plot_learning_curves(model, X_train, y_train, X_val, y_val, name='Model'):
    import matplotlib.pyplot as plt

    sizes = np.linspace(0.1, 1.0, 10)
    train_scores, val_scores = [], []

    for size in sizes:
        n = int(len(X_train) * size)
        Xs, ys = X_train.iloc[:n], y_train.iloc[:n]

        # Refit on subset
        import copy
        m = copy.deepcopy(model)
        m.fit(Xs, ys)

        tr_rmse = mean_squared_error(ys,     m.predict(Xs))   ** 0.5
        vl_rmse = mean_squared_error(y_val,  m.predict(X_val)) ** 0.5
        train_scores.append(tr_rmse)
        val_scores.append(vl_rmse)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor='#0f1117')
    ax.set_facecolor('#1a1d2e')
    ax.plot(sizes * 100, train_scores, color='#7c83fd', lw=2, marker='o', label='Train RMSE')
    ax.plot(sizes * 100, val_scores,   color='#5af78e', lw=2, marker='s', label='Val RMSE')
    ax.fill_between(sizes * 100, train_scores, val_scores, alpha=0.1, color='#7c83fd')
    ax.set_xlabel('Training set size (%)', color='#c8cde8')
    ax.set_ylabel('RMSE',                  color='#c8cde8')
    ax.set_title(f'Learning Curves — {name}', color='white', fontsize=13)
    ax.legend()
    ax.tick_params(colors='#8892b0')
    plt.tight_layout()
    plt.savefig(f'learning_curve_{name.replace(" ","_")}.png', dpi=150,
                bbox_inches='tight', facecolor='#0f1117')
    print(f"  Learning curve saved → learning_curve_{name}.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mlflow.set_experiment("energy_consumption_regression")

    # Tune XGBoost (reduce n_trials to 20 for speed, use 50 for best results)
    best_xgb, xgb_params = tune_model('XGBoost', xgb_objective, n_trials=50)

    # Tune LightGBM
    best_lgb, lgb_params = tune_model('LightGBM', lgb_objective, n_trials=50)

    # Learning curves for best model
    plot_learning_curves(best_xgb, X_train, y_train, X_val, y_val, name='XGBoost')

    print("\n✅ Phase 4 complete.")
    print("   View MLflow UI: run →  mlflow ui  in your terminal")
    print("   Then open: http://localhost:5000")