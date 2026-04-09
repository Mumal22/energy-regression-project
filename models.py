# ============================================================
# PHASE 3: Model Building — Baseline → Advanced
# Linear → Random Forest → XGBoost → LightGBM → Neural Net
# ============================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model   import Ridge, Lasso
from sklearn.ensemble       import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing  import StandardScaler
from sklearn.pipeline       import Pipeline
from sklearn.metrics        import mean_squared_error, mean_absolute_error, r2_score
import xgboost  as xgb
import lightgbm as lgb


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  {name:<22} RMSE={rmse:7.3f}  MAE={mae:7.3f}  R²={r2:.4f}")
    return {'model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}


# ─────────────────────────────────────────────────────────────
# 3.1  Load Data
# ─────────────────────────────────────────────────────────────
def load_splits():
    X_train, X_val, X_test, y_train, y_val, y_test = joblib.load('splits.pkl')
    # Fill any remaining NaNs
    X_train = X_train.fillna(X_train.median())
    X_val   = X_val.fillna(X_train.median())
    X_test  = X_test.fillna(X_train.median())
    print(f"✅ Splits loaded — {X_train.shape[1]} features")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────
# 3.2  Baseline Models (Linear)
# ─────────────────────────────────────────────────────────────
def train_baselines(X_train, X_val, y_train, y_val):
    print("\n" + "="*55)
    print("  BASELINE MODELS")
    print("="*55)
    results = []

    for name, model in [
        ('Ridge Regression',  Ridge(alpha=1.0)),
        ('Lasso Regression',  Lasso(alpha=0.01, max_iter=5000)),
    ]:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model',  model),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        results.append(evaluate(name, y_val, preds))
        joblib.dump(pipe, f'model_{name.replace(" ","_").lower()}.pkl')

    return results


# ─────────────────────────────────────────────────────────────
# 3.3  Ensemble Models
# ─────────────────────────────────────────────────────────────
def train_ensembles(X_train, X_val, y_train, y_val):
    print("\n" + "="*55)
    print("  ENSEMBLE MODELS")
    print("="*55)
    results = []

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=12, min_samples_leaf=4,
        n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    results.append(evaluate('Random Forest', y_val, rf.predict(X_val)))
    joblib.dump(rf, 'model_rf.pkl')

    # XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        early_stopping_rounds=30,
        eval_metric='rmse', random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)], verbose=False)
    results.append(evaluate('XGBoost', y_val, xgb_model.predict(X_val)))
    joblib.dump(xgb_model, 'model_xgb.pkl')

    # LightGBM
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, random_state=42, n_jobs=-1,
        verbose=-1)
    lgb_model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
    results.append(evaluate('LightGBM', y_val, lgb_model.predict(X_val)))
    joblib.dump(lgb_model, 'model_lgb.pkl')

    return results


# ─────────────────────────────────────────────────────────────
# 3.4  Neural Network (PyTorch)
# ─────────────────────────────────────────────────────────────
def train_neural_net(X_train, X_val, y_train, y_val):
    print("\n" + "="*55)
    print("  NEURAL NETWORK (PyTorch)")
    print("="*55)

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # Scale features
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_vl = scaler.transform(X_val)

        # Convert to tensors
        X_tr_t = torch.FloatTensor(X_tr)
        y_tr_t = torch.FloatTensor(y_train.values).unsqueeze(1)
        X_vl_t = torch.FloatTensor(X_vl)
        y_vl_t = torch.FloatTensor(y_val.values).unsqueeze(1)

        train_ds = TensorDataset(X_tr_t, y_tr_t)
        loader   = DataLoader(train_ds, batch_size=256, shuffle=True)

        # Model architecture
        class EnergyNet(nn.Module):
            def __init__(self, in_features):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(256, 128),          nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(128, 64),            nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.1),
                    nn.Linear(64, 32),             nn.ReLU(),
                    nn.Linear(32, 1),
                )
            def forward(self, x):
                return self.net(x)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  Using device: {device}")

        model     = EnergyNet(X_tr.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        patience_count = 0
        EPOCHS = 100

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(Xb), yb)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_vl_t.to(device)).cpu().numpy().flatten()
                val_loss = mean_squared_error(y_val, val_pred) ** 0.5

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                torch.save(model.state_dict(), 'model_nn_best.pt')
            else:
                patience_count += 1

            if epoch % 20 == 0:
                print(f"  Epoch {epoch:3d} | Val RMSE: {val_loss:.4f}")

            if patience_count >= 15:
                print(f"  Early stopping at epoch {epoch}")
                break

        # Load best weights
        model.load_state_dict(torch.load('model_nn_best.pt', map_location=device))
        model.eval()
        with torch.no_grad():
            final_preds = model(X_vl_t.to(device)).cpu().numpy().flatten()

        result = evaluate('Neural Network', y_val, final_preds)
        joblib.dump({'scaler': scaler, 'architecture': 'EnergyNet'}, 'model_nn_meta.pkl')
        return [result]

    except ImportError:
        print("  PyTorch not installed. Run: pip install torch")
        return []


# ─────────────────────────────────────────────────────────────
# 3.5  Summary Table
# ─────────────────────────────────────────────────────────────
def print_summary(all_results):
    print("\n" + "="*55)
    print("  MODEL COMPARISON SUMMARY")
    print("="*55)
    df_res = pd.DataFrame(all_results).sort_values('RMSE')
    print(df_res.to_string(index=False))
    best = df_res.iloc[0]['model']
    print(f"\n🏆 Best model: {best}")
    df_res.to_csv('model_results.csv', index=False)
    print("✅ Results saved → model_results.csv")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    results  = train_baselines(X_train, X_val, y_train, y_val)
    results += train_ensembles(X_train, X_val, y_train, y_val)
    results += train_neural_net(X_train, X_val, y_train, y_val)

    print_summary(results)
    print("\n✅ Phase 3 complete. Proceed to Phase 4 (Tuning).")