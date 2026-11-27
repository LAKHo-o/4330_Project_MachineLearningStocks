"""
8_deep_learning_ablation.py
---------------------------
Standalone Deep Learning Ablation & Portfolio Backtest Benchmark for MachineLearningStocks.

Compares Random Forest (reference baseline) against 6 Deep Learning architectures under
the exact same chronological leakage-free split (70/15/15 + 20-day gap, target > 15%):
  1. Tab-MLP (128-64-32)
  2. Tab-ResNet (Residual Tabular Network)
  3. 1D-CNN (1D Convolution across fundamental ratios)
  4. 2D-CNN (7x7 reshaped 2D Convolution)
  5. LSTM (Ticker-Overlap: standard chronological split where tickers overlap train/test)
  6. LSTM (Unseen Tickers: strict ticker-disjoint chronological test)
  7. GRU  (Unseen Tickers: strict ticker-disjoint chronological test)

Outputs:
  - reports/dl_ablation_results.csv
  - reports/chart8_dl_ablation.png
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & REPRODUCIBILITY
# ==============================================================================
SEED = 42
GAP_DAYS = 20
TARGET_THRESHOLD = 15.0  # >15% excess return over S&P 500
SEQ_LEN = 4              # Sequence length for LSTM / GRU
BATCH_SIZE = 64
MAX_EPOCHS = 40
PATIENCE = 7
LR = 1e-3

INITIAL_CAPITAL = 100_000.0
HOLD_DAYS = 20
TOP_K = 3
COST_BPS = 5.0           # 5 bps one-way transaction cost
CASH_ANNUAL_RATE = 0.03  # 3% annualised cash yield

DATA_PATH = "keystats.csv"
PRICES_PATH = "stock_prices.csv"
OUTPUT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Running Deep Learning Ablation on device: {DEVICE}")


# ==============================================================================
# 2. DATA LOADING & CHRONOLOGICAL SPLIT
# ==============================================================================
def load_and_split_data(csv_path=DATA_PATH):
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Auto-detect excess return columns (case-insensitive)
    col_map = {c.lower().strip(): c for c in df.columns}
    if "difference" in col_map:
        excess = df[col_map["difference"]]
    else:
        stock_col = next((c for k, c in col_map.items() if "stock" in k and "change" in k), None)
        sp500_col = next((c for k, c in col_map.items() if ("sp500" in k or "sp 500" in k) and "change" in k), None)
        if stock_col is None or sp500_col is None:
            raise KeyError(f"Cannot find return columns. Available columns: {list(df.columns[:12])}")
        excess = df[stock_col] - df[sp500_col]
    df["Target"] = (excess > TARGET_THRESHOLD).astype(int)

    # Exclude metadata and target/return columns (case-insensitive to prevent leakage)
    exclude_lower = {
        "date", "unix", "ticker", "price", "stock_p_change",
        "sp500", "sp500_p_change", "difference", "status", "target"
    }
    feature_cols = [
        c for c in df.columns
        if c.lower().strip() not in exclude_lower
        and not ("stock" in c.lower() and "change" in c.lower())
        and not (("sp500" in c.lower() or "sp 500" in c.lower()) and "change" in c.lower())
    ]

    # Replace inf with NaN
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    # Strict 70 / 15 / 15 chronological split with 20-day gap between train & val
    n = len(df)
    train_end_idx = int(n * 0.70)
    val_end_idx = int(n * 0.85)

    train_df = df.iloc[:train_end_idx].copy()
    train_max_date = train_df["Date"].max()
    gap_cutoff = train_max_date + pd.Timedelta(days=GAP_DAYS)

    val_df = df.iloc[train_end_idx:val_end_idx].copy()
    val_df = val_df[val_df["Date"] > gap_cutoff].copy()
    test_df = df.iloc[val_end_idx:].copy()

    # Leakage-free imputation & scaling (fit on TRAIN only)
    medians = train_df[feature_cols].median()
    for subset in (train_df, val_df, test_df):
        subset[feature_cols] = subset[feature_cols].fillna(medians).fillna(0.0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_val = scaler.transform(val_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)

    y_train = train_df["Target"].values
    y_val = val_df["Target"].values
    y_test = test_df["Target"].values

    print(f"[INFO] Features: {len(feature_cols)} | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return (
        train_df, val_df, test_df,
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_cols, scaler
    )


# ==============================================================================
# 3. PYTORCH ARCHITECTURES
# ==============================================================================
class TabMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TabResNet(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden)
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden)
        )
        self.relu = nn.ReLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.input_layer(x)
        h = self.relu(h + self.block1(h))
        h = self.relu(h + self.block2(h))
        return self.head(h).squeeze(-1)


class Tab1DCNN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, F)
        h = self.conv(x).squeeze(-1)
        return self.fc(h).squeeze(-1)


class Tab2DCNN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.grid_size = int(np.ceil(np.sqrt(in_dim)))  # 7x7 for 41-43 features
        self.pad_dim = self.grid_size * self.grid_size - in_dim
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):
        if self.pad_dim > 0:
            x = nn.functional.pad(x, (0, self.pad_dim))
        x = x.view(-1, 1, self.grid_size, self.grid_size)
        h = self.conv(x).view(x.size(0), -1)
        return self.fc(h).squeeze(-1)


class SeqRNN(nn.Module):
    def __init__(self, in_dim, hidden=64, rnn_type="LSTM"):
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ==============================================================================
# 4. TRAINING & EVALUATION UTILITIES
# ==============================================================================
def train_pytorch_model(model, X_tr, y_tr, X_va, y_va):
    set_seed(SEED)
    model = model.to(DEVICE)

    pos_count = max(y_tr.sum(), 1)
    neg_count = max(len(y_tr) - pos_count, 1)
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=BATCH_SIZE, shuffle=True
    )

    best_auc = -1.0
    best_state = None
    no_improve = 0

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)

    for epoch in range(MAX_EPOCHS):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
        va_auc = roc_auc_score(y_va, va_probs)

        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_proba_pytorch(model, X):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        return torch.sigmoid(model(X_t)).cpu().numpy()


def find_best_threshold(y_true, probs):
    best_t, best_f1 = 0.50, -1.0
    for t in np.arange(0.30, 0.70, 0.05):
        f1 = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def build_ticker_sequences(df, X_scaled, seq_len=SEQ_LEN):
    """Build backward-looking per-ticker sequences without future leakage."""
    df_temp = df[["Date", "Ticker", "Target"]].copy().reset_index(drop=True)
    df_temp["row_idx"] = np.arange(len(df_temp))

    seqs, targets, meta_rows = [], [], []
    for ticker, grp in df_temp.groupby("Ticker"):
        grp = grp.sort_values("Date")
        idxs = grp["row_idx"].values
        for i in range(len(idxs)):
            start = max(0, i - seq_len + 1)
            window = X_scaled[idxs[start:i + 1]]
            if len(window) < seq_len:
                pad = np.repeat(window[0:1], seq_len - len(window), axis=0)
                window = np.vstack([pad, window])
            seqs.append(window)
            targets.append(grp["Target"].iloc[i])
            meta_rows.append(idxs[i])

    return np.array(seqs, dtype=np.float32), np.array(targets), np.array(meta_rows)


# ==============================================================================
# 5. 20-DAY TOP-3 PORTFOLIO BACKTEST ENGINE
# ==============================================================================
def load_price_matrix(prices_path=PRICES_PATH):
    if not os.path.exists(prices_path):
        print(f"[WARN] {prices_path} not found. Portfolio metrics will be NaN.")
        return None
    px = pd.read_csv(prices_path)
    date_col = "Date" if "Date" in px.columns else px.columns[0]
    px[date_col] = pd.to_datetime(px[date_col])
    px = px.set_index(date_col).sort_index()
    px.columns = [str(c).strip().upper() for c in px.columns]
    return px


def run_20d_portfolio_backtest(test_meta_df, probs, price_df):
    """
    20-trading-day Top-3 Equal-Weighted Portfolio Simulation:
    $100,000 initial capital, 5 bps one-way cost, 3% annualised cash yield.
    """
    if price_df is None or len(test_meta_df) == 0:
        return np.nan, np.nan, np.nan

    eval_df = test_meta_df[["Date", "Ticker"]].copy().reset_index(drop=True)
    eval_df["Ticker"] = eval_df["Ticker"].astype(str).str.strip().str.upper()
    eval_df["Prob"] = probs
    eval_df = eval_df.sort_values("Date")

    trading_dates = price_df.index
    start_date = eval_df["Date"].min()
    end_date = eval_df["Date"].max()
    sim_dates = trading_dates[(trading_dates >= start_date) & (trading_dates <= end_date)]
    if len(sim_dates) < HOLD_DAYS:
        return np.nan, np.nan, np.nan

    equity = INITIAL_CAPITAL
    equity_curve = [equity]
    daily_cash_rate = (1.0 + CASH_ANNUAL_RATE) ** (1.0 / 252.0) - 1.0
    cost_rate = COST_BPS / 10_000.0

    i = 0
    while i < len(sim_dates) - 1:
        rebal_date = sim_dates[i]
        next_i = min(i + HOLD_DAYS, len(sim_dates) - 1)
        exit_date = sim_dates[next_i]

        # Use signals available within the past 90 days up to rebal_date
        window_sigs = eval_df[
            (eval_df["Date"] <= rebal_date) &
            (eval_df["Date"] >= rebal_date - pd.Timedelta(days=90))
        ]
        if not window_sigs.empty:
            latest_per_ticker = window_sigs.sort_values("Date").groupby("Ticker").tail(1)
            candidates = latest_per_ticker.sort_values("Prob", ascending=False)
            valid_picks = [
                t for t in candidates["Ticker"].values
                if t in price_df.columns
                and pd.notna(price_df.loc[rebal_date, t])
                and pd.notna(price_df.loc[exit_date, t])
                and price_df.loc[rebal_date, t] > 0
            ][:TOP_K]
        else:
            valid_picks = []

        period_dates = sim_dates[i + 1: next_i + 1]
        if len(valid_picks) > 0:
            entry_eq = equity * (1.0 - cost_rate)
            alloc = entry_eq / len(valid_picks)
            shares = {t: alloc / price_df.loc[rebal_date, t] for t in valid_picks}
            for d in period_dates:
                day_val = sum(
                    shares[t] * (price_df.loc[d, t] if pd.notna(price_df.loc[d, t]) else price_df.loc[rebal_date, t])
                    for t in valid_picks
                )
                equity_curve.append(day_val)
            equity = equity_curve[-1] * (1.0 - cost_rate)
            equity_curve[-1] = equity
        else:
            for _ in period_dates:
                equity *= (1.0 + daily_cash_rate)
                equity_curve.append(equity)

        i = next_i

    eq_series = pd.Series(equity_curve)
    total_ret = (eq_series.iloc[-1] / INITIAL_CAPITAL - 1.0) * 100.0
    daily_rets = eq_series.pct_change().dropna()
    sharpe = (daily_rets.mean() / daily_rets.std() * np.sqrt(252)) if daily_rets.std() > 0 else 0.0
    max_dd = ((eq_series / eq_series.cummax()) - 1.0).min() * 100.0
    return total_ret, sharpe, abs(max_dd)


# ==============================================================================
# 6. MAIN BENCHMARK PIPELINE
# ==============================================================================
def main():
    (
        train_df, val_df, test_df,
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_cols, _
    ) = load_and_split_data()

    price_df = load_price_matrix()
    in_dim = X_train.shape[1]
    results = []

    def evaluate_and_record(name, category, y_true, probs, meta_df, thresh):
        preds = (probs >= thresh).astype(int)
        auc = roc_auc_score(y_true, probs)
        f1 = f1_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        tot_ret, sharpe, mdd = run_20d_portfolio_backtest(meta_df, probs, price_df)

        results.append({
            "Model": name,
            "Category": category,
            "Test_AUC": round(auc, 4),
            "F1_Score": round(f1, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Return_20d_%": round(tot_ret, 2) if pd.notna(tot_ret) else np.nan,
            "Sharpe_20d": round(sharpe, 2) if pd.notna(sharpe) else np.nan,
            "MaxDD_%": round(mdd, 2) if pd.notna(mdd) else np.nan,
        })
        print(f"  -> {name:24s} | AUC: {auc:.4f} | F1: {f1:.4f} | 20d Ret: {tot_ret:+.2f}% | Sharpe: {sharpe:.2f}")

    # 1. Reference Baseline: Random Forest
    print("\n[1/7] Training Reference Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_val_p = rf.predict_proba(X_val)[:, 1]
    rf_t = find_best_threshold(y_val, rf_val_p)
    evaluate_and_record("Random Forest (Ref)", "Tree", y_test, rf.predict_proba(X_test)[:, 1], test_df, rf_t)

    # 2–5. Tabular Deep Learning Models (MLP, ResNet, 1D-CNN, 2D-CNN)
    tabular_dl = [
        ("Tab-MLP (128-64-32)", TabMLP(in_dim)),
        ("Tab-ResNet", TabResNet(in_dim)),
        ("1D-CNN", Tab1DCNN(in_dim)),
        ("2D-CNN (7x7)", Tab2DCNN(in_dim)),
    ]
    for idx, (name, net) in enumerate(tabular_dl, start=2):
        print(f"\n[{idx}/7] Training {name}...")
        trained = train_pytorch_model(net, X_train, y_train, X_val, y_val)
        va_p = predict_proba_pytorch(trained, X_val)
        te_p = predict_proba_pytorch(trained, X_test)
        best_t = find_best_threshold(y_val, va_p)
        evaluate_and_record(name, "DL-Tabular", y_test, te_p, test_df, best_t)

    # 6–7. Sequence Models: LSTM (Ticker-Overlap vs. Unseen Tickers) & GRU (Unseen Tickers)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_X = np.vstack([X_train, X_val, X_test])
    seqs, seq_y, meta_idx = build_ticker_sequences(full_df, full_X, SEQ_LEN)

    n_tr = len(train_df)
    n_tr_va = len(train_df) + len(val_df)

    tr_mask = meta_idx < n_tr
    va_mask = (meta_idx >= n_tr) & (meta_idx < n_tr_va)
    te_mask = meta_idx >= n_tr_va

    # 6. LSTM (Ticker-Overlap - Leaky)
    print("\n[6/7] Training LSTM (Ticker-Overlap)...")
    lstm_overlap = train_pytorch_model(
        SeqRNN(in_dim, rnn_type="LSTM"),
        seqs[tr_mask], seq_y[tr_mask], seqs[va_mask], seq_y[va_mask]
    )
    va_p = predict_proba_pytorch(lstm_overlap, seqs[va_mask])
    te_p = predict_proba_pytorch(lstm_overlap, seqs[te_mask])
    best_t = find_best_threshold(seq_y[va_mask], va_p)
    evaluate_and_record("LSTM (Ticker-Overlap)", "DL-Leaky", seq_y[te_mask], te_p, full_df.iloc[meta_idx[te_mask]], best_t)

    # 7. Strict Unseen-Ticker Split (Hold out 30% of tickers from training completely)
    all_tickers = np.sort(full_df["Ticker"].unique())
    rng = np.random.RandomState(SEED)
    unseen_tickers = set(rng.choice(all_tickers, size=int(len(all_tickers) * 0.30), replace=False))
    is_unseen = full_df["Ticker"].iloc[meta_idx].isin(unseen_tickers).values

    tr_seen = tr_mask & (~is_unseen)
    va_seen = va_mask & (~is_unseen)
    te_unseen = te_mask & is_unseen

    print("\n[7/7] Training LSTM & GRU (Strict Unseen Tickers)...")
    for rnn_name in ("LSTM", "GRU"):
        rnn_model = train_pytorch_model(
            SeqRNN(in_dim, rnn_type=rnn_name),
            seqs[tr_seen], seq_y[tr_seen], seqs[va_seen], seq_y[va_seen]
        )
        va_p = predict_proba_pytorch(rnn_model, seqs[va_seen])
        te_p = predict_proba_pytorch(rnn_model, seqs[te_unseen])
        best_t = find_best_threshold(seq_y[va_seen], va_p)
        evaluate_and_record(f"{rnn_name} (Unseen Tickers)", "DL-Sequence", seq_y[te_unseen], te_p, full_df.iloc[meta_idx[te_unseen]], best_t)

    # Save CSV
    res_df = pd.DataFrame(results)
    csv_out = os.path.join(OUTPUT_DIR, "dl_ablation_results.csv")
    res_df.to_csv(csv_out, index=False)
    print(f"\n[DONE] Saved ablation table to {csv_out}\n")
    print(res_df.to_string(index=False))

    # Plot Dual-Panel Figure (chart8_dl_ablation.png)
    plot_ablation_chart(res_df, os.path.join(OUTPUT_DIR, "chart8_dl_ablation.png"))


def plot_ablation_chart(res_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    color_map = {
        "Tree": "#2E8B57",        # Green (Reference RF)
        "DL-Tabular": "#6C8EAD",  # Steel Blue
        "DL-Leaky": "#E07A5F",    # Coral/Red Warning (Overlap)
        "DL-Sequence": "#4A5568"  # Dark Slate (Unseen)
    }
    colors = [color_map[c] for c in res_df["Category"]]
    x = np.arange(len(res_df))

    # Left: Test ROC-AUC
    bars1 = axes[0].bar(x, res_df["Test_AUC"], color=colors, edgecolor="black", linewidth=0.6)
    axes[0].axhline(0.50, color="red", linestyle="--", linewidth=1, label="Random Guessing (0.50)")
    axes[0].set_title("Deep Learning Ablation: Test ROC-AUC (Target > 15%)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].set_ylim(0.40, 0.78)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(res_df["Model"], rotation=28, ha="right", fontsize=9)
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: 20-Day Portfolio Total Return (%)
    ret_vals = res_df["Return_20d_%"].fillna(0.0)
    bars2 = axes[1].bar(x, ret_vals, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("20-Day Top-3 Portfolio Total Return (%)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Total Return (%)")
    y_min, y_max = min(0.0, ret_vals.min()), max(5.0, ret_vals.max())
    pad = (y_max - y_min) * 0.15
    axes[1].set_ylim(y_min - pad if y_min < 0 else 0, y_max + pad)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(res_df["Model"], rotation=28, ha="right", fontsize=9)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars2:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = (y_max - y_min) * 0.02 * (1 if h >= 0 else -1)
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}%", ha="center", va=va, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[DONE] Saved chart to {out_path}")


if __name__ == "__main__":
    main()