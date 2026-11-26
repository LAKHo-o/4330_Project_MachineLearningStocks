from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")

# ============================================================
# 0. 基本設定 (與 final_model.py 保持完全一致)
# ============================================================
RANDOM_STATE = 42
GAP_DAYS = 20
THRESHOLDS = [0, 5, 10, 15]
TARGET_THRESHOLD = 15

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)


def find_file(filename: str) -> Path:
    candidates = [
        ROOT / filename,
        ROOT / "data" / filename,
        ROOT / "MachineLearningStocks" / filename,
        ROOT / "data" / "raw" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Cannot find {filename}. Please place it in the repo root or data/ folder."
    )


def load_and_split():
    df = pd.read_csv(find_file("keystats.csv"))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train = df.iloc[:train_end].copy()
    val_raw = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    # 20-day isolation buffer between Train and Validation
    train_last_date = train["Date"].max()
    val_start_date = train_last_date + pd.Timedelta(days=GAP_DAYS)
    val = val_raw[val_raw["Date"] >= val_start_date].copy()

    drop_cols = ["Date", "Unix", "Ticker", "stock_p_change", "SP500_p_change"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    # Fit median imputation strictly on Training set
    train_median = train[feature_cols].median(numeric_only=True)
    X_train = train[feature_cols].fillna(train_median)
    X_val = val[feature_cols].fillna(train_median)
    X_test = test[feature_cols].fillna(train_median)

    return train, val, test, X_train, X_val, X_test, feature_cols


def make_label(df: pd.DataFrame, threshold: int) -> pd.Series:
    return (df["stock_p_change"] - df["SP500_p_change"] > threshold).astype(int)


# ============================================================
# 1. 實驗 A：多門檻敏感度分析 (0%, 5%, 10%, 15%)
# ============================================================
def run_threshold_sensitivity(train, val, test, X_train, X_val, X_test):
    print("=" * 65)
    print("EXPERIMENT A: Outperformance Threshold Sensitivity (0% - 15%)")
    print("=" * 65)

    rows = []
    for th in THRESHOLDS:
        y_train = make_label(train, th)
        y_val = make_label(val, th)
        y_test = make_label(test, th)

        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)

        val_probs = rf.predict_proba(X_val)[:, 1]
        test_probs = rf.predict_proba(X_test)[:, 1]
        test_pred = (test_probs > 0.50).astype(int)

        val_auc = roc_auc_score(y_val, val_probs)
        test_auc = roc_auc_score(y_test, test_probs)
        test_acc = accuracy_score(y_test, test_pred)
        test_rec = recall_score(y_test, test_pred, zero_division=0)
        test_f1 = f1_score(y_test, test_pred, zero_division=0)

        rows.append(
            {
                "Threshold (%)": f">{th}%",
                "Pos_Rate_Test": round(y_test.mean(), 4),
                "Val_AUC": round(val_auc, 4),
                "Test_AUC": round(test_auc, 4),
                "Test_Acc": round(test_acc, 4),
                "Test_Recall": round(test_rec, 4),
                "Test_F1": round(test_f1, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    res_df.to_csv(OUT / "threshold_sensitivity.csv", index=False)
    return res_df


# ============================================================
# 2. 實驗 B：跨架構模型對比 (LR, SVM, GB, RF, MLP)
# ============================================================
def run_model_benchmark(train, val, test, X_train, X_val, X_test):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT B: Cross-Architecture Benchmark (Target > {TARGET_THRESHOLD}%)")
    print("=" * 65)

    # Combine Train + Val for final fit under chronological holdout
    X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_full = pd.concat(
        [make_label(train, TARGET_THRESHOLD), make_label(val, TARGET_THRESHOLD)],
        axis=0,
    ).reset_index(drop=True)
    y_test = make_label(test, TARGET_THRESHOLD)

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
        "MLP (128-64-32)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64, 32),
                        activation="relu",
                        alpha=1e-4,
                        learning_rate_init=0.001,
                        early_stopping=True,
                        n_iter_no_change=15,
                        max_iter=300,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_full, y_full)
        test_probs = model.predict_proba(X_test)[:, 1]
        test_pred = (test_probs > 0.50).astype(int)

        rows.append(
            {
                "Model": name,
                "Test_AUC": round(roc_auc_score(y_test, test_probs), 4),
                "Test_Acc": round(accuracy_score(y_test, test_pred), 4),
                "Test_Recall": round(recall_score(y_test, test_pred, zero_division=0), 4),
                "Test_F1": round(f1_score(y_test, test_pred, zero_division=0), 4),
            }
        )

    res_df = pd.DataFrame(rows).sort_values("Test_AUC", ascending=False).reset_index(drop=True)
    print(res_df.to_string(index=False))
    res_df.to_csv(OUT / "model_benchmark.csv", index=False)
    return res_df


# ============================================================
# 3. 視覺化輸出 (1x2 圖表)
# ============================================================
def plot_results(th_df: pd.DataFrame, bm_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Threshold Sensitivity
    axes[0].plot(
        th_df["Threshold (%)"],
        th_df["Test_AUC"],
        marker="o",
        linewidth=2.5,
        color="#1f77b4",
        label="Test AUC",
    )
    axes[0].plot(
        th_df["Threshold (%)"],
        th_df["Val_AUC"],
        marker="s",
        linestyle="--",
        linewidth=2,
        color="#ff7f0e",
        label="Validation AUC",
    )
    for i, v in enumerate(th_df["Test_AUC"]):
        axes[0].text(i, v + 0.008, f"{v:.4f}", ha="center", fontweight="bold")
    axes[0].set_title("Outperformance Threshold Sensitivity (RF)", fontweight="bold")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_ylim(0.45, 0.72)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Right: Model Benchmark
    colors = ["#2ca02c" if m == "Random Forest" else "#7f9db9" for m in bm_df["Model"]]
    axes[1].bar(bm_df["Model"], bm_df["Test_AUC"], color=colors)
    for i, v in enumerate(bm_df["Test_AUC"]):
        axes[1].text(i, v + 0.008, f"{v:.4f}", ha="center", fontweight="bold")
    axes[1].set_title(f"Cross-Architecture Test AUC (Target > {TARGET_THRESHOLD}%)", fontweight="bold")
    axes[1].set_ylabel("Test ROC-AUC")
    axes[1].set_ylim(0.45, 0.75)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = OUT / "chart7_benchmark_and_threshold.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n✅ Saved benchmark chart to: {save_path}")


def main():
    print("Loading keystats.csv and applying chronological split...")
    train, val, test, X_train, X_val, X_test, feature_cols = load_and_split()
    print(
        f"Train: {len(train)} | Val: {len(val)} (Gap={GAP_DAYS}d) | "
        f"Test: {len(test)} | Features: {len(feature_cols)}\n"
    )

    th_df = run_threshold_sensitivity(train, val, test, X_train, X_val, X_test)
    bm_df = run_model_benchmark(train, val, test, X_train, X_val, X_test)
    plot_results(th_df, bm_df)
    print(f"✅ Saved CSVs to: {OUT / 'threshold_sensitivity.csv'} & {OUT / 'model_benchmark.csv'}")


if __name__ == "__main__":
    main()