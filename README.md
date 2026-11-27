# Analysis and Improvement of a Machine Learning-Based Stock Prediction System

**Course:** COMP 4330SEF — Advanced Programming and AI Algorithms (Autumn Term 2026)  
**Institution:** School of Science and Technology, Hong Kong Metropolitan University (HKMU)  
**Group:** Session P06, Group 04  

---

## 1. Project Overview

This project audits, diagnoses, and enhances the open-source equity prediction pipeline [**MachineLearningStocks**](https://github.com/robertmartin8/MachineLearningStocks) (Martin, 2018). While the original repository reports approximately **81% classification accuracy** using a Random Forest classifier on S&P 500 fundamental ratios, our diagnostic investigation demonstrates that this figure is an artifact of temporal data leakage caused by randomized train–test splitting across overlapping annual forward-return labels.

To transform the baseline into a rigorous, leakage-free quantitative research pipeline, we introduce four core enhancements:
1. **Two-Tier Leakage-Free Validation:** Replaces random splitting with a strict chronological holdout (`70% / 15% / 15%`) incorporating a **20-day isolation buffer** (`GAP_DAYS = 20`) and a **2009–2013 expanding-window walk-forward framework** with a **2-year purge gap** (`GAP_YEARS = 2`).
2. **Noise-Filtered Target & Feature Engineering:** Raises the annual outperformance threshold from 10% to **15%** based on empirical threshold sensitivity analysis, and augments the 43 static fundamental ratios with per-ticker 6-period rolling averages (**MA6**), expanding the feature space to **86 dimensions** with training-only median imputation.
3. **Model Benchmarking, Deep Learning Ablation & OOB Calibration:** Benchmarks Random Forest against Logistic Regression, Gradient Boosting, SVM, and MLP under identical chronological splits, alongside a standalone PyTorch deep learning ablation (`Tab-MLP`, `Tab-ResNet`, `1D/2D-CNN`, `GRU`, and `LSTM` under ticker-overlap vs. strictly unseen-ticker splits). Decision thresholds are calibrated via Out-of-Bag (**OOB**) probability estimates (`tau = 0.50`) without touching holdout test data.
4. **Dual-Layer Backtesting & Risk Discipline:** Decouples signal horizon sensitivity (`5 / 20 / 60` trading days) from institutional portfolio simulation (`$100,000` capital, 20-day compounding cycle, Top-3 equal weighting, 5 bps one-way transaction cost, 3% cash yield, and an S&P 500 **Golden Cross** macro trend filter).

---

## 2. Repository Structure & Script Guide

All scripts resolve data files (`keystats.csv`, `stock_prices.csv`, `sp500_index.csv`, `keystats_extended.csv`) relative to the repository root and export tables and charts to the `reports/` directory.

| Script | Role & Experiment | Key Outputs (`reports/`) |
| :--- | :--- | :--- |
| **`final_model.py`** | Main regularized Random Forest pipeline (`43 -> 86` MA6 features, `GAP_DAYS = 20`, OOB F1 calibration) and multi-horizon signal sensitivity backtest (`5 / 20 / 60` days, `$1,000`, 0.2% round-trip cost, `-10%` SL / `+30%` TP). | `final_results.csv` |
| **`1_walk_forward.py`** | Expanding-window walk-forward validation (`2009–2013`, `GAP_YEARS = 2`) comparing Leaky ML, Improved ML, Improved ML + Golden Cross (`GC`) Filter, and Buy & Hold SPY (`$100,000`, 20-day hold, Top-3, 5 bps cost, 3% cash yield). | `walk_forward_comparison.png` |
| **`2_visualize_metrics.py`** | Clean chronological holdout portfolio simulation comparing Baseline (43f), Improved (43 + MA6), and S&P 500 under `$100,000` capital, 20-day cycle, Top-3, and 5 bps cost. | `portfolio_metrics_clean.csv`, `chart4_ma6_effect.png` |
| **`3_proof_of_leakage.py`** | Visualizes date interleaving in the original randomized split (`81.00%` illusory accuracy) vs. strict chronological splitting (`66.12%` honest accuracy). | `chart5_leakage_proof.png` |
| **`4_proof_of_improvement.py`** | Scans 20-day test windows to illustrate post-drawdown recovery resilience (`2013-01-22` to `2013-03-14`: `+5.8%` vs. `+2.4%` baseline). | `chart5_proof_difference.png` |
| **`5_predict_latest.py`** | Retrains the `MA6 + OOB` Random Forest on extended Yahoo Finance data (`keystats_extended.csv`) to generate ranked 2026 cross-sectional predictions. | `latest_predictions.csv` |
| **`6_plot_architecture.py`** | Generates the six-stage automated ML system architecture diagram. | `chart6_system_architecture.png` |
| **`7_model_and_threshold_benchmark.py`** | Reproduces (A) outperformance threshold sensitivity (`>0%` to `>15%`) and (B) cross-architecture benchmarking (`RF`, `LR`, `GB`, `SVM`, `MLP`) under the 20-day chronological split. | `threshold_sensitivity.csv`, `model_benchmark.csv`, `chart7_benchmark_and_threshold.png` |
| **`8_deep_learning_ablation.py`** | Standalone PyTorch deep learning ablation (GPU/CPU) comparing Reference Random Forest against 7 neural variants (`Tab-MLP`, `Tab-ResNet`, `1D/2D-CNN`, `GRU`, and `LSTM` under ticker-overlap vs. unseen-ticker splits) on both ROC-AUC and 20-day Top-3 portfolio returns. | `dl_ablation_results.csv`, `chart8_dl_ablation.png` |
| **`plot_holding_horizon.py`** | Generates the grouped bar chart comparing Baseline RF vs. Improved RF (`MA6 + OOB`) across `5-day`, `20-day`, and `60-day` holding horizons. | `chart_holding_horizon.png` |

---

## 3. Key Empirical Results

### 3.1 Threshold Sensitivity & Cross-Architecture Benchmarking (`7_model_and_threshold_benchmark.py`)
Under strict chronological splitting (`Train: 6,077 | Val: 1,206 | Test: 1,303`, `GAP_DAYS = 20`), raising the outperformance threshold monotonically improves signal discrimination:
- **Threshold Sensitivity (RF, 43 features):** Test AUC rises from `0.5084` (`>0%`) $\rightarrow$ `0.5218` (`>5%`) $\rightarrow$ `0.5944` (`>10%`) $\rightarrow$ **`0.6400`** (`>15%`).
- **Cross-Architecture Benchmark (`>15%` target, Train+Val fit):**

| Model Architecture | Test ROC-AUC | Test Accuracy | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.6773** | 0.7191 | **0.2038** | **0.2907** |
| Logistic Regression | 0.6410 | 0.7229 | 0.1793 | 0.2677 |
| Gradient Boosting | 0.6387 | 0.7291 | 0.1087 | 0.1848 |
| SVM (RBF) | 0.5291 | 0.7229 | 0.0788 | 0.1384 |
| MLP (128-64-32) | 0.4750 | 0.6738 | 0.1277 | 0.1811 |

### 3.2 Standalone Deep Learning Ablation (`8_deep_learning_ablation.py`)
Evaluated under the identical chronological split (`70/15/15`, `GAP_DAYS = 20`, target `>15%`) and 20-day Top-3 portfolio backtest engine:

| Model Architecture | Category | Test ROC-AUC | F1-Score | 20d Return (%) | Sharpe | Max DD (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Ref)** | Tree | **0.6566** | **0.4729** | **+74.54%** | **1.80** | **12.20%** |
| Tab-MLP (128-64-32) | DL-Tabular | 0.5973 | 0.4382 | +56.78% | 1.18 | 25.64% |
| Tab-ResNet | DL-Tabular | 0.5810 | 0.4246 | +46.54% | 1.27 | 12.27% |
| 1D-CNN | DL-Tabular | 0.5800 | 0.4457 | +46.48% | 1.13 | 22.98% |
| 2D-CNN (7x7) | DL-Tabular | 0.6410 | 0.4609 | +10.98% | 0.55 | 14.43% |
| LSTM (Ticker-Overlap) | DL-Leaky | 0.5942 | 0.4558 | +70.31% | 1.44 | 25.51% |
| LSTM (Unseen Tickers) | DL-Sequence | 0.5220 | 0.3682 | +7.33% | 0.35 | 20.02% |
| GRU (Unseen Tickers) | DL-Sequence | 0.5463 | 0.3978 | +3.45% | 0.24 | 19.76% |

- **Key Findings:** Global ranking accuracy does not guarantee top-decile alpha (`2D-CNN` reached `0.6410` AUC but returned only `+10.98%` in Top-3 execution), and sequence models suffered from severe ticker memorization—with `LSTM` collapsing from `+70.31%` under ticker overlap to `0.5220` AUC (`+7.33%`) on strictly unseen tickers.

### 3.3 Feature Augmentation & Portfolio Simulation (`final_model.py` & `2_visualize_metrics.py`)
- **Signal Enhancement (`final_model.py`):** Adding per-ticker `MA6` smoothing (`86` features) with OOB F1 calibration (`tau = 0.50`) elevates Test AUC to **`0.6789`** and Test F1 to **`0.3014`**.
- **Institutional Portfolio Backtest (`$100,000`, 20-day compounding cycle, Top-3, 5 bps one-way cost):**

| Strategy / Benchmark | Total Return (%) | CAGR (%) | Sharpe Ratio | Max Drawdown (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline RF (43 Features)** | 48.9 | 40.1 | 2.25 | 13.2 |
| **Improved RF (43 + MA6)** | **51.1** | **41.8** | **2.31** | 13.2 |
| **Improved RF + GC Filter** | 45.5 | 37.6 | 2.05 | **7.4** |
| **S&P 500 Market Benchmark** | 21.6 | 18.1 | 1.86 | 7.4 |

### 3.4 Live 2026 Out-of-Sample Deployment (`5_predict_latest.py`)
Generated on **September 30, 2026** (Top-3 highest-confidence picks: `KO` 0.82, `PBI` 0.81, `DVA` 0.75) and tracked through **October 30, 2026**:
- **Top-3 Core Portfolio:** **`+5.47%`**
- **All-10 Equal-Weight Universe:** **`+2.89%`**
- **S&P 500 (`SPY`) Benchmark:** `-0.91%`

---

## 4. Quick Start

### Prerequisites
Install the core Python packages (Python 3.9+ recommended):
```bash
python -m pip install numpy pandas scikit-learn matplotlib
```

To run the standalone PyTorch Deep Learning Ablation (`src/8_deep_learning_ablation.py`), also install PyTorch (automatically detects CUDA GPU or falls back to CPU):
```bash
# Example for NVIDIA CUDA 12.8:
python -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# Or CPU-only:
# python -m pip install torch
```

### Running the Pipeline
Ensure the dataset files (`keystats.csv`, `stock_prices.csv`, `sp500_index.csv`, and `keystats_extended.csv` for live inference) are placed in the repository root (or `data/` folder), then run the scripts from the repository root:

```bash
# 1. Diagnose data leakage
python src/3_proof_of_leakage.py

# 2. Run threshold sensitivity, classical ML benchmark, and PyTorch DL ablation
python src/7_model_and_threshold_benchmark.py
python src/8_deep_learning_ablation.py

# 3. Train final MA6 + OOB Random Forest & plot holding-horizon sensitivity
python src/final_model.py
python src/plot_holding_horizon.py

# 4. Run institutional portfolio backtest & multi-year walk-forward validation
python src/2_visualize_metrics.py
python src/1_walk_forward.py

# 5. Generate short-window case study, architecture diagram, and 2026 live predictions
python src/4_proof_of_improvement.py
python src/6_plot_architecture.py
python src/5_predict_latest.py
```
*(Note: Replace `src/` with your actual script directory path if scripts are stored in a differently named subfolder.)*

---

## 5. Team Members & Work Allocation

| Member | Student ID | Primary Responsibilities |
| :--- | :--- | :--- |
| **LAM Man Yee** *(Leader)* | s1407692 | Project coordination, original baseline audit, comparative evaluation, and final report integration. |
| **LEUNG Alvin Kwan Ho** | s1390784 | Portfolio backtesting engine (`$100,000`), transaction cost & compounding frequency analysis, Golden Cross filter, and visualizations. |
| **Lai Tsz Fung** | s1416241 | Data preparation, chronological splitting (`GAP_DAYS = 20`), walk-forward validation (`2009–2013`), and leakage proof diagnostics. |
| **LI Hong Yao** | s1393830 | Per-ticker `MA6` feature engineering (`43 -> 86`), Random Forest tuning, OOB threshold calibration, and 2026 inference pipeline. |
| **CHAN Yeung Ling** | s1348546 | Cross-architecture model benchmarking (`LR`, `SVM`, `GB`, `RF`, `MLP`), classification evaluation, and ablation study. |
| **Ming Chun Wing** | s1421829 | Literature review synthesis, baseline architectural limitation analysis, APA reference management, and report drafting. |

---

## 6. Acknowledgements & Disclaimer

- **Baseline Attribution:** Adapted and extended from Robert Martin's open-source repository [MachineLearningStocks](https://github.com/robertmartin8/MachineLearningStocks) under the MIT License.
- **Disclaimer:** This software and its associated empirical results are developed strictly for academic research and educational purposes under COMP 4330SEF. Nothing in this repository constitutes financial or investment advice.
