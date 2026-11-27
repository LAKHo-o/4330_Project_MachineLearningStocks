import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("reports", exist_ok=True)

horizons = ["5-Day Horizon", "20-Day Horizon\n(Tight -10% SL)", "60-Day Horizon"]
baseline_ret = [12.45, 62.13, 46.83]
improved_ret = [15.46, 58.15, 60.40]

# Annotations from final_model.py
base_notes = ["Sharpe: 0.66", "", "Sharpe: 1.54\nMDD: -10.2%"]
imp_notes  = ["Sharpe: 0.78", "", "Sharpe: 2.81\nMDD: 0.0%"]

x = np.arange(len(horizons))
width = 0.35

fig, ax = plt.subplots(figsize=(9.5, 5.0))
bars1 = ax.bar(x - width/2, baseline_ret, width, label="Baseline RF (43 Features)", color="#94A3B8", edgecolor="black", linewidth=0.6)
bars2 = ax.bar(x + width/2, improved_ret, width, label="Improved RF (MA6 + OOB)", color="#2E8B57", edgecolor="black", linewidth=0.6)

ax.set_title("Holding-Horizon Sensitivity: Baseline vs. MA6 + OOB (Top-3 Portfolio)", fontsize=12, fontweight="bold")
ax.set_ylabel("Total Return (%)", fontsize=11)
ax.set_ylim(0, 78)
ax.set_xticks(x)
ax.set_xticklabels(horizons, fontsize=10)
ax.legend(loc="upper left", frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.6)

for bar, note in zip(bars1, base_notes):
    h = bar.get_height()
    label = f"+{h:.2f}%" + (f"\n({note})" if note else "")
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, label, ha="center", va="bottom", fontsize=8.5, color="#334155", fontweight="bold")

for bar, note in zip(bars2, imp_notes):
    h = bar.get_height()
    label = f"+{h:.2f}%" + (f"\n({note})" if note else "")
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, label, ha="center", va="bottom", fontsize=8.5, color="#14532D", fontweight="bold")

plt.tight_layout()
out_path = "reports/chart_holding_horizon.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"[DONE] Saved chart to {out_path}")