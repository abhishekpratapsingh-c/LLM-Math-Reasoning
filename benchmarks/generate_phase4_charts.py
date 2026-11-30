"""
generate_phase4_charts.py
-------------------------
Phase 5 / Objective 38: Publication-Quality Benchmark Visualizations.

Generates high-resolution comparative figures based on the audited Phase 4 evaluation:
1. Four-System Performance Comparison (Strict Accuracy, Precision, Recall, F1, Step Localization).
2. Category-by-Category Error Recall Breakdown (highlighting Solver 0% vs LLM/Hybrid 100% on setups).
3. 2x2 Confusion Matrix Grid (LLM Baseline, Improved LLM, Solver-Only, Hybrid).
4. Hybrid Error Contribution & Complementarity Breakdown.

Outputs saved to: results/charts/
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Styling configuration
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#eeeeee"
plt.rcParams["grid.linestyle"] = "--"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CHARTS_DIR = os.path.join(PROJECT_ROOT, "results", "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


def plot_system_comparison():
    """Chart 1: Multi-bar comparison across the 4 systems on the 187 Common Cases."""
    systems = ["LLM Baseline\n(Obj 27)", "Improved LLM\n(Obj 28)", "Solver-Only\n(Obj 29)", "Hybrid System\n(Obj 30)"]
    metrics = {
        "Strict Accuracy": [96.79, 96.79, 66.31, 95.72],
        "Error Precision": [97.20, 97.20, 90.62, 93.04],
        "Error Recall": [97.20, 97.20, 54.21, 100.00],
        "Error F1-Score": [97.20, 97.20, 67.84, 96.40],
        "Step Localization": [97.12, 96.15, 84.48, 97.20],
    }

    x = np.arange(len(systems))
    width = 0.16
    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a"]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    for i, (metric_name, values) in enumerate(metrics.items()):
        offset = (i - 2) * width
        rects = ax.bar(x + offset, values, width, label=metric_name, color=colors[i], alpha=0.9, edgecolor="white")
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, rotation=45)

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Cross-System Performance Comparison (187 Common Cases)\nPhase 4: Comparative Evaluation", fontsize=13, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=10, fontweight="bold")
    ax.set_ylim(40, 110)
    ax.axhline(100, color="gray", linestyle=":", alpha=0.6)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=9.5)

    plt.tight_layout()
    out_path = os.path.join(CHARTS_DIR, "01_four_system_performance_comparison.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_error_category_recall():
    """Chart 2: Error Category Recall Breakdown across error typologies."""
    categories = [
        "Arithmetic\nError (N=26)",
        "Division by\nZero (N=15)",
        "Domain\nViolation (N=17)",
        "Invalid\nTransform (N=29)",
        "Lost\nSolution (N=16)",
        "Incorrect\nSetup (N=17)",
    ]
    llm_recalls = [92.3, 100.0, 100.0, 96.6, 100.0, 100.0]
    solver_recalls = [96.2, 100.0, 47.1, 27.6, 18.8, 0.0]
    hybrid_recalls = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]

    x = np.arange(len(categories))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    b1 = ax.bar(x - width, llm_recalls, width, label="LLM Baseline (Obj 27)", color="#4575b4", edgecolor="white")
    b2 = ax.bar(x, solver_recalls, width, label="Solver-Only (Obj 29)", color="#d73027", edgecolor="white")
    b3 = ax.bar(x + width, hybrid_recalls, width, label="Hybrid System (Obj 30)", color="#1a9850", edgecolor="white")

    # Annotate key bars
    for b in [b1, b2, b3]:
        for rect in b:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Error Detection Recall (%)", fontsize=11, fontweight="bold")
    ax.set_title("Detection Recall by Mathematical Error Taxonomy (Full 200 Cases)\nHighlights Solver 0% Blind Spot on Setup vs LLM Calculation Hallucinations", fontsize=12, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.axhline(100, color="gray", linestyle=":", alpha=0.5)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(CHARTS_DIR, "02_error_category_recall_breakdown.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_confusion_matrices():
    """Chart 3: 2x2 Confusion Matrices Grid across the 4 systems on 187 Common Cases."""
    matrices = {
        "Obj 27: LLM Baseline": np.array([[77, 3], [3, 104]]),
        "Obj 28: Improved LLM": np.array([[77, 3], [3, 104]]),
        "Obj 29: Solver-Only": np.array([[66, 6], [49, 58]]),
        "Obj 30: Hybrid System": np.array([[72, 8], [0, 107]]),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), dpi=300)
    axes = axes.flatten()

    for idx, (title, cm) in enumerate(matrices.items()):
        ax = axes[idx]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues" if idx != 2 else "Oranges")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(["Pred Sound\n(Neg)", "Pred Error\n(Pos)"], fontsize=9)
        ax.set_yticklabels(["Gold Sound\n(Neg)", "Gold Error\n(Pos)"], fontsize=9)

        labels = [["TN", "FP"], ["FN", "TP"]]
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                tag = labels[i][j]
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{tag}: {val}",
                        ha="center", va="center",
                        color=color, fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrices Across Paradigms (187 Common Cases)\nPositive Class = Erroneous Reasoning Trace", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(CHARTS_DIR, "03_confusion_matrices_grid.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_hybrid_contribution():
    """Chart 4: Neuro-Symbolic Error Detection Contribution Breakdown."""
    labels = [
        "Both Systems Detected\n(Core Algebra/Arithmetic)\n56 cases (46.7%)",
        "LLM Baseline Only\n(Setup / NL Semantic Checks)\n61 cases (50.8%)",
        "Solver Only Rescued\n(LLM Calculation Slips)\n3 cases (2.5%)",
    ]
    sizes = [56, 61, 3]
    colors = ["#2b83ba", "#fdae61", "#d7191c"]
    explode = (0.02, 0.02, 0.12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), dpi=300, gridspec_kw={"width_ratios": [1.2, 1]})

    # Donut chart
    wedges, texts, autotexts = ax1.pie(
        sizes, explode=explode, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140, pctdistance=0.75,
        textprops=dict(color="black", fontsize=9, fontweight="bold"),
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
    )
    ax1.set_title("Hybrid Detection Breakdown\n(Full 200 Cases, N_error = 120)", fontsize=11, fontweight="bold")

    # Rescued cases table/annotation
    ax2.axis("off")
    table_text = (
        "SOLVER RESCUE HIGHLIGHTS (Why 100% Recall):\n"
        "────────────────────────────────────────────\n\n"
        "1. eval_092 (arithmetic_error):\n"
        "   • Expression: 15 + 7 = 21\n"
        "   • LLM: Accepted calculation as correct\n"
        "   • Solver: Proved LHS (22) != RHS (21)\n\n"
        "2. eval_105 (arithmetic_error):\n"
        "   • Expression: 1000 - 875 = 225\n"
        "   • LLM: Accepted without objection\n"
        "   • Solver: Proved LHS (125) != RHS (225)\n\n"
        "3. eval_118 (invalid_transformation):\n"
        "   • Transition: 2x + 10 = 3x - 3 => x = 7\n"
        "   • LLM: Hallucinated correct isolation of x\n"
        "   • Solver: Root mismatch {13} != {7}\n\n"
        "Zero False Negatives in Hybrid: (120/120)"
    )
    ax2.text(0.05, 0.5, table_text, fontsize=9.5, family="monospace", va="center",
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8f9fa", edgecolor="#ced4da", linewidth=1.2))

    plt.tight_layout()
    out_path = os.path.join(CHARTS_DIR, "04_hybrid_error_contribution_breakdown.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    print(f"Generating charts in {CHARTS_DIR}...")
    plot_system_comparison()
    plot_error_category_recall()
    plot_confusion_matrices()
    plot_hybrid_contribution()
    print("All Phase 4 benchmark charts generated successfully.")
