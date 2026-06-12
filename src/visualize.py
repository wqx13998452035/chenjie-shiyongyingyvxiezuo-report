from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRIC_FILES = {
    "TF-IDF + LR": METRICS_DIR / "tfidf_lr_metrics.json",
    "DistilBERT": METRICS_DIR / "distilbert_metrics.json",
}


def load_metrics() -> dict[str, dict]:
    metrics: dict[str, dict] = {}
    for name, path in METRIC_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"找不到指标文件：{path}。请先完成模型训练。")
        metrics[name] = json.loads(path.read_text(encoding="utf-8"))
    return metrics


def plot_metrics_comparison(metrics: dict[str, dict]) -> None:
    rows = []
    for model_name, values in metrics.items():
        for metric in ["accuracy", "precision", "recall", "f1"]:
            rows.append(
                {
                    "Model": model_name,
                    "Metric": metric.capitalize() if metric != "f1" else "F1",
                    "Score": values[metric],
                }
            )
    df = pd.DataFrame(rows)

    plt.figure(figsize=(9, 5.5), facecolor="white")
    ax = sns.barplot(data=df, x="Metric", y="Score", hue="Model", palette="Set2")
    ax.set_title("Model Metrics Comparison", fontsize=16, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "metrics_comparison.png", dpi=200, facecolor="white")
    plt.close()


def plot_confusion_matrix(model_name: str, matrix: list[list[int]], output_name: str) -> None:
    plt.figure(figsize=(5.6, 4.8), facecolor="white")
    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Human", "ChatGPT"],
        yticklabels=["Human", "ChatGPT"],
        annot_kws={"fontsize": 13},
    )
    ax.set_title(f"{model_name} Confusion Matrix", fontsize=15, pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / output_name, dpi=200, facecolor="white")
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    plot_metrics_comparison(metrics)
    plot_confusion_matrix(
        "TF-IDF + LR",
        metrics["TF-IDF + LR"]["confusion_matrix"],
        "tfidf_lr_confusion_matrix.png",
    )
    plot_confusion_matrix(
        "DistilBERT",
        metrics["DistilBERT"]["confusion_matrix"],
        "distilbert_confusion_matrix.png",
    )
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
