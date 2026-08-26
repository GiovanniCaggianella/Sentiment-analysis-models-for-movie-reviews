from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred, model_name):
    results = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }
    print(f"\n  --- {model_name} Results ---")
    for name in ["accuracy", "precision", "recall", "f1_score"]:
        print(f"  {name.replace('_', ' ').title():<10} {results[name]:.4f}")
    return results


def print_classification_report(y_true, y_pred, model_name):
    print(f"\n  Classification Report for {model_name}:")
    print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"]))


def plot_comparison(results, dataset_size, output_dir):
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    positions = np.arange(len(metric_names))
    width = 0.3

    figure, axes = plt.subplots(figsize=(10, 6))
    for index, result in enumerate(results):
        values = [result[name] for name in metric_names]
        offset = (index - 0.5) * width
        bars = axes.bar(positions + offset, values, width, label=result["model"])
        axes.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    axes.set_title(f"Model Comparison - {dataset_size.capitalize()} Dataset")
    axes.set_ylabel("Score")
    axes.set_xticks(positions, labels)
    axes.set_ylim(0, 1.1)
    axes.legend()
    axes.grid(axis="y", alpha=0.3)
    figure.tight_layout()

    file_path = Path(output_dir) / f"model_comparison_{dataset_size}.png"
    figure.savefig(file_path, dpi=150)
    plt.close(figure)
    print(f"  Comparison plot saved to: {file_path}")


def plot_training_time_comparison(time_data, output_dir):
    model_names = list(time_data.keys())
    positions = np.arange(len(model_names))
    width = 0.3
    figure, axes = plt.subplots(figsize=(8, 5))

    for index, dataset_size in enumerate(["small", "large"]):
        values = [time_data[model][dataset_size] for model in model_names]
        bars = axes.bar(
            positions + (index - 0.5) * width,
            values,
            width,
            label=f"{dataset_size.capitalize()} dataset",
        )
        axes.bar_label(bars, fmt="%.3fs", padding=3, fontsize=9)

    axes.set_title("Training Time Comparison")
    axes.set_ylabel("Training time (seconds)")
    axes.set_xticks(positions, model_names)
    axes.legend()
    axes.grid(axis="y", alpha=0.3)
    figure.tight_layout()

    file_path = Path(output_dir) / "training_time_comparison.png"
    figure.savefig(file_path, dpi=150)
    plt.close(figure)
    print(f"  Training time plot saved to: {file_path}")
