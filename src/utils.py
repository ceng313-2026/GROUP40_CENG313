
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math


def plot_table_numeric_grid(
    df: pd.DataFrame,
    title_prefix: str,
    exclude_cols: set[str] | None = None,
    n_cols: int = 3,
    max_cols_to_plot: int | None = None,
):
    excl = exclude_cols or {"surveyId", "speciesId"}
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in excl
    ]
    if max_cols_to_plot is not None:
        num_cols = num_cols[:max_cols_to_plot]

    print(f"[{title_prefix}] shape={df.shape} | plotted_num_cols={len(num_cols)}")
    if not num_cols:
        print("No numeric columns to plot.")
        return

    n_rows = math.ceil(len(num_cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.4 * n_cols, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, num_cols):
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        n_unique = s.nunique()

        if col.lower() == "year" or n_unique <= 25:
            bins = min(max(1, n_unique), 15)
        else:
            bins = 30

        ax.hist(s, bins=bins, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{col} (n={len(s)}, nulls={df[col].isna().sum()})")
        ax.set_xlabel(col)
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=35, labelsize=9)

        if col.lower() == "year":
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=8))

    for ax in axes_flat[len(num_cols):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()


def save_submission(
    test_ids: pd.Series,
    predictions: list[str],
    output_path: str = "submissions/submission.csv",
) -> Path:
    ids = pd.Series(test_ids).reset_index(drop=True)
    preds = pd.Series(predictions, dtype="string").fillna("").str.strip().reset_index(drop=True)

    if len(ids) != len(preds):
        raise ValueError(f"Row count mismatch: {len(ids)} vs {len(preds)}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"surveyId": ids, "predictions": preds}).to_csv(out_path, index=False)
    return out_path


def evaluate_micro_f1(Y_true: np.ndarray, prob_matrix: np.ndarray, threshold: float = 0.25) -> dict[str, float]:
    y_bin = (Y_true > 0).astype(np.int32)
    y_pred = (prob_matrix >= threshold).astype(np.int32)

    tp = int(np.sum((y_bin == 1) & (y_pred == 1)))
    fp = int(np.sum((y_bin == 0) & (y_pred == 1)))
    fn = int(np.sum((y_bin == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "micro_f1": float(f1),
        "micro_precision": float(precision),
        "micro_recall": float(recall),
    }


# Assignment 2
def samples_f1(Y_true, selected):
    """Competition metric: F1 of each survey's species set, averaged over surveys."""
    scores = []
    for i, pred in enumerate(selected):
        true = Y_true.indices[Y_true.indptr[i]:Y_true.indptr[i + 1]]
        hits = np.intersect1d(true, pred).size
        scores.append(2 * hits / max(len(true) + len(pred), 1))
    return float(np.mean(scores))


def to_lines(selected, species):
    return [" ".join(map(str, species[idx])) for idx in selected]
