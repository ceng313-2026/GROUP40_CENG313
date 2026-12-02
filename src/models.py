import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _clean_numeric(df: pd.DataFrame, medians: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    num = df.replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = num.median(numeric_only=True).fillna(0.0)
    return num.fillna(medians).fillna(0.0), medians


def fit_model(X_train: pd.DataFrame, Y_train: np.ndarray, max_iter: int = 300):
    X_clean, medians = _clean_numeric(X_train)
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, solver="lbfgs"),
    )
    model = MultiOutputClassifier(estimator, n_jobs=-1)
    model.fit(X_clean, Y_train)
    return model, medians


def predict_proba_matrix(model, medians: pd.Series, X: pd.DataFrame) -> np.ndarray:
    X_clean, _ = _clean_numeric(X, medians=medians)
    raw_probas = model.predict_proba(X_clean)

    cols = [
        p[:, 1].astype(np.float32) if p.ndim == 2 and p.shape[1] == 2
        else np.zeros(len(X_clean), dtype=np.float32)
        for p in raw_probas
    ]
    return np.column_stack(cols).astype(np.float32)


def format_predictions(
    prob_matrix: np.ndarray,
    species_ids: list[int],
    threshold: float = 0.25,
    fallback_top_k: int = 3,
) -> list[str]:
    species = np.asarray(species_ids, dtype=np.int64)
    lines: list[str] = []

    for row in prob_matrix:
        order = np.argsort(-row)
        chosen = [int(species[i]) for i in order if row[i] >= threshold]
        if not chosen:
            chosen = [int(species[i]) for i in order[:fallback_top_k]]
        lines.append(" ".join(str(s) for s in chosen))

    return lines
