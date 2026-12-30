from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from src.data import coords, scale
from src.utils import samples_f1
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


# Assignment 2
def knn_proba(Z_fit, Y_fit, Z_query, k=50):
    """Distance-weighted share of the k nearest surveys that contain each species."""
    nn = NearestNeighbors(n_neighbors=min(k, len(Z_fit)), n_jobs=-1).fit(Z_fit)
    dist, idx = nn.kneighbors(Z_query)
    w = 1.0 / (dist + dist.mean() * 0.1 + 1e-9)
    w /= w.sum(axis=1, keepdims=True)
    n, k = idx.shape
    W = sparse.csr_matrix((w.ravel(), idx.ravel(), np.arange(0, n * k + 1, k)),
                          shape=(n, len(Z_fit)))
    return (W @ Y_fit).toarray().astype(np.float32)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def mlp_proba(Z_fit, Y_fit, Z_query, top_n=1500, hidden=256, epochs=12,
              lr=3e-3, batch=256, seed=42):
    """One-hidden-layer multi-label network for the top_n species (0 for the rest).

    ReLU hidden layer, one sigmoid output per species, cross-entropy loss, Adam.
    Output biases start at each species' log-odds, so training begins from the
    frequency baseline and only has to learn how each plot differs from it.
    """
    rng = np.random.default_rng(seed)
    top_n = min(top_n, Y_fit.shape[1])
    Y = Y_fit[:, :top_n].tocsr()
    d = Z_fit.shape[1]
    prior = np.clip(np.asarray(Y.mean(axis=0)).ravel(), 1e-5, 1 - 1e-5)
    params = [
        (rng.standard_normal((d, hidden)) * np.sqrt(2 / d)).astype(np.float32),
        np.zeros(hidden, np.float32),
        (rng.standard_normal((hidden, top_n)) * 0.01).astype(np.float32),
        np.log(prior / (1 - prior)).astype(np.float32),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(epochs):
        rate = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))  # cosine decay
        order = rng.permutation(len(Z_fit))
        loss = 0.0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            x, y = Z_fit[idx], Y[idx].toarray()
            W1, b1, W2, b2 = params
            h = np.maximum(x @ W1 + b1, 0)
            p = _sigmoid(h @ W2 + b2)
            loss -= float(np.sum(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)))
            g_out = (p - y) / len(idx)
            g_h = (g_out @ W2.T) * (h > 0)
            grads = [x.T @ g_h, g_h.sum(0), h.T @ g_out, g_out.sum(0)]
            step += 1
            for i, g in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** step)
                v_hat = v[i] / (1 - 0.999 ** step)
                params[i] -= (rate * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)
        print(f"epoch {epoch + 1}/{epochs}  loss per plot {loss / len(Z_fit):.2f}")

    W1, b1, W2, b2 = params
    out = np.zeros((len(Z_query), Y_fit.shape[1]), np.float32)
    out[:, :top_n] = _sigmoid(np.maximum(Z_query @ W1 + b1, 0) @ W2 + b2)
    return out


def select_species(P, max_k=60, scale_mass=1.0):
    """Pick, per survey, the set size with the highest approximate expected F1.

    For the k most probable species: F1(k) ~ 2 * (p1 + ... + pk) / (k + m),
    where m is the expected number of species present (sum of probabilities).
    """
    max_k = min(max_k, P.shape[1])
    part = np.argpartition(-P, max_k - 1, axis=1)[:, :max_k]
    order = np.argsort(-np.take_along_axis(P, part, axis=1), axis=1)
    top = np.take_along_axis(part, order, axis=1)
    p = np.take_along_axis(P, top, axis=1)
    mass = P.sum(axis=1, keepdims=True) * scale_mass
    expected_f1 = 2 * np.cumsum(p, axis=1) / (np.arange(1, max_k + 1) + mass)
    best_k = expected_f1.argmax(axis=1) + 1
    return [row[:k] for row, k in zip(top, best_k)]


def base_probas(train_meta, Y_fit, query_meta, X_fit, X_query, **mlp_kwargs):
    """Probabilities of the three models for the query surveys."""
    Z_fit, Z_query = scale(X_fit, X_query)
    return {
        "knn_space": knn_proba(coords(train_meta), Y_fit, coords(query_meta), k=50),
        "knn_env": knn_proba(Z_fit, Y_fit, Z_query, k=50),
        "mlp": mlp_proba(Z_fit, Y_fit, Z_query, **mlp_kwargs),
    }


def blend(probas, weights):
    return sum(w * probas[name] for name, w in weights.items() if w > 0)


def search_blend(probas, Y_true, step=0.2, mass_scales=(0.8, 1.0, 1.25)):
    """Grid search of ensemble weights and set-size scale on validation data."""
    n = int(round(1 / step))
    results = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            weights = {"knn_space": a / n, "knn_env": b / n, "mlp": (n - a - b) / n}
            P = blend(probas, weights)
            for s in mass_scales:
                score = samples_f1(Y_true, select_species(P, scale_mass=s))
                results.append({**weights, "mass_scale": s, "f1": score})
    return pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
