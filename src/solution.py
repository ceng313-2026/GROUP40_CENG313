"""Assignment 2: spatial validation, k-NN + neural-network ensemble, adaptive set size.

Reuses the file paths and table merging from src.data.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data import (TEST_ENV_FILES, TEST_META_PATH, TRAIN_ENV_FILES,
                      TRAIN_META_PATH, merge_env_tables)


def load_surveys(train_meta=TRAIN_META_PATH, test_meta=TEST_META_PATH,
                 train_env=TRAIN_ENV_FILES, test_env=TEST_ENV_FILES):
    """One row per survey, plus a sparse (survey x species) presence matrix."""
    pa = pd.read_csv(train_meta).dropna(subset=["speciesId"])
    pa["speciesId"] = pa["speciesId"].astype(int)

    base = pa.drop(columns="speciesId").drop_duplicates("surveyId").reset_index(drop=True)
    train = merge_env_tables(base, train_env)
    test = merge_env_tables(pd.read_csv(test_meta).drop_duplicates("surveyId"), test_env)

    # Columns of Y are ordered from the most to the least frequent species.
    species = pa["speciesId"].value_counts().index.to_numpy()
    rows = pd.Index(train["surveyId"]).get_indexer(pa["surveyId"])
    cols = pd.Index(species).get_indexer(pa["speciesId"])
    Y = sparse.csr_matrix((np.ones(len(pa), np.float32), (rows, cols)),
                          shape=(len(train), len(species)))
    Y.data[:] = 1.0  # repeated (survey, species) rows count once
    return train, test, Y, species


def make_features(train, test):
    """Numeric columns plus one-hot region and country, as two aligned frames."""
    both = pd.concat([train, test], ignore_index=True)
    both = both.drop(columns=["surveyId", "speciesId"], errors="ignore")
    cats = [c for c in ("region", "country") if c in both.columns]
    both = pd.get_dummies(both, columns=cats, dtype=np.float32)
    both = both.select_dtypes("number").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    n = len(train)
    return both.iloc[:n].reset_index(drop=True), both.iloc[n:].reset_index(drop=True)


def scale(X_fit, X_other):
    """Impute and standardise using statistics of the fitting rows only."""
    med = X_fit.median().fillna(0)
    scaler = StandardScaler().fit(X_fit.fillna(med))

    def apply(X):
        return np.clip(scaler.transform(X.fillna(med)), -5, 5).astype(np.float32)

    return apply(X_fit), apply(X_other)


def coords(meta):
    """Latitude/longitude in roughly equal-distance units."""
    lat = meta["lat"].to_numpy(float)
    lon = meta["lon"].to_numpy(float)
    return np.nan_to_num(np.column_stack([lat, lon * np.cos(np.radians(lat))]))


def spatial_split(meta, test_size=0.2, cell=0.25, seed=42):
    """Hold out whole map cells, so validation plots are not next to training plots."""
    cells = (np.floor(meta["lat"].fillna(0) / cell).astype(int).astype(str) + "_"
             + np.floor(meta["lon"].fillna(0) / cell).astype(int).astype(str))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(meta, groups=cells))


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


def samples_f1(Y_true, selected):
    """Competition metric: F1 of each survey's species set, averaged over surveys."""
    scores = []
    for i, pred in enumerate(selected):
        true = Y_true.indices[Y_true.indptr[i]:Y_true.indptr[i + 1]]
        hits = np.intersect1d(true, pred).size
        scores.append(2 * hits / max(len(true) + len(pred), 1))
    return float(np.mean(scores))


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


def to_lines(selected, species):
    return [" ".join(map(str, species[idx])) for idx in selected]
