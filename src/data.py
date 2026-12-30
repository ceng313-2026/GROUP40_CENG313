from concurrent.futures import ThreadPoolExecutor
from scipy import sparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
ENV_BASE = DATA_DIR / "EnvironmentalValues"

TRAIN_ENV_FILES: dict[str, str] = {
    "bioclimatic": str(ENV_BASE / "ClimateAverage_1981-2010/GLC25-PA-train-bioclimatic.csv"),
    "elevation": str(ENV_BASE / "Elevation/GLC25-PA-train-elevation.csv"),
    "human_footprint": str(ENV_BASE / "HumanFootprint/GLC25-PA-train-human_footprint.csv"),
    "landcover": str(ENV_BASE / "LandCover/GLC25-PA-train-landcover.csv"),
    "soilgrids": str(ENV_BASE / "SoilGrids/GLC25-PA-train-soilgrids.csv"),
}

TEST_ENV_FILES: dict[str, str] = {
    "bioclimatic": str(ENV_BASE / "ClimateAverage_1981-2010/GLC25-PA-test-bioclimatic.csv"),
    "elevation": str(ENV_BASE / "Elevation/GLC25-PA-test-elevation.csv"),
    "human_footprint": str(ENV_BASE / "HumanFootprint/GLC25-PA-test-human_footprint.csv"),
    "landcover": str(ENV_BASE / "LandCover/GLC25-PA-test-landcover.csv"),
    "soilgrids": str(ENV_BASE / "SoilGrids/GLC25-PA-test-soilgrids.csv"),
}

TRAIN_META_PATH = DATA_DIR / "GLC25_PA_metadata_train.csv"
TEST_META_PATH = DATA_DIR / "GLC25_PA_metadata_test.csv"


def merge_env_tables(
    base_df: pd.DataFrame,
    env_files: dict[str, str],
    key: str = "surveyId",
) -> pd.DataFrame:
    out = base_df.copy()
    for path_str in env_files.values():
        path = Path(path_str)
        if path.exists():
            env_df = pd.read_csv(path).drop_duplicates(subset=[key])
            out = out.merge(env_df, on=key, how="left")
    return out


def _prepare_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    drop_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    x_train = (
        train_df.drop(columns=drop_cols, errors="ignore")
        .select_dtypes(include=["number"])
        .astype(np.float32)
    )

    if test_df is None:
        return x_train, None

    x_test = (
        test_df.drop(columns=drop_cols, errors="ignore")
        .select_dtypes(include=["number"])
        .reindex(columns=x_train.columns, fill_value=0.0)
        .astype(np.float32)
    )
    return x_train, x_test


def build_datasets(
    train_meta_path: str = TRAIN_META_PATH,
    test_meta_path: str = TEST_META_PATH,
    train_env_files: dict[str, str] = TRAIN_ENV_FILES,
    test_env_files: dict[str, str] = TEST_ENV_FILES,
    top_n_species: int = 100,
    key: str = "surveyId",
    target: str = "speciesId",
) -> tuple[pd.DataFrame, np.ndarray, list[int], pd.DataFrame | None, pd.Series | None]:
    pa_train = pd.read_csv(train_meta_path)

    species_by_survey = pa_train.groupby(key)[target].unique()
    candidate_species = pa_train[target].value_counts().head(top_n_species).index.tolist()
    species_idx = {sp: i for i, sp in enumerate(candidate_species)}

    train_base = (
        pa_train.drop(columns=[target], errors="ignore")
        .drop_duplicates(subset=[key])
        .reset_index(drop=True)
    )
    train_merged = merge_env_tables(train_base, train_env_files, key=key)

    Y_train = np.zeros((len(train_merged), len(candidate_species)), dtype=np.float32)
    for row_i, sid in enumerate(train_merged[key]):
        for sp in species_by_survey.get(sid, ()):
            col_i = species_idx.get(sp)
            if col_i is not None:
                Y_train[row_i, col_i] = 1.0

    if test_meta_path is None:
        X_train, _ = _prepare_features(train_merged, None, drop_cols=[key, target])
        return X_train, Y_train, candidate_species, None, None

    pa_test = pd.read_csv(test_meta_path)
    test_base = (
        pa_test.drop(columns=[target], errors="ignore")
        .drop_duplicates(subset=[key])
        .reset_index(drop=True)
    )
    test_merged = merge_env_tables(test_base, test_env_files, key=key)
    test_ids = test_merged[key].copy()

    X_train, X_test = _prepare_features(train_merged, test_merged, drop_cols=[key, target])
    return X_train, Y_train, candidate_species, X_test, test_ids


# Assignment 2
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


# Satellite patch features: one <surveyId>.tif(f) per survey, bands red, green, blue, NIR
NAMES = [f"img_{band}_{stat}" for band in ("red", "green", "blue", "nir", "ndvi")
         for stat in ("mean", "std")]


def patch_stats(path):
    """Mean and standard deviation of each band and of NDVI for one patch."""
    if path is None:
        return np.full(len(NAMES), np.nan, np.float32)
    import tifffile  # only needed for the image features

    img = tifffile.imread(path).astype(np.float32)
    if img.shape[0] != 4:  # (height, width, bands) -> (bands, height, width)
        img = np.moveaxis(img, -1, 0)
    red, nir = img[0], img[3]
    ndvi = (nir - red) / (nir + red + 1e-6)
    layers = [*img[:4], ndvi]
    return np.array([f(x) for x in layers for f in (np.mean, np.std)], np.float32)


def add_image_features(X, survey_ids, folder, workers=8):
    """Return X with the image columns added; surveys without a patch get NaN."""
    files = {p.stem: p for p in Path(folder).rglob("*.tif*")}
    paths = [files.get(str(int(s))) for s in survey_ids]
    found = sum(p is not None for p in paths)
    print(f"patches found: {found} of {len(paths)}")
    if not found:
        raise FileNotFoundError(f"no patches matching the survey ids under {folder}")
    with ThreadPoolExecutor(workers) as pool:
        stats = np.vstack(list(pool.map(patch_stats, paths)))
    return pd.concat([X.reset_index(drop=True), pd.DataFrame(stats, columns=NAMES)], axis=1)
