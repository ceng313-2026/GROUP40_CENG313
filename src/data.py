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
