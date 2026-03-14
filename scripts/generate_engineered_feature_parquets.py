from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "in_sample"
OUTPUT_DIR = DATA_DIR / "preprocessed"
SAMPLE_SIZE = 100
RANDOM_SEED = 0


def require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    try:
        import fastparquet  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    raise ModuleNotFoundError(
        "Writing parquet requires either 'pyarrow' or 'fastparquet'. "
        "Install one of them in the project environment before running this script."
    )


def get_feature_filenames() -> list[str]:
    return sorted(
        path.name for path in DATA_DIR.iterdir() if path.is_file() and "feature" in path.name
    )


def get_sample_filenames(filenames: list[str]) -> list[str]:
    rng = np.random.default_rng(RANDOM_SEED)
    sample_size = min(SAMPLE_SIZE, len(filenames))
    return sorted(rng.choice(filenames, size=sample_size, replace=False).tolist())


def load_stacked_index() -> pd.MultiIndex:
    data = pd.read_csv(
        DATA_DIR / "data_in_sample.csv",
        index_col=0,
        header=[0, 1],
    )
    data.index = pd.to_datetime(data.index)
    return data["return"].stack().index


def normalize_feature(feature: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "rank":
        return feature.rank(axis=1, pct=True) - 0.5
    if mode == "zscore":
        row_mean = feature.mean(axis=1)
        row_std = feature.std(axis=1).replace(0, np.nan)
        return feature.sub(row_mean, axis=0).div(row_std, axis=0)
    raise ValueError("mode must be one of: rank, zscore")


def build_engineered_feature_frame(
    filenames: list[str],
    mode: str,
    stacked_index: pd.MultiIndex,
) -> pd.DataFrame:
    engineered_feature_dict: dict[str, pd.Series] = {}

    for idx, filename in enumerate(filenames, start=1):
        print(f"[{mode}] Loading and preprocessing {idx}/{len(filenames)}: {filename}")
        feature = pd.read_csv(
            DATA_DIR / filename,
            index_col=0,
            header=[0],
        )
        feature.index = pd.to_datetime(feature.index)
        feature = normalize_feature(feature, mode=mode)
        engineered_feature_dict[filename.replace(".csv", "")] = (
            feature.stack().reindex(stacked_index).astype(np.float32)
        )

    return pd.DataFrame(engineered_feature_dict, index=stacked_index, dtype=np.float32)


def write_variant(name: str, filenames: list[str], mode: str, stacked_index: pd.MultiIndex) -> None:
    frame = build_engineered_feature_frame(
        filenames=filenames,
        mode=mode,
        stacked_index=stacked_index,
    )
    output_path = OUTPUT_DIR / f"engineered_features_{name}_{mode}.parquet"
    print(f"Writing {output_path}")
    frame.to_parquet(output_path)


def main() -> None:
    require_parquet_engine()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filenames = get_feature_filenames()
    sample_filenames = get_sample_filenames(filenames)
    stacked_index = load_stacked_index()

    write_variant("sample100", sample_filenames, "rank", stacked_index)
    write_variant("all", filenames, "rank", stacked_index)
    write_variant("sample100", sample_filenames, "zscore", stacked_index)
    write_variant("all", filenames, "zscore", stacked_index)

    print("Done.")


if __name__ == "__main__":
    main()
