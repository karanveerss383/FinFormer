from pathlib import Path
import zipfile


def zip_extract(file_path, data_directory):
    file_path = Path(file_path)
    data_directory = Path(data_directory)
    if not file_path.is_file():
        raise FileNotFoundError(f"SEC archive does not exist: {file_path}")

    try:
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            zip_ref.extractall(data_directory)
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Could not extract SEC archive: {file_path}") from exc

    print(f"Successfully extracted: {file_path.name}")


def get_meta_columns_dict(data_dict, meta) -> tuple:

    filtered_features = {}
    filtered_meta = {}

    def spilt_meta_features(df, meta):
        meta = [c for c in df.columns if c in meta]
        features = [c for c in df.columns if c not in meta]
        return meta, features

    for name, data in data_dict.items():
        filtered_meta[name], filtered_features[name] = spilt_meta_features(data, meta)

    return (filtered_meta, filtered_features)
