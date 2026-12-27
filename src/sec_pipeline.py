from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

import utils
from config import CSV_DIR, EXTRACTED_DIR, RAW_DIR, SEC_URL, USER_AGENT

url = SEC_URL


def ensure_output_dirs_empty(*directories: Path) -> None:
    """Stop before writing when any requested output directory has contents."""
    for directory in directories:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(
                f"{directory} already exists and has files or directories inside. "
                "Move its contents before running the SEC pipeline again."
            )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def setup_sec_dataset(url: str) -> None:
    """Download and extract the quarterly SEC statement files."""
    ensure_output_dirs_empty(RAW_DIR, EXTRACTED_DIR)

    headers = {"User-Agent": USER_AGENT}

    for year in range(2009, 2027):
        for i in range(1, 5):
            if year == 2026 and i > datetime.now().month // 3:
                print("Reached the end of available data")
                break

            output = RAW_DIR / f"{year}q{i}.zip"
            current_url = f"{url}{output.name}"

            try:
                response = requests.get(
                    current_url,
                    headers=headers,
                    stream=True,
                    timeout=60,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(f"Could not download {current_url}") from exc

            with response:
                with output.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            print(f"Downloaded {output}")

            extract_path = EXTRACTED_DIR / f"{year}q{i}"
            extract_path.mkdir(parents=True, exist_ok=True)
            utils.zip_extract(output, extract_path)

def create_datasets(csv_path: Path) -> None:
    """Pivot each quarter's numeric facts and filter mostly missing features."""
    for folder in csv_path.iterdir():
        if not folder.is_dir() or not (folder / "num.txt").is_file():
            continue

        print(f"Folder {folder.name}: Started")
        current_csv_path = csv_path / folder.name
        df = pd.read_csv(current_csv_path / "num.txt", sep="\t", low_memory=False)
        if df.empty:
            continue

        data = []
        adsh_idx = []
        adsh_group = df.groupby("adsh")
        for adsh, idx in adsh_group.indices.items():
            data.append(dict(zip(df.loc[idx]["tag"], df.loc[idx]["value"])))
            adsh_idx.append(adsh)

        new_df = pd.DataFrame(data, index=adsh_idx)
        na_mask = new_df.isna().sum()
        removal_mask = na_mask[na_mask < 0.5 * len(new_df)]
        new_df = new_df[removal_mask.index]
        new_df = new_df.loc[new_df.isna().mean(axis=1) <= 0.5]
        new_df = new_df.astype(float)

        to_path = CSV_DIR / folder.name
        to_path.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(to_path / "num.csv", index=False)
        print(f"Folder {folder.name}: Done")


def create_all_datasets(csv_path: Path) -> None:
    """Convert the other text tables, then create the numeric CSV datasets."""
    if not csv_path.is_dir():
        raise FileNotFoundError(f"Extracted SEC directory does not exist: {csv_path}")

    ensure_output_dirs_empty(CSV_DIR)

    for files in csv_path.iterdir():
        if not files.is_dir():
            continue

        current_csv_path = CSV_DIR / files.name
        current_csv_path.mkdir(parents=True, exist_ok=True)

        for file in files.iterdir():
            if (
                not file.is_file()
                or file.suffix != ".txt"
                or file.name == "num.txt"
            ):
                continue

            csv_file = pd.read_csv(file, sep="\t", low_memory=False)
            csv_file.to_csv(current_csv_path / f"{file.stem}.csv", index=False)
            print(f"Created CSV: {files.name} - {file.name}")
    create_datasets(csv_path)

def check_columns(csv_path: Path) -> None:
    """Report the feature count shared by the quarterly numeric datasets."""
    columns = []
    has_first_dataset = False
    for folder in sorted(csv_path.iterdir()):
        num_path = folder / "num.csv"
        if not folder.is_dir() or not num_path.is_file():
            continue

        df_columns = (
            pd.read_csv(num_path, nrows=0)
            .columns.str.lower()
            .str.strip()
            .to_list()[1:]
        )
        if not has_first_dataset:
            columns = df_columns
            has_first_dataset = True
            continue

        columns = [column for column in columns if column in df_columns]

    print("Columns in all the CSV files:\n", len(columns))


if __name__ == "__main__":
    # setup_sec_dataset(url)
    create_all_datasets(csv_path=EXTRACTED_DIR) 
