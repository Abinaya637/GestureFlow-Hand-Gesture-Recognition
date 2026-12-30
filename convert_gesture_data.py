import ast
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
GESTURES = ["Fist", "IndexFinger", "MiddleFinger", "RingFinger", "LittleFinger"]
FEATURE_COLUMNS = [
    coordinate
    for landmark in range(21)
    for coordinate in (f"x{landmark}", f"y{landmark}")
]
DATASET_PATH = DATA_DIR / "dataset.csv"


def main():
    if DATASET_PATH.exists():
        dataset = pd.read_csv(DATASET_PATH)
        expected_columns = FEATURE_COLUMNS + ["label"]
        if list(dataset.columns) != expected_columns:
            raise ValueError(
                f"{DATASET_PATH.name} must contain 42 landmark columns "
                "followed by a label column."
            )
    else:
        dataset = pd.DataFrame(columns=FEATURE_COLUMNS + ["label"])

    converted_rows = []
    for gesture in GESTURES:
        source_path = DATA_DIR / f"{gesture}_data.csv"
        if not source_path.exists():
            raise FileNotFoundError(f"Collected gesture file not found: {source_path}")

        source = pd.read_csv(source_path)
        if not {"landmarks", "label"}.issubset(source.columns):
            raise ValueError(f"{source_path.name} must have landmarks and label columns.")

        for row_number, row in source.iterrows():
            landmarks = ast.literal_eval(row["landmarks"])
            if len(landmarks) != len(FEATURE_COLUMNS):
                raise ValueError(
                    f"{source_path.name}, row {row_number + 2}: expected "
                    f"{len(FEATURE_COLUMNS)} coordinates, got {len(landmarks)}."
                )
            converted_rows.append(dict(zip(FEATURE_COLUMNS, landmarks), label=row["label"]))

    dataset = dataset[~dataset["label"].isin(GESTURES)]
    combined = pd.concat(
        [dataset, pd.DataFrame(converted_rows, columns=FEATURE_COLUMNS + ["label"])],
        ignore_index=True,
    )
    combined = combined.drop_duplicates()
    combined.to_csv(DATASET_PATH, index=False)
    print(
        f"Updated {DATASET_PATH.name}: {len(combined)} total rows "
        f"({len(converted_rows)} collected rows read)."
    )


if __name__ == "__main__":
    main()
