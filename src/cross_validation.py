
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_ROOT / "dataset" / "splits" / "all_splits.csv"

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "cross_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(SPLIT_FILE)

required_columns = {
    "label",
    "video_id",
    "frame_number",
    "image_path",
    "pair_group",
    "split"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing CSV columns: {missing}")


# --------------------------------------------------
# KEEP TRAIN + VALIDATION GROUPS ONLY
# --------------------------------------------------

cv_df = df[df["split"].isin(["train", "validation"])].copy()

if cv_df.empty:
    raise ValueError("No training or validation rows found.")

print("=" * 60)
print("GROUP-AWARE 5-FOLD CROSS-VALIDATION")
print("=" * 60)

print("\nDataset rows:", len(cv_df))
print("Unique source-video pair groups:", cv_df["pair_group"].nunique())

print("\nClass distribution:")
print(cv_df["label"].value_counts())


# --------------------------------------------------
# MAP LABELS
# --------------------------------------------------

label_map = {
    "real": 0,
    "fake": 1
}

cv_df["target"] = cv_df["label"].str.lower().map(label_map)

if cv_df["target"].isna().any():
    raise ValueError("Unexpected labels found in dataset.")


# --------------------------------------------------
# GROUP-AWARE STRATIFIED SPLITTING
# --------------------------------------------------

X = np.zeros(len(cv_df))
y = cv_df["target"].to_numpy()
groups = cv_df["pair_group"].to_numpy()

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_fold_rows = []
summary_rows = []

for fold_number, (train_indices, val_indices) in enumerate(
    splitter.split(X, y, groups),
    start=1
):

    train_fold = cv_df.iloc[train_indices].copy()
    val_fold = cv_df.iloc[val_indices].copy()

    train_groups = set(train_fold["pair_group"])
    val_groups = set(val_fold["pair_group"])

    overlap = train_groups.intersection(val_groups)

    if overlap:
        raise RuntimeError(
            f"Group leakage detected in fold {fold_number}: {overlap}"
        )

    train_fold["fold"] = fold_number
    train_fold["cv_split"] = "train"

    val_fold["fold"] = fold_number
    val_fold["cv_split"] = "validation"

    all_fold_rows.append(train_fold)
    all_fold_rows.append(val_fold)

    summary_rows.append({
        "fold": fold_number,
        "train_images": len(train_fold),
        "validation_images": len(val_fold),
        "train_groups": len(train_groups),
        "validation_groups": len(val_groups),
        "train_real": int((train_fold["target"] == 0).sum()),
        "train_fake": int((train_fold["target"] == 1).sum()),
        "validation_real": int((val_fold["target"] == 0).sum()),
        "validation_fake": int((val_fold["target"] == 1).sum()),
        "group_overlap": len(overlap)
    })

    print(f"\nFOLD {fold_number}")
    print("-" * 40)

    print(
        f"Training:   {len(train_fold)} images | "
        f"{len(train_groups)} groups"
    )

    print(
        f"Validation: {len(val_fold)} images | "
        f"{len(val_groups)} groups"
    )

    print("Group overlap:", len(overlap))

    print(
        "Validation classes:",
        val_fold["label"].value_counts().to_dict()
    )


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

all_folds_df = pd.concat(all_fold_rows, ignore_index=True)

summary_df = pd.DataFrame(summary_rows)

all_folds_df.to_csv(
    OUTPUT_DIR / "all_cv_folds.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "cv_fold_summary.csv",
    index=False
)


# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("CROSS-VALIDATION SPLIT SUMMARY")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nTotal CV rows:", len(cv_df))
print("Total unique CV groups:", cv_df["pair_group"].nunique())

print("\nSaved:")
print("dataset/cross_validation/all_cv_folds.csv")
print("dataset/cross_validation/cv_fold_summary.csv")

print("\nCross-validation split generation completed!")
