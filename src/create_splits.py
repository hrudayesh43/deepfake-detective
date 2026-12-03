
import pandas as pd
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

REPORT = ROOT / "dataset" / "processed" / "preprocessing_report.csv"
OUTPUT = ROOT / "dataset" / "splits"

SEED = 42

def main():

    if not REPORT.exists():
        raise FileNotFoundError(f"Missing report: {REPORT}")

    df = pd.read_csv(REPORT)

    if df.empty:
        raise ValueError("Preprocessing report is empty.")

    # Identify source-video pair groups from fake filenames
    video_to_group = {}
    group_videos = defaultdict(set)

    fake_ids = df.loc[df["label"] == "fake", "video_id"].unique()

    for video_id in fake_ids:

        parts = video_id.split("_")

        if len(parts) != 2:
            raise ValueError(
                f"Unexpected manipulated video ID: {video_id}"
            )

        a, b = parts

        group_id = "_".join(sorted([a, b]))

        video_to_group[video_id] = group_id

        group_videos[group_id].update([a, b])

    # Map original videos to the same source-pair groups
    real_ids = df.loc[df["label"] == "real", "video_id"].unique()

    for video_id in real_ids:

        matching_groups = [
            group_id
            for group_id, videos in group_videos.items()
            if video_id in videos
        ]

        if len(matching_groups) != 1:
            raise ValueError(
                f"Could not uniquely map original video {video_id}: "
                f"{matching_groups}"
            )

        video_to_group[video_id] = matching_groups[0]

    # Attach group information to every image
    df["pair_group"] = df["video_id"].map(video_to_group)

    if df["pair_group"].isna().any():
        raise ValueError("Some videos could not be assigned to a group.")

    # Split entire groups, never individual images
    groups = sorted(df["pair_group"].unique())

    random.seed(SEED)
    random.shuffle(groups)

    if len(groups) != 20:
        raise ValueError(
            f"Expected 20 source pairs, found {len(groups)}. "
            "Inspect the dataset before splitting."
        )

    train_groups = set(groups[:14])
    val_groups = set(groups[14:17])
    test_groups = set(groups[17:20])

    def assign_split(group):

        if group in train_groups:
            return "train"

        if group in val_groups:
            return "validation"

        return "test"

    df["split"] = df["pair_group"].apply(assign_split)

    # Verify no group appears in multiple splits
    group_split_counts = df.groupby("pair_group")["split"].nunique()

    if (group_split_counts > 1).any():
        raise RuntimeError("Data leakage detected!")

    # Verify both classes exist in every split
    summary = pd.crosstab(df["split"], df["label"])

    if (summary == 0).any().any():
        raise RuntimeError("A split is missing a class.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Save image-level manifests
    for split in ["train", "validation", "test"]:

        subset = df[df["split"] == split].copy()

        subset.to_csv(
            OUTPUT / f"{split}.csv",
            index=False
        )

    # Save complete manifest
    df.to_csv(
        OUTPUT / "all_splits.csv",
        index=False
    )

    print("\n========== DATASET SPLIT SUMMARY ==========")

    print("\nImage distribution:")
    print(summary)

    print("\nSource-pair distribution:")

    for split in ["train", "validation", "test"]:

        count = df.loc[
            df["split"] == split,
            "pair_group"
        ].nunique()

        print(f"{split}: {count} source pairs")

    print("\nTotal images:", len(df))
    print("Unique source pairs:", len(groups))
    print("Seed:", SEED)

    print("\nLeakage verification: PASSED")
    print("All related videos remain in the same split.")

    print(f"\nSaved manifests to: {OUTPUT}")


if __name__ == "__main__":
    main()
