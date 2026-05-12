import sys
import pathlib
from pathlib import Path
from typing import Literal
import pandas as pd

# Import the config variables, for these functions those would be the Tone AI dataset labels
project_root = pathlib.Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from toneai_config import EMOTION_LABELS, DATASET_PARTITION


def dataset_normalization(
    normalize_mode: Literal[1, 2, 3],
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    type_cols: list[str] | None = None,
    type_labels: list[str] | None = EMOTION_LABELS,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:    
    """Tone AI Emotion Normalization
    
    Normalize `datasets/categories/data.xlsx` into `datasets/categories/data_normalized.xlsx`. The following are
    the ways in which this dataset can be normalized, based on the values 1, 2, 3 which can be passed to the 
    argument, normalize_mode:
        1 -> Emotion-only normalization (based on lowest occurring emotion across whole dataset)
             - Finds the global least-occurring emotion (across all rows)
             - Samples each emotion to that count
             - Ignores partition while sampling
             - Adds final emotion `Partition` column to output

        2 -> Partition + Emotion normalization (based on lowest occurring emotion of the total dataset, across the
             noise/voice partitions of the dataset)
             - Splits rows into `noise` and `voice` partitions
             - Finds the least-occurring emotion count in `noise` (`noise_min`)
             - Finds the least-occurring emotion count in `voice` (`voice_min`)
             - Samples each emotion in `noise` to `noise_min`
             - Samples each emotion in `voice` to `voice_min`
             - Combines both partitions into the final normalized dataset
             - Ensures every emotion has the same final total count: `noise_min + voice_min`
             - Adds final `Partition` column to output

        3 -> Partition + Emotion strict normalization (based on lowest occurring emotion of the partition, across 
             the noise/voice partitions of the dataset)
             - Splits rows into `noise` and `voice` partitions
             - Finds the smallest `(partition, emotion)` combination count across all partition-emotion pairs
             - Samples every `(partition, emotion)` combo to that shared count
             - Ensures equal `voice`/`noise` representation and equal emotion representation per partition
             - Ensures every emotion has the same final total count: `shared_min * 2`
             - Adds final `Partition` column to output
        
        4 -> N1 Inetnsity Normalization
             - Finds the global least-occurring intensity (across all rows)
            - Samples each intensity to that count
             - Ignores partition while sampling
             - Adds final emotion `Partition` column to output    
    Args:
        - normalize_mode (int): is the mode which the normalization runs on (mode 1: emotion norm only, 
            mode 2: partition add, mode 3: partition combiened).
        - input_path (str | Path): The path the original skewed dataset is loated at.
        - output_path (str | Path): The output path the file will be written to.
        - type_cols (list[str]): The emotions that will be normalized
        - random_state (int): The random state used to randomize larger class audio picks.
        - verbose (bool): Print function details.

    Results:
        - dict: the summary of information provided by this normalization (varies on the mode used).
    
    Yields:
        - generates normalized dataset based excel file.
    
    """
    # dataset_normalization.py is expected to live in: datasets/scripts/
    # and the Excel files are in: datasets/categories/
    categories_dir = Path(__file__).resolve().parent.parent / "categories"
    input_path = Path(input_path) if input_path else (categories_dir / "data.xlsx")

    if not input_path.exists():
        raise FileNotFoundError(f"Input Excel file not found: {input_path}")

    df = pd.read_excel(input_path)
    if df.empty:
        raise ValueError(f"Input Excel file is empty: {input_path}")

    # Ensure required dataset column exists
    if "Dataset" not in df.columns:
        raise ValueError(
            "Missing required 'Dataset' column in Excel sheet. "
            "This is needed to derive the Partition column from DATASET_PARTITION."
        )

    # Emotion labels from config (expected one-hot columns)
    type_cols = list(type_cols) if type_cols else list(type_labels)
    missing_type_cols = [c for c in type_cols if c not in df.columns]
    if missing_type_cols:
        raise ValueError(
            "Missing required emotion columns in Excel sheet: "
            + ", ".join(missing_type_cols)
        )

    # Build dataset -> partition map from config
    dataset_to_partition = {}
    for partition_name, dataset_names in DATASET_PARTITION.items():
        for dataset_name in dataset_names:
            key = str(dataset_name).strip().lower()
            if key in dataset_to_partition and dataset_to_partition[key] != partition_name:
                raise ValueError(
                    f"Dataset '{dataset_name}' is mapped to multiple partitions in DATASET_PARTITION."
                )
            dataset_to_partition[key] = partition_name

    # Derive temporary partition column from Dataset
    dataset_series_clean = df["Dataset"].astype(str).str.strip()
    df["_partition"] = dataset_series_clean.str.lower().map(dataset_to_partition)

    unknown_datasets = sorted(
        dataset_series_clean[df["_partition"].isna()].dropna().unique().tolist()
    )
    if unknown_datasets:
        raise ValueError(
            "These Dataset values were not found in DATASET_PARTITION: "
            + ", ".join(map(str, unknown_datasets))
        )

    # Validate one-hot emotion labeling (exactly 1 active emotion per row)
    emotion_matrix = df[type_cols].fillna(0)
    emotion_active_count = emotion_matrix.sum(axis=1)
    invalid_emotion_rows = int((emotion_active_count != 1).sum())
    if invalid_emotion_rows > 0:
        raise ValueError(
            f"Found {invalid_emotion_rows} row(s) where emotion one-hot labels are invalid "
            f"(expected exactly one of {type_cols} to be 1)."
        )

    df["_emotion"] = emotion_matrix.idxmax(axis=1)

    mode_used = normalize_mode
    mode_description = ""
    target_count = None

    emotion_counts_original = df["_emotion"].value_counts().sort_values()
    least_emotion_overall = str(emotion_counts_original.index[0])
    least_emotion_overall_count = int(emotion_counts_original.iloc[0])

    partition_counts_original = df["_partition"].value_counts()
    if normalize_mode in (2, 3):
        if "voice" not in partition_counts_original.index or "noise" not in partition_counts_original.index:
            raise ValueError(
                "Expected both 'voice' and 'noise' partitions to be present after mapping from DATASET_PARTITION."
            )
    
    output_path = Path(output_path) if output_path else (categories_dir / f"data_n_{normalize_mode}.xlsx")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # ---------------------------
    # Mode 1: Emotion-only (global least emotion)
    # ---------------------------
    if normalize_mode == 1:
        output_path = categories_dir / "data_n_1.xlsx"
        target_count = least_emotion_overall_count
        normalized_df = (
            df.groupby("_emotion", group_keys=False)
            .sample(n=target_count, random_state=random_state)
            .sample(frac=1, random_state=random_state)
            .reset_index(drop=True)
        )
        mode_description = "Emotion-only normalization (global least emotion; partition ignored during sampling)"

    # ---------------------------
    # Mode 2: Per-partition emotion normalization (noise_min + voice_min)
    # ---------------------------
    elif normalize_mode == 2:
        output_path = categories_dir / "data_n_2.xlsx"
        # Count emotions within each partition
        partition_emotion_counts = (
            df.groupby(["_partition", "_emotion"])
            .size()
            .unstack(fill_value=0)
        )

        # Require both partitions
        required_partitions = {"noise", "voice"}
        present_partitions = set(partition_emotion_counts.index.astype(str).tolist())
        missing_partitions = required_partitions - present_partitions
        if missing_partitions:
            raise ValueError(
                f"normalize_mode=2 requires both partitions to exist. Missing: {sorted(missing_partitions)}"
            )

        # Require all emotions to exist in both partitions (otherwise one partition min could be 0)
        missing_pairs = []
        for p in ["noise", "voice"]:
            for e in type_cols:
                if e not in partition_emotion_counts.columns or int(partition_emotion_counts.loc[p, e]) == 0:
                    missing_pairs.append(f"({p}, {e})")

        if missing_pairs:
            raise ValueError(
                "normalize_mode=2 requires every emotion to exist in BOTH partitions, "
                "but these combinations are missing: " + ", ".join(missing_pairs)
            )

        noise_min = int(partition_emotion_counts.loc["noise", type_cols].min())
        voice_min = int(partition_emotion_counts.loc["voice", type_cols].min())

        # Sample each partition/emotion using that partition's own minimum
        noise_df = (
            df[df["_partition"] == "noise"]
            .groupby("_emotion", group_keys=False)
            .sample(n=noise_min, random_state=random_state)
        )

        voice_df = (
            df[df["_partition"] == "voice"]
            .groupby("_emotion", group_keys=False)
            .sample(n=voice_min, random_state=random_state)
        )

        normalized_df = (
            pd.concat([noise_df, voice_df], ignore_index=True)
            .sample(frac=1, random_state=random_state)
            .reset_index(drop=True)
        )

        target_count = {"noise_min": noise_min, "voice_min": voice_min}
        mode_description = (
            "Per-partition emotion normalization "
            "(each noise emotion -> noise_min, each voice emotion -> voice_min; "
            "final per-emotion total = noise_min + voice_min)"
        )

    # ---------------------------
    # Mode 3: Strict shared minimum across all (partition, emotion) combos
    # ---------------------------
    elif normalize_mode == 3:
        output_path = categories_dir / "data_n_3.xlsx"
        combo_counts = (
            df.groupby(["_partition", "_emotion"])
            .size()
            .unstack(fill_value=0)
        )

        # Require both partitions and all emotions in both partitions
        required_partitions = {"noise", "voice"}
        present_partitions = set(combo_counts.index.astype(str).tolist())
        missing_partitions = required_partitions - present_partitions
        if missing_partitions:
            raise ValueError(
                f"normalize_mode=3 requires both partitions to exist. Missing: {sorted(missing_partitions)}"
            )

        missing_pairs = []
        for p in ["noise", "voice"]:
            for e in type_cols:
                if e not in combo_counts.columns or int(combo_counts.loc[p, e]) == 0:
                    missing_pairs.append(f"({p}, {e})")

        if missing_pairs:
            raise ValueError(
                "normalize_mode=3 requires every (partition, emotion) combination to exist, "
                "but these combos are missing: " + ", ".join(missing_pairs)
            )

        shared_min = int(combo_counts.loc[["noise", "voice"], type_cols].min().min())

        normalized_df = (
            df.groupby(["_partition", "_emotion"], group_keys=False)
            .sample(n=shared_min, random_state=random_state)
            .sample(frac=1, random_state=random_state)
            .reset_index(drop=True)
        )

        target_count = shared_min
        mode_description = (
            "Strict partition+emotion normalization "
            "(all partition/emotion combos sampled to shared minimum; "
            "final per-emotion total = shared_min * 2)"
        )
    # ---------------------------
    # Mode 4: Intensity-only (global least intensity)
    # ---------------------------
    elif normalize_mode == 4:
        intensity_cols = [c for c in ['INeutral', 'I1', 'I2', 'I3'] if c in df.columns]
        if not intensity_cols:
            raise ValueError("No intensity columns found in dataset.")

        # remove no rows with no instensity        
        df["_intensity"] = df[intensity_cols].idxmax(axis=1)
        has_intensity = df[intensity_cols].sum(axis=1) > 0
        df = df[has_intensity].copy()

        df["_intensity"] = df[intensity_cols].idxmax(axis=1)
        intensity_counts = df["_intensity"].value_counts().sort_values()
        target_count = int(intensity_counts.iloc[0])
        least_intensity = str(intensity_counts.index[0])

        normalized_df = (
            df.groupby("_intensity", group_keys=False)
            .sample(n=target_count, random_state=random_state)
            .sample(frac=1, random_state=random_state)
            .reset_index(drop=True)
        )
        normalized_df = normalized_df.drop(columns=["_intensity"])
        mode_description = "Intensity-only normalization (global least intensity; partition ignored during sampling)"


    # Build output and append final Partition column at the end
    if "Partition" in normalized_df.columns:
        normalized_df = normalized_df.drop(columns=["Partition"])

    output_df = normalized_df.drop(
        columns=[c for c in ["_emotion", "_partition"] if c in normalized_df.columns]
    ).copy()
    
    # Only add the Partition column if the Partition is used
    if normalize_mode != 1:
        output_df["Partition"] = normalized_df["_partition"].values

    output_df.to_excel(output_path, index=False)

    summary = {
        "normalize_mode": mode_used,
        "mode_description": mode_description,
        "least_occurring_emotion_original": least_emotion_overall,
        "least_occurring_count_original": least_emotion_overall_count,
        "target_count_used": target_count,
        "rows_written": int(len(output_df)),
        "output_file": str(output_path),
   }
    
    if verbose:
        print(f"normalize_mode = {mode_used}")
        print(f"Mode: {mode_description}")
        print(f"Least occurring emotion in original sheet: {least_emotion_overall} ({least_emotion_overall_count})")
        print(f"Target count used for sampling: {target_count}")
        print(f"Normalized file saved to: {output_path}")

    return summary