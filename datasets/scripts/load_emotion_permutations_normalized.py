"""Generate normalized (mode-1) emotion-combination datasets from data.xlsx.

- Input:  DATASET_DIR/data.xlsx
- Output: DATASET_DIR/emotion_combinations/norm/data_n_{codes}.xlsx
          where codes are 3-letter lowercase emotion codes joined by '-'
          (neu-joy-tru-...).

- Only generate subsets with size >= MIN_EMOTIONS.
- For each subset:
    - Keep rows where exactly one INCLUDED emotion column is 1
    - And all EXCLUDED emotion columns are 0
    - Drop EXCLUDED emotion columns in the output
    - Normalize "mode 1": downsample each INCLUDED emotion to the minimum count
- Skip creating a file if it already exists.
"""

from __future__ import annotations

from pathlib import Path
from itertools import combinations
import sys

import pandas as pd
from tqdm import tqdm

# Import the config variables, for these functions those would be the Tone AI dataset labels
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from toneai_config import EMOTION_LABELS, DATASET_PATH, MIN_EMOTIONS
from dataset_normalization import dataset_normalization

CODES = {e: e[:3].lower() for e in EMOTION_LABELS}  # neu joy tru fea sur sad dis ang ant
NORM_TYPE = 1


def main() -> int:
    infile = DATASET_PATH / "data.xlsx"
    indir = DATASET_PATH / "emotion_combinations" / "raw"
    outdir = DATASET_PATH / "emotion_combinations" / "norm"
    outdir.mkdir(parents=True, exist_ok=True)
    indir.mkdir(parents=True, exist_ok=True)

    if not infile.exists():
        print(f"[!] Missing input: {infile}", file=sys.stderr)
        return 1
    
    print(f"➡️ Emotion permutations from: {infile}")
    print(f"📁 Output dir: {outdir}")
    print(f"🔢 Minimum emotions per subset: {MIN_EMOTIONS}")
    print(f"🗿 Normalization Type: {NORM_TYPE}")
    print("⌛️ Generating Normalized Emotion Permutation Data Files 🪡...")

    df = pd.read_excel(infile, engine="openpyxl")
    df[EMOTION_LABELS] = df[EMOTION_LABELS].fillna(0).astype(int)

    CODES = {e: e[:3].lower() for e in EMOTION_LABELS}

    combo_list: list[tuple[str, ...]] = []
    for k in range(MIN_EMOTIONS, len(EMOTION_LABELS) + 1):
        combo_list.extend(list(combinations(EMOTION_LABELS, k)))

    total_written = 0
    total_skipped = 0
    
    for included_tuple in tqdm(combo_list, desc=f"Emotion Sets Normalized (k>={MIN_EMOTIONS})"):
        included = list(included_tuple)
        excluded = [e for e in EMOTION_LABELS if e not in included]

        name = "-".join(CODES[e] for e in included)
        outpath = outdir / f"data_n_{name}.xlsx"

        if outpath.exists():
            total_skipped += 1
            continue

        # keep rows with exactly one included emotion and no excluded emotions
        keep = (df[included].sum(axis=1) == 1)
        if excluded:
            keep &= (df[excluded].sum(axis=1) == 0)

        subset = df.loc[keep].copy()
        if subset.empty:
            total_skipped += 1
            continue

        # ensure every included emotion exists at least once; otherwise skip
        if any(int(subset[e].sum()) == 0 for e in included):
            total_skipped += 1
            continue
        
        outpath = outdir / f"data_n_{NORM_TYPE}_{name}.xlsx"
        if outpath.exists():
            total_skipped += 1
            continue
        
        dataset_normalization(
            NORM_TYPE,
            input_path = indir / f"data_{name}.xlsx",
            output_path = outpath,
            emotion_cols = included,
            verbose = False,
        )
        total_written += 1

    tqdm.write(f"✅ Done. wrote={total_written}, skipped={total_skipped}, outdir={outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())