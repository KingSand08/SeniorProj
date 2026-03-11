"""Generate emotion-subset datasets from data.xlsx without modifying the original.

- Input:  DATASET_DIR/data.xlsx
- Output: DATASET_DIR/emotion_combinations/raw/data_{emo-emo-...}.xlsx
          where each emo is the first 3 letters of the emotion, lowercase, joined by '-'.

- For each emotion subset (order-independent), size >= MIN_EMOTIONS:
    - Keep rows where at least one INCLUDED emotion is 1
    - Remove rows where any EXCLUDED emotion is 1
    - Drop EXCLUDED emotion columns in the output
- Skip output if it already exists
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
from toneai_config import EMOTION_LABELS, DATASET_PATH

CODES = {e: e[:3].lower() for e in EMOTION_LABELS}  # neu joy tru fea sur sad dis ang ant



def main() -> int:
    # Same directory convention as your bash script:
    # datasets/scripts/<this_file>.py -> datasets/categories
    dataset_dir = (Path(__file__).resolve().parent / "categories").resolve()
    infile = DATASET_PATH / "data.xlsx"
    outdir = DATASET_PATH / "emotion_combinations" / "raw"
    outdir.mkdir(parents=True, exist_ok=True)

    MIN_EMOTIONS = 4
    SKIP_FULL = False  # set True to skip the 9-emotion subset

    if not infile.exists():
        print(f"[!] Missing input: {infile}", file=sys.stderr)
        return 1

    print(f"➡️ Emotion permutations from: {infile}")
    print(f"📁 Output dir: {outdir}")
    print(f"🔢 Minimum emotions per subset: {MIN_EMOTIONS}")
    print("⌛️ Generating Emotion Permutation Data Files 🪡...")

    df = pd.read_excel(infile, engine="openpyxl")

    # Validate emotion columns
    missing = [e for e in EMOTION_LABELS if e not in df.columns]
    if missing:
        print(f"[!] data.xlsx missing emotion columns: {missing}", file=sys.stderr)
        return 1

    # Ensure label cols are numeric-ish for sums (NaNs -> 0)
    df[EMOTION_LABELS] = df[EMOTION_LABELS].fillna(0)

    # Build combo list so tqdm has a known total
    combos: list[tuple[str, ...]] = []
    for k in range(MIN_EMOTIONS, len(EMOTION_LABELS) + 1):
        combos.extend(list(combinations(EMOTION_LABELS, k)))

    if SKIP_FULL:
        combos = [c for c in combos if len(c) != len(EMOTION_LABELS)]

    total_written = 0
    total_skipped = 0

    for included_tuple in tqdm(combos, desc=f"Emotion combos (k>={MIN_EMOTIONS})"):
        included = list(included_tuple)
        excluded = [e for e in EMOTION_LABELS if e not in included]

        name = "-".join(CODES[e] for e in included)
        outpath = outdir / f"data_{name}.xlsx"

        # Skip if already exists
        if outpath.exists():
            total_skipped += 1
            continue

        # Keep rows: at least one included emotion is 1
        keep = df[included].sum(axis=1) > 0

        # Remove rows: any excluded emotion is 1
        if excluded:
            keep &= (df[excluded].sum(axis=1) == 0)

        out_df = df.loc[keep].copy()

        # Drop excluded emotion columns in the output
        if excluded and not out_df.empty:
            out_df.drop(columns=excluded, inplace=True)

        out_df.to_excel(outpath, index=False, engine="openpyxl")
        total_written += 1

    tqdm.write(f"✅ Done. wrote={total_written}, skipped={total_skipped}, outdir={outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())