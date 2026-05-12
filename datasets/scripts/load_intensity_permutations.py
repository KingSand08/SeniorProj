"""Generate intensity-subset datasets from data.xlsx without modifying the original.

- Input:  DATASET_DIR/data.xlsx
- Output: DATASET_DIR/intensity_combinations/raw/data_{inten-inten-...}.xlsx
          where each inten is the first 3 letters of the intensity, lowercase, joined by '-'.

- For each intensity subset (order-independent), size >= MIN_INTENSITIES:
    - Keep rows where at least one INCLUDED intensity is 1
    - Remove rows where any EXCLUDED intensity is 1
    - Drop EXCLUDED intensity columns in the output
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
from toneai_config import INTENSITY_LABELS, DATASET_PATH, MIN_INTENSITIES

CODES = {e: e[:3].lower() for e in INTENSITY_LABELS}  # neu joy tru fea sur sad dis ang ant



def main() -> int:
    # Same directory convention as your bash script:
    # datasets/scripts/<this_file>.py -> datasets/categories
    dataset_dir = (Path(__file__).resolve().parent / "categories").resolve()
    infile = DATASET_PATH / "data.xlsx"
    outdir = DATASET_PATH / "intensity_combinations" / "raw"
    outdir.mkdir(parents=True, exist_ok=True)

    SKIP_FULL = False  # set True to skip the 4-intensity subset

    if not infile.exists():
        print(f"[!] Missing input: {infile}", file=sys.stderr)
        return 1

    print(f"➡️ Intensity permutations from: {infile}")
    print(f"📁 Output dir: {outdir}")
    print(f"🔢 Minimum intensities per subset: {MIN_INTENSITIES}")
    print("⌛️ Generating Intensity Permutation Data Files 🪡...")

    df = pd.read_excel(infile, engine="openpyxl")

    # Validate intensity columns
    missing = [i for i in INTENSITY_LABELS if i not in df.columns]
    if missing:
        print(f"[!] data.xlsx missing intensity columns: {missing}", file=sys.stderr)
        return 1

    # Ensure label cols are numeric-ish for sums (NaNs -> 0)
    df[INTENSITY_LABELS] = df[INTENSITY_LABELS].fillna(0)

    # Build combo list so tqdm has a known total
    combos: list[tuple[str, ...]] = []
    for k in range(MIN_INTENSITIES, len(INTENSITY_LABELS) + 1):
        combos.extend(list(combinations(INTENSITY_LABELS, k)))

    if SKIP_FULL:
        combos = [c for c in combos if len(c) != len(INTENSITY_LABELS)]

    total_written = 0
    total_skipped = 0

    for included_tuple in tqdm(combos, desc=f"Intensity combos (k>={MIN_INTENSITIES})"):
        included = list(included_tuple)
        excluded = [i for i in INTENSITY_LABELS if i not in included]

        name = "-".join(CODES[i] for i in included)
        outpath = outdir / f"data_{name}.xlsx"

        # Skip if already exists
        if outpath.exists():
            total_skipped += 1
            continue

        # Keep rows: at least one included intensity is 1
        keep = df[included].sum(axis=1) > 0

        # Remove rows: any excluded intensity is 1
        if excluded:
            keep &= (df[excluded].sum(axis=1) == 0)

        out_df = df.loc[keep].copy()

        # Drop excluded intensity columns in the output
        if excluded and not out_df.empty:
            out_df.drop(columns=excluded, inplace=True)

        out_df.to_excel(outpath, index=False, engine="openpyxl")
        total_written += 1

    tqdm.write(f"✅ Done. wrote={total_written}, skipped={total_skipped}, outdir={outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())