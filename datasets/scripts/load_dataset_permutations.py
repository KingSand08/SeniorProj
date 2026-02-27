"""Dataset combination builder (Python version of your bash script).

- Input:  DATASET_DIR/data.xlsx
- Output: DATASET_DIR/dataset_combinations/data_{outname}.xlsx
          where outname is "data_<letters>" using fixed letter mapping 
          (c,e,j,m,r,s,t,v)
          
- Generates all non-empty dataset subsets (order-independent) from:
      CREMA-D, EmoGator, JL Corpus, MELD, RAVDESS, SAVEE, TESS, VIVAE
- For each subset, calls:
    python3 cli_interpreter.py combine join <outname> <outpath> <disunion...>
- Skips calling the combine-join if the target output file already exists at:
    DATASET_DIR / outpath / (outname + ".xlsx")

"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from tqdm import tqdm


DATASETS = ["CREMA-D", "EmoGator", "JL Corpus", "MELD", "RAVDESS", "SAVEE", "TESS", "VIVAE"]
LETTERS  = ["c",       "e",        "j",         "m",    "r",      "s",      "t",    "v"]



def main() -> int:
    dir_ = Path(__file__).resolve().parent
    cli = dir_ / "cli_interpreter.py"

    # For existence checks (same convention you use elsewhere):
    dataset_dir = (dir_ / ".." / "categories").resolve()
    outpath = "dataset_combinations"
    outdir = dataset_dir / outpath
    outdir.mkdir(parents=True, exist_ok=True)

    print("➡️ Starting To load data ➡️ ")
    print(f"📁 Output dir: {outdir}")
    print("⌛️ Combining Data Files 🪡...")

    # 1) Build the full combined file
    subprocess.run([sys.executable, str(cli), "combine"], check=True)

    # 2) Generate all non-empty subsets via bitmask
    n = len(DATASETS)
    max_mask = 1 << n

    # Empty set exclusion
    masks = list(range(1, max_mask))

    total_written = 0
    total_skipped = 0
    
    for mask in tqdm(masks, desc="Dataset combos"):
        name_parts = []
        disunion = []

        for i in range(n):
            if mask & (1 << i):
                name_parts.append(LETTERS[i])
            else:
                disunion.append(DATASETS[i])

        name = "".join(name_parts)
        outname = f"data_{name}"
        outfile = outdir / f"{outname}.xlsx"

        # Skip if already exists
        if outfile.exists():
            total_skipped += 1
            continue

        # combine join outname, outpath, and disunion
        cmd = [sys.executable, str(cli), "combine", "join", outname, outpath, *disunion]
        subprocess.run(cmd, check=True)
        total_written += 1
        tqdm.write(f"🪡 -> {outname} wrote={total_written}, skipped={total_skipped}. Outputs in: {outdir}")
        

    tqdm.write(f"✅ Done. wrote={total_written}, skipped={total_skipped}, outdir={outdir}")
    print("🏁 Finished Loading Data 🏁")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())