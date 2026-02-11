import pathlib
import sys
from typing import List, Optional

def combine_datasets(dataset_names: List[str], out_name: str = "data.xlsx") -> pathlib.Path:
    """
    Combine already-exported category sheets from /categories into one /categories/{out_name}.
    dataset_names examples: ['CREMA-D', 'EmoGator', 'JL Corpus']
    """

    try:
        import pandas as pd
    except Exception:
        raise RuntimeError("[!] pandas/openpyxl required. Try: pip install pandas openpyxl")

    script_dir = pathlib.Path(__file__).resolve().parent
    base_dir   = script_dir.parent
    cat_dir    = base_dir / "categories"

    # canonical schema
    EMO_COLS = ['Neutral','Joy','Trust','Fear','Surprise','Sadness','Disgust','Anger','Anticipation']
    INT_COLS = ['INeutral','I1','I2','I3']
    FINAL_COLS = ['Id','Dataset','File', *EMO_COLS, *INT_COLS]

    # map friendly dataset names -> output filenames written by your loaders
    file_map = {
        "CREMA-D": "crema-d.xlsx",
        "EmoGator": "emogator.xlsx",
        "JL Corpus": "jlcorpus.xlsx",
    }

    def read_xlsx(path: pathlib.Path):
        if not path.exists():
            raise FileNotFoundError(f"[!] Missing input: {path}")
        return pd.read_excel(path)

    def ensure_columns(df, default_dataset: str):
        # Back-compat: if any old column names appear
        if "Sad" in df.columns and "Sadness" not in df.columns:
            df = df.rename(columns={"Sad": "Sadness"})

        if "Dataset" not in df.columns:
            df["Dataset"] = default_dataset
        if "File" not in df.columns:
            df["File"] = ""

        # ensure all required emo/int columns exist
        for c in EMO_COLS + INT_COLS:
            if c not in df.columns:
                df[c] = 0

        if "Id" not in df.columns:
            df["Id"] = range(len(df))

        # drop extras, enforce order
        for c in FINAL_COLS:
            if c not in df.columns:
                df[c] = 0 if c in (EMO_COLS + INT_COLS + ["Id"]) else ""
        return df[FINAL_COLS]

    def coerce_types(df):
        for c in EMO_COLS + INT_COLS:
            df[c] = df[c].fillna(0).astype(int)
        df["Id"] = df["Id"].fillna(0).astype(int)
        df["File"] = df["File"].astype(str)
        df["Dataset"] = df["Dataset"].astype(str)
        return df

    frames = []
    for ds in dataset_names:
        if ds not in file_map:
            raise ValueError(f"[!] Unknown dataset '{ds}'. Known: {list(file_map.keys())}")

        path = cat_dir / file_map[ds]
        df = read_xlsx(path)
        df = ensure_columns(df, default_dataset=ds)
        df = coerce_types(df)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # drop duplicates by Dataset+File (safety)
    combined = combined.drop_duplicates(subset=["Dataset","File"], keep="first").reset_index(drop=True)

    # reassign Id 0..N-1
    combined["Id"] = range(len(combined))

    # final order/types
    combined = coerce_types(combined[FINAL_COLS])

    out_path = cat_dir / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_excel(out_path, index=False, engine="openpyxl")

    print(f"[OK] Wrote {out_path} with {len(combined)} rows.")
    return out_path
