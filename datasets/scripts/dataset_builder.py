import os, sys, pathlib
from collections import OrderedDict
from typing import Callable, Optional, Dict, Any
import pathlib
from typing import List

# Import the config variables, for these functions those would be the Tone AI dataset labels
project_root = pathlib.Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from toneai_config import EMOTION_LABELS, INTENSITY_LABELS

def dataset_loader(dataset_name: str, emotion_mapper: dict, intensity_mapper: dict, file_parse_func: Callable[[str], Optional[Dict[str, Any]]], out_location: pathlib.PosixPath = None, custom_loader = None ) -> pathlib.Path:
    """Dataset Loader/Generator
    
    Loads all the files in a dataset and maps the dataset specific emotions, to the proper ToneAI emotion types.
    Outputs the file in either the given output location `out_location`, or defaults to ./datasets/categories.
    The output is specific just to the dataset, if a combination of datasets are needed, please refer to the 
    `comine_datasets` in this module.
    
    Args:
        - dataset_name (str): is the name of the dataset, should be the name that will be used for model training.
        - emotion_mapper (dict): is the map for which the dataset emotion is mapped to the acceptable ToneAI dataset.
        - intensity_mapper (dict): is the map for which the dataset intensity is mapped to the acceptable ToneAI 
            dataset.
        - file_parse_func (Callable[[str], Optional[Dict[str, Any]]]): is the function which will parse each file in
            the dataset. Each dataset is responsible for its own unique file parsing to handle their unique file 
            formatting.
        - out_location (pathlib.PosixPath): is the desired location of the out file (dataset data excel sheet).
        - custom_loader: Option for a custom load function to handle specific datasets that don't follow the filename format (e.g., MELD).
    
    Results:
        - pathlib.Path: the filepath for the output file.
    
    Yields:
        - generates dataset based excel file.
    
    """
    if emotion_mapper is None and intensity_mapper is None:
        raise ValueError(f"[!] Both the Emotion and the Intensity maps are blank! Please have at least ONE not `None`.")
    elif emotion_mapper is None:
        print("[?] Skipping emotion mapping (`emotion_mapper = None`), if this was intentional ignore this message, otherwise please fix your function call.")
    elif intensity_mapper is None:
        print("[?] Skipping intensity mapping (`intensity_mapper = None`), if this was intentional ignore this message, otherwise please fix your function call.")
    
    script_dir = pathlib.Path(__file__).resolve().parent
    base_dir   = script_dir.parent
    data_dir   = base_dir / "files" / dataset_name

    if out_location is None:
        out_xlsx   = base_dir / "categories" / f"{dataset_name.lower().replace(' ', '')}.xlsx"
    else:
        out_xlsx = out_location / f"{dataset_name.lower().replace(' ', '')}.xlsx"
        
    if not data_dir.exists():
        raise FileNotFoundError(f"[!] Data directory not found: {data_dir}")

    try:
        import pandas as pd  # requires openpyxl for xlsx
    except Exception as e:
        sys.stderr.write("[!] pandas/openpyxl required. Try: pip install pandas openpyxl\n")
        raise

    if not data_dir.exists():
        raise FileNotFoundError(f"[!] Data directory not found: {data_dir}")

    columns = ['Id', 'Dataset', 'File',]
    columns.extend(EMOTION_LABELS)
    columns.extend(INTENSITY_LABELS)

    # 1. Map each file to proper emotion and intensity class
    # 1a. Handling dataset datasheet building externally
    if custom_loader is not None:
        rows = custom_loader(data_dir, dataset_name)
        df = pd.DataFrame(rows)
        # Ensure all required columns exist; missing -> fill 0
        df = df.reindex(columns=columns, fill_value=0)
        label_cols = EMOTION_LABELS + INTENSITY_LABELS
        df[label_cols] = df[label_cols].fillna(0).astype(int)

    # 1b. Handling dataset datasheet building internally
    else:
        # 2. Collect and sort files
        files = []
        for root, _, fnames in os.walk(data_dir):
            for fn in fnames:
                lf = fn.lower()
                if lf.endswith(('.wav')):
                    files.append(os.path.join(root, fn))
        files.sort()

        rows = []
        rid = 0
        for file_abspath in files: 
            # Parse the file contents based on dataset file format
            parsed_file_data = file_parse_func(file_abspath)
                
            # Verify mapping
            if emotion_mapper is not None:
                ecache = emotion_mapper.get(parsed_file_data["found_emotion"])
                if ecache is None:
                    continue
                elif ecache not in EMOTION_LABELS:
                    raise FileNotFoundError(f"ERROR CAPTURING FILE AT EMOTION: {parsed_file_data['found_emotion']}")
            else:
                ecache = None
            if intensity_mapper is not None:
                if parsed_file_data["found_intensity"] is None:
                    icache = None
                else:
                    icache = intensity_mapper.get(parsed_file_data["found_intensity"])
                    if icache is None:
                        continue
                    elif icache not in INTENSITY_LABELS:
                        raise FileNotFoundError(f"ERROR CAPTURING FILE AT INTENSITY: {parsed_file_data['found_intensity']}")
            else:
                icache = None
            
            # Setup row
            row = OrderedDict((c, 0) for c in columns)
            row['Dataset'] = dataset_name
            row['Id'] = rid
            row['File'] = str(pathlib.Path(file_abspath).relative_to(data_dir))

            # Add data to row
            if ecache is not None:
                row[ecache] = 1
            if icache is not None:
                row[icache] = 1

            # Advance to next file
            rows.append(row)
            rid += 1

        df = pd.DataFrame(rows, columns=columns)
    
    # 3. Export to report excel sheet
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_xlsx, index=False, engine='openpyxl')
    
    # 4. Print report export status
    print(f"[OK] Wrote {out_xlsx} with {len(df)} rows.")
    return out_xlsx

def combine_datasets(dataset_names: List[str], out_name: str = "data.xlsx", desired_out_path:pathlib.PosixPath = None ) -> pathlib.Path:
    """Combine already-exported category sheets from /categories into one /categories/{out_name}.

    Args:
        - dataset_names (List[str]): List of strings which refer to the database name.
        - out_name (str): Is the desired name of the output file, default value is `data.xlsx`.
        - desired_out_path (pathlib.PosixPath): Is the desired location of the out file (combined data excel sheet).
    
    Results:
        - pathlib.Path: the filepath for the output file.
    
    Yields:
        - generates combined dataset based excel file.
    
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

    def read_xlsx(path: pathlib.Path):
        if not path.exists():
            raise FileNotFoundError(f"[!] Missing input: {path}")
        return pd.read_excel(path)

    def ensure_columns(df, default_dataset: str):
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
        path = cat_dir / f'{ds.lower().replace(" ", "")}.xlsx'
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

    if desired_out_path:
        out_path = cat_dir / desired_out_path / out_name
    else:
        out_path = cat_dir / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_excel(out_path, index=False, engine="openpyxl")

    print(f"[OK] Wrote {out_path} with {len(combined)} rows.")
    return out_path
