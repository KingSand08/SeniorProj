#!/usr/bin/env python3
import os, sys, argparse, pathlib
from collections import OrderedDict
from typing import Callable, Optional, Dict, Any

def dataset_loader(dataset_name: str, emotion_mapper: dict, intensity_mapper: dict, file_parse_func: Callable[[str], Optional[Dict[str, Any]]]):
    # --- args & defaults (CLI > env > defaults from script location) ---
    script_dir = pathlib.Path(__file__).resolve().parent
    base_dir   = script_dir.parent
    data_dir   = base_dir / "files" / dataset_name
    out_xlsx   = base_dir / "categories" / f"{dataset_name.lower().replace(" ", "")}.xlsx"
    
    if not data_dir.exists():
        raise FileNotFoundError(f"[!] Data directory not found: {data_dir}")

    # --- deps ---
    try:
        import pandas as pd  # requires openpyxl for xlsx
    except Exception as e:
        sys.stderr.write("[!] pandas/openpyxl required. Try: pip install pandas openpyxl\n")
        raise

    if not data_dir.exists():
        raise FileNotFoundError(f"[!] Data directory not found: {data_dir}")

    columns = [
        'Id', 'Dataset', 'File',                                                                # File Documentation Settings
        'Neutral','Joy','Trust','Fear','Surprise','Sadness','Disgust','Anger','Anticipation',   # Emotion Information
        'INeutral','I1','I2','I3',                                                              # Intensity Information
    ]

    # 1. Collect and sort files
    files = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            lf = fn.lower()
            if lf.endswith(('.wav')):
                files.append(os.path.join(root, fn))
    files.sort()

    rows = []
    rid = 0

    # 2. Map each file to proper emotion and intensity class
    for file_abspath in files: 
        # Parse the file contents based on dataset file format
        parsed_file_data = file_parse_func(file_abspath)
               
        # Verify mapping
        ecache = emotion_mapper.get(parsed_file_data["found_emotion"])
        if ecache is None:
            continue
        elif ecache not in ('Neutral','Joy','Trust','Fear','Surprise','Sadness','Disgust','Anger','Anticipation',):
            raise FileNotFoundError(f"ERROR CAPTURING FILE AT EMOTION: {parsed_file_data["found_emotion"]}")
        icache = intensity_mapper.get(parsed_file_data["found_intensity"])
        if icache is None:
            continue
        elif icache not in ('INeutral','I1','I2','I3',):
            raise FileNotFoundError(f"ERROR CAPTURING FILE AT INTENSITY: {parsed_file_data["found_intensity"]}")
        
        # Setup row
        row = OrderedDict((c, 0) for c in columns)
        row['Dataset'] = dataset_name
        row['Id'] = rid
        row['File'] = str(pathlib.Path(file_abspath).relative_to(data_dir))

        # Add data to row
        row[ecache] = 1
        row[icache] = 1

        # Advance to next file
        rows.append(row)
        rid += 1

    # 3. Export to report excel sheet
    df = pd.DataFrame(rows, columns=columns)
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_xlsx, index=False, engine='openpyxl')

    # 4. Print report export status
    print(f"[OK] Wrote {out_xlsx} with {len(df)} rows.")
    return out_xlsx