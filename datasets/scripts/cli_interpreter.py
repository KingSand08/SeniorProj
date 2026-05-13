#!/usr/bin/env python3
"""Small command-line entrypoint for ToneAI dataset ingestion utilities.

This script routes a single command to functions implemented in `dataset_manager`
(kept in the same directory). It is intended to be run from the terminal to
load individual datasets and/or build a combined dataset.

Note:
  `dataset_manager.py` is imported by temporarily adding this script's directory
  to `sys.path`, allowing the script to run without requiring the project to be
  installed as a package.
  
Commands:
    - load_cremad       Load/prepare the CREMA-D dataset.
    - load_emogator     Load/prepare the EmoGator dataset.
    - load_jlcorpus     Load/prepare the JL Corpus dataset.
    - load_tess         Load/prepare the TESS dataset.
    - load_meld         Load/prepare the MELD dataset.
    - combine           Combine all prepared datasets into a single output.
    - normalize_soft    Normalize in terms of the lowest occurring emotion only.
    - normalize_medium  Normalize in terms of the lowest emotion in each partition individually.
    - normalize_hard    Normalize in terms of the lowest emotion of both partitions, split evenly.

Aliases:
    - load_crema, load_crema-d      -> load_cremad
    - load_jl-corpus                -> load_jlcorpus
    - load_ravdess                  -> load_ravdess
    - load_savee                    -> load_savee
    - load_tess                     -> load_tess
    - load_meld                     -> load_meld
    - combine_datasets, combine-all -> combine
    - normalize_soft                -> normalize_s
    - normalize_medium,             -> normalize_m
    - normalize_hard                -> normalize_h
    - normalize_intensity           -> normalize_i

Usage:
    - python3 cli_interpreter.py load_cremad
    - python3 cli_interpreter.py load_emogator
    - python3 cli_interpreter.py load_jlcorpus
    - python3 cli_interpreter.py load_savee
    - python3 cli_interpreter.py load_tess
    - python3 cli_interpreter.py load_meld
    - python3 cli_interpreter.py combine
    - python3 cli_interpreter.py normalize_s OR normalize_m OR normalize_h
    - python3 cli_interpreter.py normalize_i (just n1)

Returns:
    - 0 : Success
    - 1 : Command ran but failed due to an exception
    - 2 : Invalid usage or unknown command

"""
import sys
import pathlib

# Ensure this folder (datasets/scripts) is importable
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset_normalization import dataset_normalization

from dataset_manager import (
    load_cremad_dataset,
    load_emogator_dataset,
    load_jlcorpus_dataset,
    call_combine_datasets,
    load_ravdess_dataset,
    load_savee_dataset,
    load_tess_dataset,  
    load_meld_dataset,   
    load_vivae_dataset,
)

DATASET_DIR = SCRIPT_DIR.resolve().parent / "categories"

def verify_existance(fname:str, alt_dir:str = None) -> bool:
    if alt_dir:
        file_dir = DATASET_DIR/ alt_dir / f'{fname}.xlsx'
    else:
        file_dir = DATASET_DIR / f'{fname}.xlsx'
    if file_dir.exists():
        print(f"[✓] Already in {file_dir}")
        return True
    else:
        return False

def main(argv: list[str]) -> int:
    cmd = argv[0].strip().lower()

    try:
        if cmd in ("load_cremad", "load_crema", "load_crema-d"):
            if verify_existance("crema-d"):
                return
            load_cremad_dataset()
        elif cmd == "load_emogator":
            if verify_existance("emogator"):
                return
            load_emogator_dataset()
        elif cmd in ("load_jlcorpus", "load_jl-corpus"):
            if verify_existance("jlcorpus"):
                return
            load_jlcorpus_dataset()
        elif cmd in ("load_ravdess"):
            if verify_existance("ravdess"):
                return
            load_ravdess_dataset()
        elif cmd in ("load_savee"):
            if verify_existance("savee"):
                return
            load_savee_dataset()
        elif cmd in ("load_tess"):
            if verify_existance("tess"):
                return
            load_tess_dataset()
        elif cmd in ("load_meld"):
            if verify_existance("meld"):
                return
            load_meld_dataset()
        elif cmd in ("load_vivae"):
            if verify_existance("vivae"):
                return
            load_vivae_dataset()
        elif cmd in ("combine", "combine_datasets", "combine-all"):
            if len(argv) > 1:
                if sys.argv[2] == 'join':
                    out_file_name = sys.argv[3]
                    out_file_path = sys.argv[4]
                    if verify_existance(out_file_name, out_file_path):
                        return
                    disunion = sys.argv[4:]
                    if len(disunion) > 0:
                        call_combine_datasets(disunion, out_file_name, out_dir=out_file_path)
                elif sys.argv[2] == 'name':
                    out_file_name = sys.argv[3]
                    call_combine_datasets(out_name=out_file_name, out_dir=out_file_path)
                else:
                    raise ValueError("[!] Pease use `combine` | `combine join 'name.xlsx' [disjoint union set] | combine name 'name.xlsx'")
            else:
                if verify_existance("data"):
                    return
                call_combine_datasets()
        elif cmd in ("normalize_hard normalize_h"):
            if verify_existance("data_n_3"):
                return
            dataset_normalization(3)
        elif cmd in ("normalize_medium normalize_m"):
            if verify_existance("data_n_2"):
                return
            dataset_normalization(2)
        elif cmd in ("normalize_soft normalize_s"):
            if verify_existance("data_n_1"):
                return
            dataset_normalization(1)
        elif cmd in ("normalize_intensity", "normalize_i"):
            if verify_existance("data_n_i1"):
                return
            dataset_normalization(4)
        else:
            print(f"[!] Unknown dataset command: {cmd}")
            print("╰─> Valid: load_cremad (🌿) | load_emogator (🐊) | load_jlcorpus (🤖) | load_ravdess (🗣️) | load_savee (✌️) | load_tess (🌳) | load_meld (🥘) | load_vivae(☕️) | combine (🪡) | normalize_soft/normalize_medium/normalize_hard (🟥🟦🟨🟩)")
            return 2
    except Exception as e:
        print(f"[!] Dataset load failed: {e}")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
