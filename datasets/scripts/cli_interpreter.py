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

Usage:
    - python3 cli_interpreter.py load_cremad
    - python3 cli_interpreter.py load_emogator
    - python3 cli_interpreter.py load_jlcorpus
    - python3 cli_interpreter.py load_savee
    - python3 cli_interpreter.py load_tess
    - python3 cli_interpreter.py load_meld
    - python3 cli_interpreter.py combine
    - python3 cli_interpreter.py normalize_s OR normalize_m OR normalize_h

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

def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("Usage: python3 cli_interpreter.py {load_cremad|load_emogator|load_jlcorpus|load_ravdess|load_savee|load_tess|load_meld|load_vivae|combine|normalize_soft/normalize_medium/normalize_hard}")
        return 2

    cmd = argv[0].strip().lower()

    try:
        if cmd in ("load_cremad", "load_crema", "load_crema-d"):
            load_cremad_dataset()
        elif cmd == "load_emogator":
            load_emogator_dataset()
        elif cmd in ("load_jlcorpus", "load_jl-corpus"):
            load_jlcorpus_dataset()
        elif cmd in ("load_ravdess"):
            load_ravdess_dataset()
        elif cmd in ("load_savee"):
            load_savee_dataset()
        elif cmd in ("load_tess"):
            load_tess_dataset()
        elif cmd in ("load_meld"):
            load_meld_dataset()
        elif cmd in ("load_vivae"):
            load_vivae_dataset()
        elif cmd in ("combine", "combine_datasets", "combine-all"):
            call_combine_datasets()
        elif cmd in ("normalize_hard normalize_h"):
            dataset_normalization(3)
        elif cmd in ("normalize_medium normalize_m"):
            dataset_normalization(2)
        elif cmd in ("normalize_soft normalize_s"):
            dataset_normalization(1)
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
