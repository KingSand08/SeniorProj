#!/usr/bin/env python3
import sys
import pathlib

# Ensure this folder (datasets/scripts) is importable
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset_manager import (
    load_cremad_dataset,
    load_emogator_dataset,
    load_jlcorpus_dataset,
    call_combine_datasets,
)

def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("Usage: python3 cli_interpreter.py {load_cremad|load_emogator|load_jlcorpus|combine}")
        return 2

    cmd = argv[0].strip().lower()

    try:
        if cmd in ("load_cremad", "load_crema", "load_crema-d"):
            load_cremad_dataset()
        elif cmd == "load_emogator":
            load_emogator_dataset()
        elif cmd in ("load_jlcorpus", "load_jl-corpus"):
            load_jlcorpus_dataset()
        elif cmd in ("combine", "combine_datasets", "combine-all"):
            call_combine_datasets()
        else:
            print(f"[!] Unknown dataset command: {cmd}")
            print("╰─> Valid: load_cremad (🌿) | load_emogator (🐊) | load_jlcorpus (🤖) | combine (🪡)")
            return 2
    except Exception as e:
        print(f"[!] Dataset load failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
