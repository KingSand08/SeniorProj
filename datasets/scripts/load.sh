#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "➡️ Starting To load data ➡️ "

echo "⌛️ Loading CREMA-D 🌿..."
python3 "$DIR/cli_interpreter.py" load_cremad
echo "✅ Loaded CREMA-D 🌿..."

echo "⌛️ Loading EmoGator 🐊..."
python3 "$DIR/cli_interpreter.py" load_emogator
echo "✅ Loaded EmoGator 🐊..."

echo "⌛️ Loading JL Corpus 🤖..."
python3 "$DIR/cli_interpreter.py" load_jlcorpus
echo "✅ Loaded JL Corpus 🤖..."

echo "⌛️ Loading RAVDESS 🗣️..."
python3 "$DIR/cli_interpreter.py" load_ravdess
echo "✅ Loaded RAVDESS 🗣️..."

echo "⌛️ Loading SAVEE ✌️..."
python3 "$DIR/cli_interpreter.py" load_savee
echo "✅ Loaded SAVEE ✌️..."

echo "⌛️ Loading TESS 🌳..."
python3 "$DIR/cli_interpreter.py" load_tess
echo "✅ Loaded TESS 🌳..."

echo "⌛️ Loading MELD 🥘..."
python3 "$DIR/cli_interpreter.py" load_meld
echo "✅ Loaded MELD 🥘..."

echo "⌛️ Loading VIVAE ☕️..."
python3 "$DIR/cli_interpreter.py" load_vivae
echo "✅ Loaded VIVAE ☕️..."

echo "⌛️ Combining Data Files 🪡..."
python3 "$DIR/cli_interpreter.py" combine
echo "✅ Data Files Combined 🪡..."

echo "⌛️ Normalizing the Datsets for training 🟥🟦🟨🟩..."
python3 "$DIR/cli_interpreter.py" normalize_s
python3 "$DIR/cli_interpreter.py" normalize_m
python3 "$DIR/cli_interpreter.py" normalize_h
python3 "$DIR/cli_interpreter.py" normalize_i
echo "✅ Finished Normalizing the Datsets for training 🟥🟦🟨🟩..."

echo "🏁 Finished Loading Data 🏁"
