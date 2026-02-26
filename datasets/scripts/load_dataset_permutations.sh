#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "➡️ Starting To load data ➡️ "
echo "⌛️ Combining Data Files 🪡..."
python3 "$DIR/cli_interpreter.py" combine

# Now create different dataset subsets
datasets=("CREMA-D" "EmoGator" "JL Corpus" "MELD" "RAVDESS" "SAVEE" "TESS" "VIVAE")
letters=("c" "e" "j" "m" "r" "s" "t" "v")

n=${#datasets[@]}
max=$((1 << n))
full=$((max - 1))

for ((mask=1; mask<max; mask++)); do

  name=""
  disunion=()

  for ((i=0; i<n; i++)); do
    if (( mask & (1 << i) )); then
      name+="${letters[i]}"
    else
      disunion+=("${datasets[i]}")
    fi
  done

  outpath="dataset_combinations"
  outname="data_${name}"
  echo "🪡 -> ${outname}"
  python3 "$DIR/cli_interpreter.py" combine join "$outname" "$outpath" "${disunion[@]}"
done

echo "✅ Data Files Combined 🪡..."

echo "🏁 Finished Loading Data 🏁"
