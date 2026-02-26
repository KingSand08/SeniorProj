#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# categories dir (same convention as your other scripts)
DATASET_DIR="$(cd "$DIR/../categories" && pwd)"
INFILE="$DATASET_DIR/data.xlsx"
OUTDIR="$DATASET_DIR/emotion_combinations"
mkdir -p "$OUTDIR"

# Minimum number of emotions in a subset
MIN_EMOTIONS=4

# Optional: skip generating the "all emotions" file (redundant vs data.xlsx)
SKIP_FULL=0

# Emotions + 3-letter lowercase codes (first 3 letters)
emotions=("Neutral" "Joy" "Trust" "Fear" "Surprise" "Sadness" "Disgust" "Anger" "Anticipation")
codes=("neu" "joy" "tru" "fea" "sur" "sad" "dis" "ang" "ant")

n=${#emotions[@]}
max=$((1 << n))
full=$((max - 1))

popcount() {
  local x=$1 c=0
  while (( x > 0 )); do
    (( c += x & 1 ))
    (( x >>= 1 ))
  done
  echo "$c"
}

echo "➡️ Emotion permutations from: $INFILE"
echo "📁 Output dir: $OUTDIR"
echo "🔢 Minimum emotions per subset: $MIN_EMOTIONS"

for ((mask=1; mask<max; mask++)); do
    if (( SKIP_FULL == 1 && mask == full )); then
    continue
    fi

    cnt="$(popcount "$mask")"
    if (( cnt < MIN_EMOTIONS )); then
    continue
    fi

    name_parts=()
    included=()

    for ((i=0; i<n; i++)); do
    if (( mask & (1 << i) )); then
        name_parts+=("${codes[i]}")
        included+=("${emotions[i]}")
    fi
    done

    name="$(IFS=-; echo "${name_parts[*]}")"
    out="$OUTDIR/data_${name}.xlsx"

    # Don't recreate if it already exists
    if [[ -f "$out" ]]; then
    echo "[SKIP] Exists: $out"
    continue
    fi

    echo "🪡 -> data_${name}.xlsx"

    python3 - "$INFILE" "$out" "${included[@]}" <<'PY'
import sys
import pandas as pd

infile = sys.argv[1]
outfile = sys.argv[2]
included = sys.argv[3:]

ALL = ["Neutral", "Joy", "Trust", "Fear", "Surprise", "Sadness", "Disgust", "Anger", "Anticipation"]
excluded = [e for e in ALL if e not in included]

df = pd.read_excel(infile, engine="openpyxl")

# Keep rows that belong to INCLUDED emotions, and remove rows that belong to EXCLUDED emotions.
keep = df[included].sum(axis=1) > 0
if excluded:
    keep &= (df[excluded].sum(axis=1) == 0)

out_df = df.loc[keep].copy()

# Drop EXCLUDED emotion columns from the output
if excluded:
    out_df.drop(columns=excluded, inplace=True)

out_df.to_excel(outfile, index=False)
PY

done

echo "✅ Done. Outputs in: $OUTDIR"