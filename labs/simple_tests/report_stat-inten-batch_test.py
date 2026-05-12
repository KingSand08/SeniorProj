import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from toneai_config import OPTUNA_INTENSITY_DB_NAME
from toneai.ml.reports import optuna_stats_gen

simple_stats = optuna_stats_gen('i', OPTUNA_INTENSITY_DB_NAME, [128, 75, 50, 25, 1])

# simple_stats.print_all(title="Batch Test Results Max Scores", mode='max', cm_enabled = False)
# simple_stats.print_all(title="Batch Test Results Trial Evals", mode='sum')

simple_stats.run_live_dashboard(
    title="Batch Test Live Report",
    refresh_seconds=5,
)