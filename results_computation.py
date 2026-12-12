"""
Compare trained models on the test set (see src/results/results_utils.py).

    python results_computation.py

List the run folders (inside RUNS_DIR) to compare below. The table (results.csv) and the
plots are written to images/.
"""
from src.results.results_utils import compare_runs

RUNS = [
    "2026-12-12_1801_test-gnn-physical_w96",
]

if __name__ == "__main__":
    compare_runs(RUNS, out_dir="images")