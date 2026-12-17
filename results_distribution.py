"""
Distribution of the test errors (boxplots): for every grid and gap setting, the best
configuration of each model (selected on validation) and the best baseline.
See compare_best in src/results/results_utils.py.

    RUNS_DIR=/scratch/jetzer/runs python results_distribution.py

PATTERN selects the run folders (inside RUNS_DIR). Figures and table go to images/best/.
"""
from src.results.results_utils import compare_best

PATTERN = "*final-one_grid_90_*-e100-s4_*"      # seed 4 only

if __name__ == "__main__":
    compare_best(PATTERN, out_dir="images/best")