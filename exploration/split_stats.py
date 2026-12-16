import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from pathlib import Path

YEAR_DIR = Path(__file__).resolve().parents[1] / "data" / "year_profiles"
SPLITS = json.loads((Path(__file__).resolve().parents[1] / "data" / "processed" / "splits.json").read_text())["grids"]
PERIODS = {"train": ("2023-01-01", "2024-01-01"), 
           "val": ("2024-01-01", "2024-07-01"),
           "test": ("2024-07-01", "2025-01-01")}


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.exploration.exploration_utils import *


table = pd.DataFrame({s: split_stats(SPLITS[s], *PERIODS[s]) for s in PERIODS}).T
print(table.round(2))