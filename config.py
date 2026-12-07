from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

METER_DIR     = Path(os.environ.get("METER_DIR", ROOT / "data" / "raw" / "smart_meters"))          
GRID_JSON_DIR = Path(os.environ.get("GRID_JSON_DIR", ROOT / "data" / "raw" / "grids"))       
SIM_DIR       = Path(os.environ.get("SIM_DIR", ROOT / "data"  / "simulation"))     
PRO_DIR       = Path(os.environ.get("PRO_DIR", ROOT / "data"  / "processed"))      
RUNS_DIR      = Path(os.environ.get("RUNS_DIR", ROOT / "data"  / "runs"))

SEED = 4