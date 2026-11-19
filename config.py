from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

METER_DIR     = DATA / "raw" / "smart_meters"          
GRID_JSON_DIR = DATA / "raw" / "grids_json"       
SIM_DIR       = DATA / "simulation"     
PRO_DIR       = DATA / "processed"      
RUNS_DIR      = ROOT / "runs"

SEED = 4