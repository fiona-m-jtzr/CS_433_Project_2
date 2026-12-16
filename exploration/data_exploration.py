from pathlib import Path
import matplotlib.pyplot as plt 
import numpy as np
import networkx as nx
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
YEAR_DIR = Path(__file__).resolve().parents[1] / "data" / "year_profiles"
FIG_DIR = Path(__file__).resolve().parent / "figures"   
FIG_DIR.mkdir(exist_ok=True)       

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.exploration.exploration_utils import *

if __name__ == "__main__":
    #grids, P = load_data()
    grids, _ = load_data() 
    P = load_year()             
    rng = np.random.default_rng(0)

       
    corr_neighbour(P, rng)
    load_curves(P[0])
    load_difference(P)
    load_profile(P)
    grid_graph(grids[0])
    
    #plt.show()

