


######################## QUICK START ########################

#Change folder to model you want to analyze
L_model_path = ["2026-12-11_1747_gnn_no_phys_w96", 
                "2026-12-11_1747_gnn_phys_w96",
                "2026-12-11_1747_gnn_phys_w96",
                "2026-12-11_1747_gnn_phys_w96"]

#### Enter network index you want to analyze ####
i_network = 5



######################## IMPORTS ########################


import torch

from config import PRO_DIR, RUNS_DIR, SEED
from src.data.dataset import GapConfig, ImputationDataset, fit_stats, masked_mae
from src.data.dataset_kron_reduction import KronImputationDataset
from src.model.GNN import GNN
from src.model.gnn_model import ImputationGNN
from src.model.GRIN import ImputationGRIN
from src.physics.physics_loss import combined_loss, build_constants
from src.results.results_utils import *


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

######################## LAUNCH COMPUTATIONS ########################

from pathlib import Path

folder = Path("images")
folder.mkdir(parents=True, exist_ok=True)

#Quantities of interest
L_model_names, L_train_mae_p, L_train_mae_q, L_train_mae_v, L_val_mae, L_num_params, L_error_ratio_p, L_error_ratio_q, L_error_ratio_v = evaluate_models(L_model_path, i_network)

#Number of parameters
for i in range(len(L_model_path)) :
    print(f"Number of parameters model {L_model_names[i]}: {L_num_params[i]}")

display_models_train_functions(L_model_path, L_model_names, L_train_mae_p, L_train_mae_q, L_train_mae_v, L_val_mae)

display_models_error_ratio(L_model_path, L_model_names, L_error_ratio_p, L_error_ratio_q, L_error_ratio_v)