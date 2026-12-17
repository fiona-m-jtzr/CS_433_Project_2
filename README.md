# CS_433_Project_2: Smart-meter data imputation for Swiss LV power grids using physics-informed GNNs

## Team

Mayeul Besnard, Fiona Jetzer, Sondre Igesund Vestli (EPFL, CS-433 Machine Learning, Project 2)

## Project description

Smart meter measurements are often incomplete: meters are missing, or their measurements have
gaps. We impute the missing active power $P$, reactive power $Q$ and voltage $V$ of smart meters
in Swiss low-voltage (LV) grids, knowing only a fraction of the data. Real smart meter time
series are placed on synthetic Swiss LV grids, and a time-series power flow provides the voltages
and the substation measurement.

The models in `src/model/` leverage spatial (grid topology) and temporal correlations:
- **GNN** [1]: message passing over the grid graph, at every time step independently,
- **GRINLite** [2]: a lighter version of the Graph Recurrent Imputation Network (GRIN),
- **STGNN** [3]: Spatio-Temporal Graph Neural Network (temporal convolutions + graph convolutions),
- **GRU** [4]: Gated Recurrent Unit, a purely temporal reference without the graph.

The graph is either the physical grid (all buses and cables) or its Kron reduction (meters and
substation only). Optionally, physics-informed losses are added: power balance at the substation
and the voltage drop along the lines.

We mainly worked with 90 % of the meter values hidden, in two settings:
- **block gaps**: every meter misses 90 % of each day as one contiguous block,
- **meter gaps**: 90 % of the meters are missing entirely; the remaining 10 % are fully visible.

The models are compared with four baselines that need no training (`src/baselines.py`): the
meter's own window mean, the typical weekly profile, the substation measurement split among the
hidden meters, and feature propagation of the voltage over the graph.

## Remark

We initially worked on a foundation model for data imputation independently from the grid. However, computation, data and time limitations led us to focus on single grids. The repo was therefore designed for foundation models, but the results were obtained for single topologies. The option `--single_grid` in `train.py` and `train_optuna.py` switches from foundation model to single grid. 


## Data origin

| Source | Content | Licence |
|---|---|---|
| Oneto, A. E., Tettamanti, F., Gjorgiev, B., & Sansavini, G. (2025). *Synthetic low- and medium-voltage grids for Switzerland*  ([Zenodo 15167589](https://zenodo.org/records/15167589)) | synthetic Swiss LV grids (pandapower) | CC BY 4.0 |
| Kaiser, K., Kreft, M., González Vayá, M., & Hug, G. (2026). *Dataset on residential electricity load profiles in Switzerland* ([Zenodo 21398769](https://doi.org/10.5281/zenodo.21398769)) | 15-min smart meter data of EKZ (canton of Zurich), 2023--2024 | CC BY 4.0 |

The data is downloaded by the pipeline and is not part of this repository.

How the data is prepared (`pipeline/`):
1. `01_download_grids.py`: 50 randomly chosen LV grids, converted from Excel to JSON.
2. `02_download_smart_meters.py`: 1000 smart meters (apartments and single-family houses, no PV injection).
3. `03_smart_meters_to_grids.py`:
   - keeps meters with at least 99 % valid data and interpolates gaps of up to 1 h; the remaining gaps are marked and never used as prediction targets,
   - splits grids (70/15/15 %) (for foundation models only) and meters (40/30/30 %) into train/validation/test (`splits.json`),
   - draws meters at random from the grid's split and assigns them to its loads by size (largest meter to largest load),
   - runs a pandapower time-series power flow for the voltages and the substation $P$, $Q$.
4. `04_build_dataset.py`: one graph per grid (`.npz`), with the substation $P$, $Q$ and calendar features as inputs and $P$, $Q$, $V$ of every meter as targets.

Periods: training 2023, validation January--June 2024, test July--December 2024.

We use seed 4 for training, validation and test hidden values. 

$P$ and $Q$ are drawn from *Dataset on residential electricity load profiles in Switzerland*, and $V$ is computed with a pandapower power flow. 

## Key findings

Results were compared with test MAE for $P$, $Q$ and $V$. 
On three grids (Alps-Urban 1509-4, Midlands-Periurban 5749-3, Midlands-Urban 4082-7) with 90 %
of the values hidden:
- The best model beats the best baseline for $P$, $Q$ and $V$ on every grid, in both gap settings.
- With **block gaps**, GRINLite is the best model on all three grids.
- With **meter gaps**, the GNN (Kron graph, with physics loss) is best on two grids and GRINLite (physical graph, without physics loss) on the third.
- Neither the graph type nor the physics loss is better in every setting.

## Repo organization

```text
├── data/                                   (created by the pipeline, not in the repo)
│   ├── raw/                                Downloaded grids and smart meters
│   ├── simulation/                         Output of step 3 (power flow)
│   └── processed/                          one .npz per grid from step 4 + splits.json (training data) from step 3
│
├── runs/                                   Optuna and final trained models
│
├── exploration/                            Data exploration (not needed for training)
│   ├── figures/                            Figures from data analysis
│   ├── data_exploration.py                 Data analysis file: consumption in time and space, nodal relationship, etc.
│   └── split_stats.py                      Computes statistics per data split and grid
│
├── pipeline/
│   ├── 01_download_grids.py                Grids from Zenodo (Swiss PDGs)            [grids env]
│   ├── 02_download_smart_meters.py         Smart meter data from Zenodo              [smart_meters env]
│   ├── 03_smart_meters_to_grids.py         Assign smart meters to grids, run the power flow
│   ├── 04_build_dataset.py                 Output of 03 to training data (.npz)
│   └── 05_reconstruct_summary.py           (optional) rebuild the summary of step 3
│
├── src/
│   ├── data/                               Datasets and gaps
│   │   ├── dataset.py                      Physical graph, gap configuration
│   │   ├── dataset_kron_reduction.py       Kron-reduced graph
│   │   ├── kron_reduction.py
│   │   └── setup.py                        Grid splits and dataset construction
│   ├── loss/                               Losses
│   │   ├── combined_loss.py
│   │   ├── data_loss.py                    MAE / MSE on hidden values
│   │   ├── physics_loss.py                 Power balance and voltage drop
│   │   └── regularisation.py
│   ├── model/                              Models
│   │   ├── build.py                        Chooses the model from the settings
│   │   ├── GNN.py
│   │   ├── GRIN_lite.py                    GRINLite
│   │   ├── GRU.py
│   │   └── STGNN.py
│   ├── results/
│   │   └── results_utils.py                Test-set evaluation of trained runs, boxplots
│   ├── baselines.py                        4 baseline imputation techniques for comparison
│   ├── command_interface.py                Command-line options from the settings
│   ├── evaluation.py
│   ├── reporting.py                        Training curves
│   └── training.py                         One training epoch
│
├── config.py                               Data paths (environment variables) and SEED
├── train.py                                Train one model
├── train.slurm                             train.py as a SLURM job (Kuma)
├── train_optuna.py                         Hyperparameter search with Optuna
├── train_optuna.slurm                      train_optuna.py as a SLURM job (Kuma)
├── results_overview.py                     Test MAE of all runs per grid and gap setting
├── results_distribution.py                 Boxplots: best configuration per model vs best baseline
├── notebook_results.ipynb                  Displays the images
│
├── environment_grids.yml
├── environment_smart_meters.yml
├── requirements_grids.txt
├── requirements_smart_meters.txt
│
└── README.md
```

## Quick start

#### 0 - Clone the repository
```bash
git clone https://github.com/fiona-m-jtzr/CS_433_Project_2.git
cd CS_433_Project_2
```

#### 1 - Environments
Reading the original grid files requires pandapower < 3, while the rest of the code uses
pandapower 3, hence two environments:
```bash
conda env create -f environment_grids.yml          # only for pipeline/01_download_grids.py
conda env create -f environment_smart_meters.yml   # everything else
```
On a cluster, the same packages can be installed with pip from `requirements_smart_meters.txt`.

#### 2 - Data
All commands are run from the repository root.
```bash
conda activate grids
python pipeline/01_download_grids.py          # -> data/raw/grids/
conda activate smart_meters
python pipeline/02_download_smart_meters.py   # -> data/raw/smart_meters/
python pipeline/03_smart_meters_to_grids.py   # -> data/simulation/   (power flow, takes a while)
python pipeline/04_build_dataset.py           # -> data/processed/
```
The folders can be moved, e.g. to a scratch disk on a cluster, by setting the environment
variables read by `config.py`: `GRID_JSON_DIR`, `METER_DIR`, `SIM_DIR`, `PRO_DIR` (processed data)
and `RUNS_DIR` (training runs).

#### 3 - Hyperparameter search
All settings are command-line options (`python train_optuna.py --help`); the search ranges per
model are in `RANGES` in `train_optuna.py`. Example: GNN on the Kron graph, one grid, 90 % of the
meters hidden, without physics loss:
```bash
python train_optuna.py --model gnn --graph kron --physics False --data_loss mae \
    --single_grid Alps-Urban__1509-4_0_3_grid \
    --whole_prob 0.9 --point_rate 0 --block_prob 0 --block_min 0 --block_max 0 \
    --name my-study --study_name my-study --storage sqlite:///runs/optuna_my-study.db
```
Gap settings used in the report:
- block gaps: `--whole_prob 0 --point_rate 0 --block_prob 1 --block_min 86 --block_max 87`
- meter gaps: `--whole_prob 0.9 --point_rate 0 --block_prob 0 --block_min 0 --block_max 0`

A finished study writes `best_config.json` and `best_command.txt` (the `train.py` command of
its best trial) to `runs/<date>_<name>/`.

#### 4 - Training
```bash
python train.py $(sed 's/^python train.py //' runs/<study folder>/best_command.txt) \
    --epochs 100 --seed 4 --name my-final-run
```
Every run writes `config.json`, `stats.npz`, `model.pt` (best validation epoch), `metrics.csv`,
`curves.png` and `test.json` (test MAE of the model and of the baselines) to
`runs/<date>_<name>/`, and logs to Weights & Biases (`--wandb_mode offline` to disable the
upload). Provide the W&B API key once with `wandb login`, or through the `WANDB_API_KEY` environment variable. Validation and test gaps are fixed (drawn with `config.SEED`), so all runs are
evaluated on the same hidden values; `--seed` only changes the training.

#### 5 - Results
```bash
python results_overview.py runs --match final-                          # images/overview/
RUNS_DIR=runs python results_distribution.py                             # images/best/
```
`results_distribution.py` evaluates the trained models again (data and models needed);
the other one reads the files of the run folders.

## Running on the EPFL clusters

**Kuma (SLURM).** Connect to the EPFL VPN, then `ssh <user>@kuma.hpc.epfl.ch`. Clone the
repository, create a virtual environment with `requirements_smart_meters.txt`, copy the data
to scratch, and adjust the paths at the top of `train.slurm` and `train_optuna.slurm`.
Options are passed through to the Python script:
```bash
mkdir -p logs
sbatch train_optuna.slurm --model gnn --graph kron --name my-study --study_name my-study \
    --storage sqlite:////scratch/$USER/runs/optuna_my-study.db
sbatch train.slurm --model gnn --graph kron --name my-run
```
Logs are written to `logs/`.

**RCP (Run:ai).** Jobs run in the image `nvcr.io/nvidia/pytorch:24.07-py3` on the V100 node
pool, with the repository, a virtual environment and the data on the course scratch volume.
Example:
```bash
runai submit <job-name> --image nvcr.io/nvidia/pytorch:24.07-py3 \
    --existing-pvc claimname=<scratch claim>,path=/scratch -g 1 --node-pools v100 \
    -- bash -c "cd <repo> && source <venv>/bin/activate && python train_optuna.py --workers 0 ..."
```
Use `--workers 0` on RCP: the containers' shared memory is too small for DataLoader workers.

## Libraries

- numpy: array manipulation
- pandas: DataFrame manipulation
- remotezip: reading single files from remote .zip archives
- jupyter: interactive environment for coding and commenting
- pyarrow: data processing and serialization (parquet)
- openpyxl: Excel files
- requests: interaction with web APIs
- numba: JIT compilation (used by pandapower)
- matplotlib: plots
- pandapower: power flow simulation
- torch: deep learning models
- torch_geometric: graph neural networks
- wandb: experiment tracking (Weights & Biases)
- optuna: hyperparameter tuning

Versions are referenced in `environment_grids.yml` and `environment_smart_meters.yml`

## References

[1] F. Scarselli, M. Gori, A. C. Tsoi, M. Hagenbuchner, G. Monfardini (2008). *The graph neural
    network model*. IEEE Transactions on Neural Networks, 20(1), 61–80.
    J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals, G. E. Dahl (2020). *Message passing
    neural networks*. In Machine Learning Meets Quantum Physics, Springer, 199–214.

[2] A. Cini, I. Marisca, C. Alippi (2021). *Filling the Gaps: Multivariate Time Series
    Imputation by Graph Neural Networks*. arXiv:2108.00298 (published at ICLR 2022).

[3] S. R. Kuppannagari, Y. Fu, C. M. Chueng, V. K. Prasanna (2021). *Spatio-Temporal Missing Data
    Imputation for Smart Power Grids*. Proceedings of the Twelfth ACM International Conference on
    Future Energy Systems (e-Energy '21), 458–465. https://doi.org/10.1145/3447555.3466586

[4] K. Cho, B. van Merriënboer, Ç. Gülçehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio
    (2014). *Learning phrase representations using RNN encoder–decoder for statistical machine
    translation*. EMNLP 2014, 1724–1734.
    J. Chung, C. Gulcehre, K. Cho, Y. Bengio (2014). *Empirical evaluation of gated recurrent
    neural networks on sequence modeling*. arXiv:1412.3555.