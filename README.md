# CS_433_Project_2: Smart-meter data imputation for Swiss LV powergrids using physics-informed GNN

## Project description: 

We aim at imputing electrical grid data. Indeed, smart meter measurements can be incomplete. We develop deep learning architectures in _src/model_ folder, trained with _data_ folder. They leverage spatio-temporal correlations to better impute data. The goal is to impute data knowing only a fraction of the total data. They comprise Graph Neural Network (GNN), a lighter version of Graph Recurrent Imputation Network (GRIN), Gated Recurrent Unit (GRU) and Spatio-Temporal Graph Neural Network (STGNN). Physical losses were also leveraged to reach a physics-informed learner. We used power balance and voltage loss. 

We mainly worked with 90% masked input data. Hence, the goal is to predict the missing 90% using only the available 10% input data. 

Data loading and training are done in a remote cluster to accelerate the processes. The corresponding files are in _pipeline_.

Hyperparameter tuning is done using optuna in train_optuna.py. Once this step is finished, model training with best configuration can be done, using train.py

Finally, models can be compared thematically with results_computation.py. Images are stored in _images_, and can be displayed in notebook_results.ipynb



## Data origin





## Key findings

- Purely spatial GNN and grinlite in kron with physical loss or without kron nore physical loss tend to perform better on 90% masked data. 



## Repo organization

```text
├── data/
│   ├── processed/
│   ├── raw/
│   └── simulation/
│
├── pipeline/
│   ├── 01_download_grids.py                Grids from Zenodo Swiss PDG
│   ├── 02_download_smart_meters.py         Smart meter data from Zenodo record
│   ├── 03_smart_meters_to_grids.py         Assign smart-meter data to grids and run power-flow
│   ├── 04_build_dataset.py                 Output of 03 to dataset
│   └── 05_reconstruct_summary.py           
│
├── src/
│   ├── data/                               Data utils
│   │   ├── dataset_kron_reduction.py
│   │   ├── dataset.py
│   │   ├── kron_reduction.py
│   │   └── setup.py
│   │
│   ├── loss/                               Loss utils
│   │   ├── combined_loss.py
│   │   ├── data_loss.py
│   │   ├── physics_loss.py
│   │   └── regularisation.py
│   │
│   ├── model/                              Models
│   │   ├── build.py
│   │   ├── GNN.py                     
│   │   ├── GRIN_lite.py
│   │   ├── GRU.py
│   │   └── STGNN.py
│   │
│   ├── physics/
│   │
│   ├── results/                            Results utils
│   │   └── results_utils.py
│   │
│   ├── baselines.py                        4 baselines imputation techniques for comparison
│   ├── command_interface.py
│   ├── evaluation.py
│   ├── reporting.py
│   ├── training.py
│   └── config.py
│
├── results_computation.py
├── train_optuna.py
├── train_optuna.slurm
├── train.py
├── train.slurm
├── notebook_results.ipynb
│
├── environment_grids.yml
├── environment_smart_meters.yml
├── requirements_grids.txt
├── requirements_smart_meters.txt
│
└── README.md
```

## Quick start


#### 0-Clone github repository
```python
git clone <repository-url>
cd CS_433_Project_2
```



#### 1-Environments 
- use environment_grids.yml to create grids environment
```python
conda env create -f environment_grids.yml
```

- use environment_smart_meters.yml to create smart_meters environment
```python
conda env create -f environment_smart_meters.yml
```


#### 2-Data loading (1/2)
- activate grids environment
```python
conda activate grids
```

- launch pipeline/01_download_grids.py
```python
cd pipeline
python 01_download_grids.py
```

- activate smart_meters environment
```python
conda activate smart_meters
```

- launch pipeline/02_download_smart_meters.py
```python
cd pipeline
python 02_download_smart_meters.py
```


To accelerate the next step, we setup folder on the cluster. 
The data folder should be defined as a scratch folder (see below). This avoids saturating session memory.



#### 3-Cluster setup
- connect to EPFL VPN

- connect to EPFL cluster
```python
ssh <user>@<cluster>.hpc.epfl.ch
```

- upload current working folder
```python
scp -r "<local path>" <user>@<cluster>.hpc.epfl.ch:<cluster path>
```

- define data as scratch folder
```python
export SCRATCH=<data folder>
```


#### 4-Data loading (2/2)
- in the cluster, launch pipeline/03_smart_meters_to_grids.slurm
```python
cd pipeline
sbatch 03_smart_meters_to_grids.slurm
```

- in the cluster, launch pipeline/04_build_dataset.slurm
```python
cd pipeline
sbatch 04_build_dataset.slurm
```


#### 5-Training
- in local, change train_optuna.py

- upload train_optuna.py in the cluster

- launch train_optuna.slurm in the cluster
```python
cd pipeline
sbatch train_optuna.slurm
```

- in local, change train.py

- upload train.py in the cluster

- launch train.slurm in the cluster
```python
sbatch train.slurm
```


#### 6-Results
- in the cluster, launch results_computation.slurm for custom study by specifying a thematic study path
```python
sbatch results_computation.slurm
```

- download images folder from cluster
```python
scp -r <user>@<cluster>.epfl.ch:<path_to_images> ~/Download
```

- in local, launch notebook_results.ipynb with right study path to display all results



## Librairies

In our project, we used the libraries below. The versions are specified in the .yml files.

- numpy: array manipulation
- pandas: DataFrame manipulation
- remotezip: manipulate .zip files
- jupyter: interactive environment for coding and commenting
- pyarrow: data processing and serialization
- openpyxl: excel files
- requests: interact with web APIs
- numba: JIT compilation to accelerate computations
- matplotlib: displays
- pandapower: power flow generation
- torch: Deep Learning models
- torch_geometric: Graph Neural Network
- wandb: weights and biases display
- optuna: hyperparameter tuning








Implementation of a physics-informed learner for the reconstruction of smart meter data in Swiss LV power grids
## Creating the environments
As the grid data in the given format by can only be read using pandapower version <= 2, two different environments are needed. The environments can be generated using Anaconda and the files environment_grids.yml and environments_smart_meters.yml. The grids environment is activated to run the file pipeline/01_download_grids.py which transforms the grid information from excel to json format while all other files can be run in the smart_meters environment.
## Downloading the data
- Activate the grids environment and run 01_download_grids.py which downloads 50 random lv grids from GITREPO.
- The file creates and writes to the folder data/raw/grids_json.
- Activate the smart_meters environment.
- Run the file 02_download_smart_meters.py which downloads 500 smart meters from GITREPO and writes to the folder data/raw/smart_meters.
- Run file 03_smart_meters_to_grids.py which assigns smart meters to nodes based on the size of loads and runs a pandapower time series to obtain active and reactive power values at the slack note. The slack node is modelled on the lv side of the busbar, losses from transformers are therefore not modelled and an ideal voltage is considered on the lv side of the grid. Results for each grid are written to data/simulation.
- Run the file 04_build_dataset.py which creates one .npz file per grid storing four different arrays to build samples from. The .npz files are written to the folder data/processed.

The file train.py uses the classes GapConfig and ImputationDataset defined in src/data/dataset.py. Have a look at train.py to see how train val and test datasets are created.
