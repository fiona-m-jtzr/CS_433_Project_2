# CS_433_Project_2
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
