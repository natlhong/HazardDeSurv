# HazardFactorization

This repository contains the simulation code and framework implementation accompanying our submitted paper,
“Structured Treatment Modeling for Deep Survival Analysis via Hazard Factorization.”

## Getting Started

### 1. Create and activate the environment
```bash
conda env create -f environment.yml
conda activate hazard_desurv
```

### 2. Simulation data
The R scripts in `data/Scenario_*/script.R` document how each scenario in the paper was simulated. 

A processed Scenario B data file (`data_0.pkl`) is provided (fold 0 data after KFold splitting and standard scaling) to allow step 3 to be run directly.

### 3. Run the experiment
Run either the script or the notebook (both are equivalent):
```bash
python subgroup.py
```
or open and run `subgroup.ipynb` in Jupyter.
