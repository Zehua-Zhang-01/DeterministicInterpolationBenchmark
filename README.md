# DeterministicInterpolationBench

**Revisiting deterministic spatial interpolation methods: A review and benchmarking for surface reconstruction**

**Authors:**
Zehua Zhang $^a$ , Xuankai Ma $^b$ $^*$, Wenbo Lv $^c$, Wenbin Zhang $^d$, Frank Osei $^e$, Alfred Stein $^e$

$^a$ City Futures Research Centre, University of New South Wales (UNSW), Sydney, Australia 

$^b$ Urumqi Urban Institute of Geotechnical Investigation Surveying and Mapping, Urumqi, China

$^c$ Urban Governance and Design Thrust, Society Hub, The Hong Kong University of Science and Technology(Guangzhou), Guangzhou, China

$^d$ WorldPop, School of Geography and Environmental Science, University of Southampton, Southampton, United Kingdom

$^e$ Faculty of Geo-Information Science and Earth Observation (ITC), University of Twente, Enschede, The Netherlands


$^*$ Corresponding author: Xuankai Ma (maxuankai20@mails.ucas.ac.cn), ORCiD: 0000-0003-4248-8457 

 Contact of the first author: Zehua Zhang (zehua.zhang2@unsw.edu.au), ORCiD: 0000-0003-3462-4025

This repository contains the source code and experimental framework for the paper *"Revisiting deterministic spatial interpolation methods: A review and benchmarking for surface reconstruction"*. It evaluates 10 interpolation algorithms using both Monte Carlo simulations (varying spatial autocorrelation) and real-world geospatial datasets.

## Methods

- **Traditional**: Kriging (Ordinary), IDW
- **Global modelling**: RBF
- **Local or adaptive fitting**: LPI, MARS
- **Grid-based**: Linear, Cubic (tested with LinearNDInterpolator and CloughTocher2DInterpolator for irregular sampling)
- **Curved surface**: Chebyshev, Bezier, B-spline


### Baseline Methods

- Inverse Distance Weighting (IDW)  
- Ordinary Kriging (implemented via PyKrige)

### Monte Carlo Simulation

- Synthetic spatial fields generated from a spatial autoregressive process  
- Regular 10 × 10 grid with queen contiguity  
- Spatial dependence parameter ρ ∈ [0.0, 0.9]  
- 1,000 Monte Carlo repetitions per ρ value  
- Fixed train–test split (default: 70% training)  

Evaluation metrics include:

- Root Mean Squared Error (RMSE) 
- Computational time  
- Stability across random seeds  

### Real-World Case Study

- Environmental variables (e.g. NO₂)  
- Administrative spatial units (SA2 level)  
- Mask-based spatial sampling strategy  
- Projection-aware processing (EPSG:7850)

## Installation

Requires Python 3.12 (recommended).

```bash
git clone https://github.com/Zehua-Zhang-01/DeterministicInterpolationBenchmark
cd experiments4ENIM
pip install -e .
```

## Usage Modes

This project offers two modes of operation to suit different needs:

### 1. Easy Mode (Automated)
Located in `easy_mode/`, the `run.sh` script acts as an intelligent agent to simplify reproduction. It automatically detects your environment, manages dependencies, and guides you through the process.

**How to run:**
```bash
cd easy_mode
./run.sh
```

**Features:**
- **Auto-Detection**: Finds compatible Python environments.
- **Interactive Menu**: Guided execution for simulations and real data analysis.
- **Command Line Arguments**:
  ```bash
  # Quick test to verify installation
  ./run.sh quick
  
  # Run full simulation benchmark
  ./run.sh full
  
  # Run real data case study
  ./run.sh real-data ../real_data/Perth.geojson NO2_2024
  ```

### 2. Step-by-Step Mode (Manual)
Located in `step_by_step_mode/`, this directory contains individual scripts for users who want granular control over each step of the experiment.

- **`simulation test.py`**: Runs the benchmark on simulated Monte Carlo datasets.
- **`real case test.py`**: Performs cross-validation on real-world datasets (e.g., Perth NO2).
- **`data_generation.R`**: (Optional) R script for generating specific spatial datasets.

**Example Usage:**
```bash
cd step_by_step_mode
python "simulation test.py"
python "real case test.py"
```

## Project Structure

```plaintext
experiments4ENIM/
├── easy_mode/                  # Automated runner (run.sh)
├── step_by_step_mode/          # Individual scripts for manual execution
│   ├── data_generation.R       # R script for Monte Carlo data generation
│   ├── real case test.py       # Benchmark script for real-world datasets
│   └── simulation test.py      # Benchmark script for simulated datasets
├── real_data/                  # Real-world datasets (e.g., Perth.geojson)
├── simulation_results/         # Output for simulation benchmarks
├── real_case_results/          # Output for real-world case studies
├── monte_carlo_data/           # Generated Monte Carlo datasets
├── fig/                        # Generated figures
├── report/                     # Generated reports
├── src/spatialinterpbench/     # Main package source code
│   ├── analysis/               # Statistical analysis
│   ├── benchmarking/           # Batch execution engines
│   ├── config/                 # Central configuration
│   ├── data/                   # Data generation & I/O
│   ├── experiments/            # Experiment workflows
│   ├── interpolation/          # Core implementations of methods
│   ├── metrics/                # Error metrics (RMSE, Time, etc.)
│   ├── visualization/          # Plotting tools
│   └── utils.py                # Helpers
├── pyproject.toml              # Project metadata and dependencies
└── README.md                   # Project documentation
```

## Citation

```bibtex
@article{Zhang2026Revisiting,
  title={Revisiting deterministic spatial interpolation methods: A review and benchmarking for surface reconstruction},
  author={Zhang, Zehua and Ma, Xuankai and Lv, Wenbo and Zhang, Wenbin and Osei, Frank and Stein, Alfred},
  journal={To be submitted},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
