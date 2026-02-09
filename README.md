# DeterministicInterpolationBenchmark
Benchmarking for deterministic spatial interpolation methods

## Methods Implemented

### Deterministic / Analytical Methods

- Linear interpolation  
- Cubic interpolation  
- Chebyshev polynomial interpolation (implemented by authors) 
- Bézier surface interpolation (implemented by authors) 
- B-spline interpolation  
- Radial Basis Function (RBF)  
- Local Polynomial Interpolation (LPI) (implemented by authors)  
- Multivariate Adaptive Regression Splines (MARS)  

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

## Project Structure

```text
spatialinterpbench/
│
├── src/
│   └── core/
│       ├── deterministic.py
│       ├── idw.py
│       └── kriging.py
│
├── Monte_Carlo_from_R/
│   ├── rho0.0/
│   ├── rho0.1/
│   └── ...
│
├── real_data/
│   ├── Perth.geojson
│   └── results/
│
├── scripts/
│   ├── simulation_test.py
│   └── real_case_test.py
│
└── README.md


