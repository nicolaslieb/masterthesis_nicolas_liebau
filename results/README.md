# Results Directory Structure

## Overview
This directory contains all experimental results organized by learning paradigm.

## Directory Structure

```
results/
├── baseline/           # Local and centralized baseline results
│   ├── per_node_*.csv         # Local baseline (each node trains independently)
│   └── centralised_*.csv      # Centralized baseline (all data pooled)
│
├── federated/          # Federated learning results
│   └── federated_*.csv        # Federated learning experiments
│
├── gossip/             # Gossip learning results
│   └── gossip_*.csv           # Gossip learning experiments
│
└── comparison/         # Cross-paradigm comparisons
    ├── all_approaches_*.csv   # Comparison across all paradigms
    └── *.png                   # Visualization outputs
```

## File Naming Convention

### Baseline Results
- `per_node_[task]_results.csv` - Local baseline results for each task
- `centralised_[task]_results.csv` - Centralized baseline results
- `centralised_[task]_per_node_results.csv` - Centralized model evaluated per node

### Federated Results
- `federated_[task]_results.csv` - Global federated model performance
- `federated_[task]_per_node_results.csv` - Per-node evaluation

### Gossip Results
- `gossip_[task]_results.csv` - Global gossip model performance
- `gossip_[task]_per_node_results.csv` - Per-node evaluation

### Tasks
- `eta` - Estimated Time of Arrival prediction
- `cost_per_teu_km` - Cost per TEU-km prediction
- `asset_utilization` - Asset utilization prediction

## Key Metrics
All result files contain:
- **R² Score**: Coefficient of determination (higher is better, max 1.0)
- **MAE**: Mean Absolute Error (lower is better)
- **RMSE**: Root Mean Square Error (lower is better)

## Running Experiments
To generate fresh results:
```bash
# Run all experiments
bash run_all_experiments.sh

# Run comparison analysis
bash run_comparison.sh
```

## Notes
- Results are overwritten when experiments are re-run
- Each paradigm stores results independently
- Comparison results are generated after all experiments complete