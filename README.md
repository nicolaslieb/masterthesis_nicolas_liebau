# Federated and Gossip Learning for Multimodal Container Transportation

A comprehensive experimental evaluation of privacy-preserving distributed learning paradigms for multimodal logistics optimization in Portuguese transportation networks.

## Project Overview

This research, conducted as part of Project NEXUS, explores the fundamental trade-off between privacy preservation and predictive performance in distributed learning for logistics optimization. Through systematic experimentation with synthetic data representing six heterogeneous Portuguese logistics nodes (6,300 samples), we demonstrate that privacy-preserving approaches retain 92% of centralized performance while maintaining complete data sovereignty.

## Research Motivation

The digital transformation of logistics generates vast amounts of sensitive operational data across distributed networks. Portuguese logistics companies require collaborative machine learning to optimize multimodal transportation but face stringent GDPR requirements and competitive concerns preventing data sharing. This research investigates whether Federated Learning (FL) and Gossip Learning (GL) can enable collaborative intelligence without compromising data privacy.

## Key Research Findings

Our synthetic data experiments reveal several critical insights:

1. **Quantified Privacy Cost**: Privacy-preserving approaches incur only 7-9% performance penalty (Lprivacy ≈ 0.08 · Π)
2. **Architecture Dominance**: Model selection (Ridge/SGD/NN) has greater impact (293× efficiency variation) than paradigm choice (0.2% difference)
3. **Convergence Efficiency**: Gossip learning converges 6× faster than federated learning on average
4. **Communication Trade-offs**: Ridge regression achieves 0.878 R²/MB efficiency vs 0.003 for neural networks
5. **Task Sensitivity**: Linear tasks show minimal privacy penalty (2-4%), non-linear tasks incur higher costs (up to 14%)

## Learning Paradigms Evaluated

### Local Learning (Perfect Privacy)
- **Privacy Level**: 1.0 (complete isolation)
- **Average R²**: 0.601
- **Use Case**: Nodes with sufficient local data (1,200+ samples)

### Centralized Learning (No Privacy)
- **Privacy Level**: 0.0 (full data sharing)
- **Average R²**: 0.645
- **Use Case**: Theoretical upper bound, not viable for competitive environments

### Federated Learning (High Privacy)
- **Privacy Level**: 0.8
- **Average R²**: 0.595 (92.2% retention)
- **Convergence**: 10-549 rounds depending on model
- **Communication**: 0.48-519.61 MB

### Gossip Learning (Very High Privacy)
- **Privacy Level**: 0.9
- **Average R²**: 0.594 (92.1% retention)
- **Convergence**: 1-86 rounds (6× faster)
- **Communication**: 1.33-322.35 MB

## Prediction Tasks

### Estimated Time of Arrival (ETA)
- **Best Performance**: Neural Network (R² = 0.562 centralized)
- **Privacy Cost**: 8.9% reduction with federated learning
- **Dominant Feature**: distance_km (SHAP = 2.86-4.31)

### Cost per TEU-km
- **Best Performance**: Neural Network (R² = 0.734 centralized)
- **Privacy Cost**: 16.7% reduction (highest among tasks)
- **Key Features**: Weight metrics in gossip, seasonal factors in federated

### Asset Utilization
- **Best Performance**: Ridge (R² = 0.737 centralized)
- **Privacy Cost**: 2.5% reduction (minimal impact)
- **Dominant Feature**: route_type_road (SHAP = 39.31-39.58)

## Portuguese Logistics Network

The synthetic dataset models six strategic Portuguese logistics nodes:

| Node | Location | Specialization | Samples | Temporal Window |
|------|----------|---------------|---------|-----------------|
| NODE_000 | Porto de Sines | Maritime | 1,000 | Morning (6am-12pm) |
| NODE_001 | Lisboa | Rail | 1,200 | Afternoon (12pm-6pm) |
| NODE_002 | Porto | Road | 900 | Evening (6pm-12am) |
| NODE_003 | Porto de Lisboa | Intermodal | 1,100 | Night (12am-6am) |
| NODE_004 | Coimbra | Road | 1,300 | Morning (6am-12pm) |
| NODE_005 | Porto de Leixões | Maritime | 800 | Afternoon (12pm-6pm) |

**Data Characteristics**:
- Imbalance ratio: 1.625 (1,300/800 samples)
- Route coverage: 25% per node
- Sensor quality: 65-75% accuracy
- Temporal span: 3 years (1,095 days)
- Features: 96-136 dimensions after engineering

## Implementation Architecture

### Core Components

```
federated/
├── core/
│   ├── server.py                # FedAvg implementation
│   ├── aggregators.py           # Weighted averaging, sufficient statistics
│   └── convergence.py           # Early stopping (patience=50)
│
gossip/
├── core/
│   ├── topology.py              # k-regular (k=4), ring, small-world
│   ├── network.py              # Peer-to-peer communication
│   └── node.py                 # Momentum-based consensus (α=0.0)
│
shared/
├── privacy_preprocessor.py     # Privacy-preserving feature engineering
├── temporal_split.py           # 80/20 chronological splitting
└── metrics.py                  # R², MAE, RMSE calculation
```

### Model Configurations

**Ridge Regression**:
- Single-round convergence via sufficient statistics
- Communication: 0.48-4.88 MB
- Efficiency: 0.878 R²/MB

**SGD Regressor**:
- Incremental learning with warm_start=True
- Convergence: 17-316 rounds
- Communication: 0.48-3.70 MB

**Neural Network**:
- Architecture: 100-unit hidden layer with ReLU
- Convergence: 31-549 rounds
- Communication: 97.5-519.6 MB

## Installation and Setup

### Prerequisites

- Python 3.8+
- 4GB RAM for full experiments
- 2GB disk space for results

### Environment Setup

```bash
# Create virtual environment
python3 -m venv ~/.virtualenvs/thesis_fl_gl
source ~/.virtualenvs/thesis_fl_gl/bin/activate

# Install dependencies
pip install -r requirements.txt

# Core packages
pip install pandas==1.5.3 numpy==1.24.3 scikit-learn==1.3.0
pip install matplotlib==3.7.1 seaborn==0.12.2 networkx==3.1
pip install shap==0.42.1  # For feature importance analysis
```

### Data Generation

```bash
# Generate synthetic Portuguese logistics data
python3 data/data_generation/data_generator.py

# Verify generation (should show 6,300 total samples)
python3 -c "import pandas as pd; print(pd.read_csv('data/cleaned_data.csv').shape)"

# Do data preprocessing
python3 data/data_preprocessing/data_quality_preprocessing.py
```

## Running Experiments

### Quick Start (Validation Run)

```bash
# Test pipeline with reduced iterations
bash run_all_experiments.sh --quick --max-rounds 10
```

### Full Research Experiments

```bash
# Complete experimental suite (1000 rounds, early stopping)
bash run_all_experiments.sh

# Results will be saved to:
# - results/federated/*_results.csv
# - results/gossip/*_results.csv
# - results/baseline/*_results.csv
```

### Reproducing Thesis Results

```bash
# Federated learning (as used in thesis)
python3 federated/main.py --task all --n-nodes 6 --max-rounds 1000 \
    --local-epochs 1 --no-personalized --no-early-stopping --patience 50

# Gossip learning (as used in thesis)
python3 gossip/main.py --task all --max-rounds 1000 --local-epochs 1 \
    --topology k_regular --k-neighbors 4 --momentum 0.0 --patience 50 \
    --personalized --no-early-stopping
```

### Individual Task Experiments

```bash
# ETA Prediction
python3 federated/main.py --task eta --max-rounds 1000
python3 gossip/main.py --task eta --max-rounds 1000

# Cost per TEU-km
python3 federated/main.py --task cost_per_teu_km --max-rounds 1000
python3 gossip/main.py --task cost_per_teu_km --max-rounds 1000

# Asset Utilization
python3 federated/main.py --task asset_utilization --max-rounds 1000
python3 gossip/main.py --task asset_utilization --max-rounds 1000
```

### Hyperparameter Tuning

```bash
# Run comprehensive hyperparameter tuning with shell script
bash run_hyperparameter_tuning.sh

# Or run individual tuning experiments directly:

# Federated learning tuning (6 configurations)
python3 hyperparameter_tuning/federated_extended_tuning.py

# Gossip learning tuning (24 configurations)
python3 hyperparameter_tuning/gossip_extended_tuning.py

# Quick test with minimal configurations
bash run_hyperparameter_tuning.sh --quick
```

## Performance Benchmarks

### Expected Performance Ranges (Synthetic Data)

| Paradigm | ETA R² | Cost R² | Utilization R² | Privacy | Comm. (MB) |
|----------|--------|---------|----------------|---------|------------|
| Centralized | 0.534-0.562 | 0.617-0.734 | 0.733-0.737 | None | N/A |
| Federated | 0.503-0.546 | 0.396-0.686 | 0.690-0.724 | High | 0.48-519.61 |
| Gossip | 0.405-0.514 | 0.531-0.650 | 0.688-0.724 | Very High | 1.33-322.35 |
| Local | 0.457-0.516 | 0.554-0.629 | 0.697-0.719 | Complete | 0 |

### Convergence Characteristics

| Model | Federated (rounds) | Gossip (rounds) | Speedup |
|-------|-------------------|-----------------|---------|
| Ridge | 10.0 | 4.7 | 2.1× |
| SGD | 163.7 | 25.7 | 6.4× |
| Neural Network | 320.3 | 47.7 | 6.7× |

### Node-Specific Performance

Best paradigm by node (average R² across all tasks):
- **NODE_000**: Gossip (0.648)
- **NODE_001**: Local (0.560)
- **NODE_002**: Gossip (0.565)
- **NODE_003**: Federated (0.667)
- **NODE_004**: Gossip (0.560)
- **NODE_005**: Gossip (0.631)

## Visualization and Analysis

### Generate Paper Figures

```bash
# SHAP feature importance analysis for federated and gossip
python3 visualization/shap_analysis_federated_gossip.py

# Performance comparison plots
python3 visualization/compare_all_approaches.py
python3 visualization/federated_gossip_time_comparison.py
python3 visualization/performance_summary_table.py
python3 visualization/convergence_comparison_federated_gossip.py

# Communication and time comparisons
python3 visualization/visualize_communication_time_comparison.py

# Winner tables for performance comparison
python3 visualization/create_winner_tables.py
```

### Results Interpretation

All experiments use temporal validation (80% training, 20% testing) to ensure realistic assessment. Random validation overestimates performance by 20-35% in time-series logistics data.

## Key Contributions

1. **Quantified Privacy-Performance Trade-off**: Demonstrated 7-9% performance cost for complete privacy preservation
2. **Single-Round Ridge Convergence**: Proved exact federated aggregation through sufficient statistics
3. **Communication Efficiency Analysis**: Characterized 3 orders of magnitude variation (0.48-519.6 MB)
4. **Heterogeneity Management**: Handled 1.625 imbalance ratio with weighted aggregation
5. **Temporal Validation Framework**: Established proper evaluation for time-series logistics data

## Mathematical Foundations

### Federated Averaging (FedAvg)

The global objective function:
```
F(w) = Σ(k=1 to K) pk * Fk(w)
```
where pk = nk/N is the relative weight of client k.

### Gossip Learning Consensus

Node update rule:
```
w(t+1)_k = α · w(t)_k + (1-α) · aggregate({w(t)_j | j ∈ Nk})
```
where α is the momentum parameter (optimal: 0.0 in our experiments).

### Privacy-Performance Trade-off

Empirically observed relationship:
```
Lprivacy(Π) ≈ 0.08 · Π
```
where Π ∈ [0,1] represents privacy level.

## Limitations and Future Work

### Current Limitations
- **Synthetic Data**: All findings based on simulated scenarios
- **Network Scale**: 6 nodes may not capture larger network dynamics
- **Static Environment**: No concept drift handling
- **Simplified Interactions**: Linear combinations may not capture all real-world complexity

### Future Research Directions
1. **Immediate (3-6 months)**:
   - Real-world validation with 2-3 Portuguese logistics companies
   - Implement advanced optimizers for faster convergence
   - Add Byzantine-robust aggregation mechanisms

2. **Medium-term (6-12 months)**:
   - Scale to 50+ nodes through simulation
   - Develop logistics-specific FL algorithms
   - Integrate differential privacy (ε=1.0, δ=10^-5)

3. **Long-term (1-3 years)**:
   - Establish industry consortium for standards
   - Enable cross-border European collaboration
   - Integrate with 5G and edge computing infrastructure

## Project Structure

```
masterthesis_Nicolas_Liebau/
├── data/
│   ├── data_generation/         # Synthetic data generator
│   └── cleaned_data.csv         # Preprocessed dataset
├── baseline/
│   ├── per_node_*.py           # Local learning implementations
│   └── centralised_*.py        # Centralized baselines
├── federated/
│   ├── main.py                 # FL entry point
│   ├── core/                   # FL algorithms
│   └── experiments/            # Experiment runners
├── gossip/
│   ├── main.py                 # Gossip entry point
│   ├── core/                   # Gossip protocols
│   └── experiments/            # Distributed training
├── visualization/
│   ├── shap_analysis_federated_gossip.py  # Feature importance
│   ├── compare_all_approaches.py          # Cross-paradigm comparison
│   ├── convergence_comparison_*.py        # Convergence analysis
│   ├── create_winner_tables.py            # Performance rankings
│   └── *_time_comparison.py               # Time and communication analysis
├── hyperparameter_tuning/
│   ├── federated_extended_tuning.py       # FL grid search (6 configs)
│   └── gossip_extended_tuning.py          # Gossip grid search (24 configs)
└── results/
    ├── federated/              # FL results
    ├── gossip/                 # Gossip results
    └── baseline/               # Baseline results
```

## Citation

```bibtex
@mastersthesis{liebau2025federated,
  title={Federated and Gossip Learning Applied to Multimodal Container Transportation},
  author={Liebau, Nicolas},
  year={2025},
  school={Kiel University of Applied Sciences},
  type={Master's Thesis},
  note={In cooperation with Project NEXUS, University of Aveiro}
}
```

## Supervisors

- **First Examiner**: Prof. Dr. Stephan Doerfel (Kiel University of Applied Sciences)
- **Second Examiner**: Prof. Dr. Eugenio Rocha (University of Aveiro)

## Acknowledgments

This research was conducted as part of the MADS (Master of Applied Data Science) program at Kiel University of Applied Sciences in cooperation with Project NEXUS at the University of Aveiro, Portugal. The synthetic data framework enabled privacy-preserving experimentation while maintaining realistic operational characteristics of Portuguese logistics networks.

## License

MIT License - See LICENSE file for details.

## Contact

**Nicolas Liebau**  
Student Number: 944127  
Email: nicolas.liebau@student.fh-kiel.de  
Institution: Kiel University of Applied Sciences  
Program: Master of Applied Data Science (MADS)  

For questions, collaboration opportunities, or access to the full thesis document, please open an issue on the repository or contact via email.