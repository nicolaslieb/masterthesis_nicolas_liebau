#!/bin/bash
# Master experiment orchestration for privacy-preserving ML comparison

echo "================================================================"
echo "           PRIVACY-PRESERVING ML EXPERIMENT SUITE"
echo "                 Full Paradigm Comparison"
echo "================================================================"
echo ""

# Check for thesis environment - critical for reproducibility
if [ -f ~/.virtualenvs/THESIS/bin/activate ]; then
    echo "Found thesis environment, activating..."
    source ~/.virtualenvs/THESIS/bin/activate
fi

# Navigate to project root (script location as anchor)
cd "$(dirname "$0")"

# Parse experiment configuration
SKIP_BASELINES=""
MAX_ROUNDS=1000

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-baselines)
            SKIP_BASELINES="--skip-baselines"
            shift
            ;;
        --max-rounds)
            MAX_ROUNDS="$2"
            shift 2
            ;;
        --quick)
            MAX_ROUNDS=5
            echo "Running in quick validation mode (5 rounds only)"
            shift
            ;;
        *)
            echo "Unrecognized flag: $1"
            echo "Usage: $0 [--skip-baselines] [--max-rounds N] [--quick]"
            exit 1
            ;;
    esac
done

# Execute main experiment pipeline
python3 run_all_experiments.py $SKIP_BASELINES --max-rounds $MAX_ROUNDS

echo ""
echo "================================================================"
echo "Experiment pipeline completed successfully"
echo "================================================================"