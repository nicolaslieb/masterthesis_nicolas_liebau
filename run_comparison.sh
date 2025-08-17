#!/bin/bash
# Cross-paradigm comparison and visualization generator

echo "=================================================="
echo "     Privacy-Performance Trade-off Analysis"
echo "=================================================="
echo ""

# Ensure we're in the correct directory
cd "$(dirname "$0")"

# Process visualization options
if [[ "$1" == "--enhanced" ]]; then
    echo "Generating full visualization suite..."
    python comprehensive_visualization_suite.py
elif [[ "$1" == "--visualizations-only" ]]; then
    echo "Creating visualizations from existing data..."
    python enhanced_visualizations.py
else
    # Execute baseline comparison
    python compare_all_approaches.py
    
    # Prompt for additional analysis
    echo ""
    echo "Basic comparison complete."
    echo "Generate publication-quality visualizations? (y/n)"
    read -r response
    if [[ "$response" == "y" || "$response" == "Y" ]]; then
        python enhanced_visualizations.py
    fi
fi

echo ""
echo "=================================================="
echo "Analysis workflow finished"
echo "Output locations:"
echo "  - results/comprehensive_comparison/"
echo "  - results/enhanced_visualizations/ (if requested)"
echo "=================================================="