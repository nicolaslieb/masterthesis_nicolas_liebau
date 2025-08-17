#!/usr/bin/env python3
"""
Per-node baseline runner
Separate models per node
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# add baseline dir
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# imports
from per_node_eta_baseline import PerNodeETABaseline
from per_node_cost_per_teu_km_baseline import PerNodeCostPerTEUKmBaseline
from per_node_asset_utilization_baseline import PerNodeAssetUtilizationBaseline

def run_all_per_node_baselines():
    """Run per-node baselines"""
    print("="*80)
    print("RUNNING ALL PER-NODE BASELINE EXPERIMENTS")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    results_summary = []
    weighted_metrics_summary = []
    
    # ETA
    print("\n" + "="*80)
    print("1/3: ETA PREDICTION (PER-NODE)")
    print("="*80)
    eta_baseline = PerNodeETABaseline()
    eta_results, eta_weighted_metrics = eta_baseline.run()
    results_summary.append(('ETA', eta_results, eta_weighted_metrics))
    
    # Cost per TEU-km
    print("\n" + "="*80)
    print("2/3: COST PER TEU-KM PREDICTION (PER-NODE)")
    print("="*80)
    cost_baseline = PerNodeCostPerTEUKmBaseline()
    cost_results, cost_weighted_metrics = cost_baseline.run()
    results_summary.append(('Cost per TEU-km', cost_results, cost_weighted_metrics))
    
    # Asset Utilization
    print("\n" + "="*80)
    print("3/3: ASSET UTILIZATION PREDICTION (PER-NODE)")
    print("="*80)
    asset_baseline = PerNodeAssetUtilizationBaseline()
    asset_results, asset_weighted_metrics = asset_baseline.run()
    results_summary.append(('Asset Utilization', asset_results, asset_weighted_metrics))
    
    # combined summary
    print("\n" + "="*80)
    print("COMBINED SUMMARY - ALL PER-NODE BASELINES")
    print("="*80)
    
    # combine
    all_results = []
    for target_name, results_df, weighted_metrics in results_summary:
        results_df['target_name'] = target_name
        all_results.append(results_df)
    
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # save
    combined_path = os.path.join('../results/baseline', 'per_node_combined_results.csv')
    combined_results.to_csv(combined_path, index=False)
    print(f"\nCombined results saved to: {combined_path}")
    
    # compare with centralised
    print("\nCOMPARISON: PER-NODE vs CENTRALISED BASELINES")
    print("-" * 60)
    
    # load centralised results
    try:
        centralised_path = os.path.join('../results/baseline', 'centralised_combined_results.csv')
        centralised_results = pd.read_csv(centralised_path)
        
        comparison_data = []
        
        for target_name, _, weighted_metrics in results_summary:
            # Get centralised results for this target
            cent_target = centralised_results[centralised_results['target_name'] == target_name]
            
            for model_name in ['ridge', 'sgd', 'neural_network']:
                # Per-node metrics
                if model_name in weighted_metrics:
                    per_node_r2 = weighted_metrics[model_name]['weighted_test_r2']
                    per_node_std = weighted_metrics[model_name]['std_test_r2']
                else:
                    per_node_r2 = np.nan
                    per_node_std = np.nan
                
                # Centralised metrics
                cent_model = cent_target[cent_target['model'] == model_name]
                if len(cent_model) > 0:
                    cent_r2 = cent_model['test_r2'].values[0]
                else:
                    cent_r2 = np.nan
                
                comparison_data.append({
                    'target': target_name,
                    'model': model_name,
                    'per_node_r2': per_node_r2,
                    'per_node_std': per_node_std,
                    'centralised_r2': cent_r2,
                    'improvement': cent_r2 - per_node_r2 if not np.isnan(cent_r2) and not np.isnan(per_node_r2) else np.nan
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Print comparison table
        print("\nR² Score Comparison (Centralised - Per-Node):")
        pivot_comparison = comparison_df.pivot_table(
            index='model', 
            columns='target', 
            values='improvement'
        )
        print(pivot_comparison.round(4))
        print("\nPositive values indicate centralised baseline performs better")
        print("Negative values indicate per-node baseline performs better")
        
        # Save comparison
        comparison_path = os.path.join('../results/baseline', 'baseline_comparison.csv')
        comparison_df.to_csv(comparison_path, index=False)
        print(f"\nComparison saved to: {comparison_path}")
        
    except FileNotFoundError:
        print("\nCentralised results not found. Run centralised baselines first for comparison.")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("PER-NODE BASELINE SUMMARY STATISTICS")
    print("="*80)
    
    # Average R² across all targets and models
    print("\nWeighted Average R² by Model (Across All Targets):")
    print("-" * 60)
    
    model_avg_r2 = {}
    for model in ['ridge', 'sgd', 'neural_network']:
        r2_values = []
        for _, _, weighted_metrics in results_summary:
            if model in weighted_metrics:
                r2_values.append(weighted_metrics[model]['weighted_test_r2'])
        if r2_values:
            model_avg_r2[model] = np.mean(r2_values)
    
    for model, avg_r2 in sorted(model_avg_r2.items(), key=lambda x: x[1], reverse=True):
        print(f"{model}: {avg_r2:.4f}")
    
    # Performance variation analysis
    print("\nPerformance Variation Analysis (Standard Deviation of R² across nodes):")
    print("-" * 60)
    
    for target_name, _, weighted_metrics in results_summary:
        print(f"\n{target_name}:")
        for model, metrics in weighted_metrics.items():
            print(f"  {model}: σ = {metrics['std_test_r2']:.4f}")
    
    # Node-level statistics
    print("\nNode-Level Performance Summary:")
    print("-" * 60)
    
    node_performance = combined_results.groupby('node_id').agg({
        'test_r2': ['mean', 'std', 'min', 'max'],
        'total_samples': 'first'
    }).round(4)
    print(node_performance)
    
    # Save comprehensive summary
    summary_path = os.path.join('../results/baseline', 'per_node_comprehensive_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("PER-NODE BASELINE - COMPREHENSIVE SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Weighted metrics summary
        f.write("WEIGHTED AVERAGE PERFORMANCE BY MODEL AND TARGET:\n")
        f.write("-" * 60 + "\n")
        for target_name, _, weighted_metrics in results_summary:
            f.write(f"\n{target_name.upper()}:\n")
            for model, metrics in weighted_metrics.items():
                f.write(f"  {model}:\n")
                f.write(f"    Weighted R²: {metrics['weighted_test_r2']:.4f}\n")
                f.write(f"    R² Std Dev: {metrics['std_test_r2']:.4f}\n")
                f.write(f"    R² Range: [{metrics['min_test_r2']:.4f}, {metrics['max_test_r2']:.4f}]\n")
        
        # Average across all targets
        f.write("\n\nAVERAGE R² ACROSS ALL TARGETS:\n")
        f.write("-" * 60 + "\n")
        for model, avg_r2 in sorted(model_avg_r2.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{model}: {avg_r2:.4f}\n")
        
        # Node performance
        f.write("\n\nNODE-LEVEL PERFORMANCE:\n")
        f.write("-" * 60 + "\n")
        f.write(node_performance.to_string())
        
        # Comparison with centralised (if available)
        if 'comparison_df' in locals():
            f.write("\n\nCOMPARISON WITH CENTRALISED BASELINE:\n")
            f.write("-" * 60 + "\n")
            f.write("R² Score Improvement (Centralised - Per-Node):\n")
            f.write(pivot_comparison.round(4).to_string())
            f.write("\n\nPositive values: centralised performs better")
            f.write("\nNegative values: per-node performs better")
    
    print(f"\nComprehensive summary saved to: {summary_path}")
    
    print(f"\nAll experiments completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return combined_results

def run_fl_metrics_per_node_baselines():
    """Run per-node baselines for FL-friendly metrics"""
    print("="*80)
    print("RUNNING PER-NODE BASELINES FOR FL-FRIENDLY METRICS")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    results_summary = []
    
    # 1. Run Cost per TEU-km baseline
    print("\n" + "="*80)
    print("1/2: COST PER TEU-KM PREDICTION (PER-NODE)")
    print("="*80)
    try:
        cost_baseline = PerNodeCostPerTEUKmBaseline()
        cost_results = cost_baseline.run()
        results_summary.append(('Cost per TEU-km', cost_results))
    except Exception as e:
        print(f"Error running Cost per TEU-km baseline: {e}")
    
    # 2. Run Asset Utilization baseline
    print("\n" + "="*80)
    print("2/2: ASSET UTILIZATION SCORE PREDICTION (PER-NODE)")
    print("="*80)
    try:
        asset_baseline = PerNodeAssetUtilizationBaseline()
        asset_results = asset_baseline.run()
        results_summary.append(('Asset Utilization', asset_results))
    except Exception as e:
        print(f"Error running Asset Utilization baseline: {e}")
    
    if results_summary:
        # Combine results
        all_results = []
        for target_name, results_df in results_summary:
            results_df['target_name'] = target_name
            all_results.append(results_df)
        
        combined_results = pd.concat(all_results, ignore_index=True)
        
        # save
        combined_path = os.path.join('../results/baseline', 'per_node_fl_metrics_results.csv')
        combined_results.to_csv(combined_path, index=False)
        print(f"\nFL metrics results saved to: {combined_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("SUMMARY - FL METRICS PER-NODE")
        print("="*80)
        
        for target_name in combined_results['target_name'].unique():
            target_df = combined_results[combined_results['target_name'] == target_name]
            avg_by_model = target_df.groupby('model')['test_r2'].mean()
            print(f"\n{target_name} - Average R² by Model:")
            for model, r2 in avg_by_model.items():
                print(f"  {model}: {r2:.4f}")
        
        return combined_results
    
    return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run per-node baseline experiments')
    parser.add_argument('--fl-metrics', action='store_true', 
                       help='Include FL-friendly metrics (cost_per_teu_km, asset_utilization_score)')
    parser.add_argument('--fl-only', action='store_true',
                       help='Run only FL-friendly metrics')
    args = parser.parse_args()
    
    if args.fl_only:
        # Run only FL metrics
        results = run_fl_metrics_per_node_baselines()
    else:
        # Run traditional baselines
        results = run_all_per_node_baselines()
        
        # Optionally add FL metrics
        if args.fl_metrics:
            print("\n" + "="*80)
            print("ADDITIONAL: FL-FRIENDLY METRICS")
            print("="*80)
            fl_results = run_fl_metrics_per_node_baselines()
            if fl_results is not None:
                # Combine results
                results = pd.concat([results, fl_results], ignore_index=True)