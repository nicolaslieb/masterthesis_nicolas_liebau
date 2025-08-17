#!/usr/bin/env python3
"""
Centralised baseline runner
"""

import sys
import os
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# add baseline dir
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# imports
from centralised_eta_baseline import CentralisedETABaseline
from centralised_pernode_eta_baseline import CentralisedETABaseline as CentralisedETAPerNodeBaseline
from centralised_cost_per_teu_km_baseline import CentralisedCostPerTEUKmBaseline
from centralised_pernode_cost_per_teu_km_baseline import CentralisedCostPerTEUKmBaseline as CentralisedCostPerTEUKmPerNodeBaseline
from centralised_asset_utilization_baseline import CentralisedAssetUtilizationBaseline
from centralised_pernode_asset_utilization_baseline import CentralisedAssetUtilizationBaseline as CentralisedAssetUtilizationPerNodeBaseline

def run_all_centralised_baselines():
    """Run centralised baselines"""
    print("="*80)
    print("RUNNING ALL CENTRALISED BASELINE EXPERIMENTS")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    results_summary = []
    
    # ETA
    print("\n" + "="*80)
    print("1/3: ETA PREDICTION")
    print("="*80)
    eta_baseline = CentralisedETABaseline()
    eta_results = eta_baseline.run()
    results_summary.append(('ETA', eta_results))
    
    # Cost per TEU-km
    print("\n" + "="*80)
    print("2/3: COST PER TEU-KM PREDICTION")
    print("="*80)
    cost_baseline = CentralisedCostPerTEUKmBaseline()
    cost_results = cost_baseline.run()
    results_summary.append(('Cost per TEU-km', cost_results))
    
    # Asset Utilization
    print("\n" + "="*80)
    print("3/3: ASSET UTILIZATION PREDICTION")
    print("="*80)
    asset_baseline = CentralisedAssetUtilizationBaseline()
    asset_results = asset_baseline.run()
    results_summary.append(('Asset Utilization', asset_results))
    
    # per-node evals
    print("\n" + "="*80)
    print("RUNNING PER-NODE EVALUATIONS OF CENTRALISED MODELS")
    print("="*80)
    
    # ETA per-node
    print("\n4.1/3: ETA Per-Node Evaluation")
    print("-"*40)
    eta_pernode = CentralisedETAPerNodeBaseline()
    eta_pernode.run()
    
    # Cost per-node
    print("\n4.2/3: Cost per TEU-km Per-Node Evaluation")
    print("-"*40)
    cost_pernode = CentralisedCostPerTEUKmPerNodeBaseline()
    cost_pernode.run()
    
    # Asset per-node
    print("\n4.3/3: Asset Utilization Per-Node Evaluation")
    print("-"*40)
    asset_pernode = CentralisedAssetUtilizationPerNodeBaseline()
    asset_pernode.run()
    
    # combined summary
    print("\n" + "="*80)
    print("COMBINED SUMMARY - ALL CENTRALISED BASELINES")
    print("="*80)
    
    # combine
    all_results = []
    for target_name, results_df in results_summary:
        results_df['target_name'] = target_name
        all_results.append(results_df)
    
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # save
    combined_path = os.path.join('../results/baseline', 'centralised_combined_results.csv')
    combined_results.to_csv(combined_path, index=False)
    print(f"\nCombined results saved to: {combined_path}")
    
    # summary table
    summary_table = combined_results.groupby(['target_name', 'model'])['test_r2'].first().unstack()
    print("\nR² Scores Summary (Test Set):")
    print("-" * 60)
    print(summary_table.round(4))
    
    # Find best model for each target
    print("\nBest Models by Target:")
    print("-" * 60)
    for target_name in ['ETA', 'Cost per TEU-km', 'Asset Utilization']:
        target_results = combined_results[combined_results['target_name'] == target_name]
        if not target_results.empty:
            best_idx = target_results['test_r2'].idxmax()
            best_model = target_results.loc[best_idx]
            print(f"{target_name}: {best_model['model']} (R² = {best_model['test_r2']:.4f})")
    
    # Calculate average performance across all targets
    print("\nAverage Performance Across All Targets:")
    print("-" * 60)
    avg_performance = combined_results.groupby('model')[['test_r2', 'test_mae', 'test_rmse']].mean()
    print(avg_performance.round(4))
    
    # Training time summary
    print("\nTotal Training Time by Model (seconds):")
    print("-" * 60)
    time_summary = combined_results.groupby('model')['training_time_seconds'].sum().sort_values(ascending=True)
    print(time_summary.round(2))
    
    # Save comprehensive summary
    summary_path = os.path.join('../results/baseline', 'centralised_comprehensive_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("CENTRALISED BASELINE - COMPREHENSIVE SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("R² SCORES SUMMARY (TEST SET):\n")
        f.write("-" * 60 + "\n")
        f.write(summary_table.round(4).to_string())
        f.write("\n\n")
        
        f.write("BEST MODELS BY TARGET:\n")
        f.write("-" * 60 + "\n")
        for target_name in ['ETA', 'Cost per TEU-km', 'Asset Utilization']:
            target_results = combined_results[combined_results['target_name'] == target_name]
            if not target_results.empty:
                best_idx = target_results['test_r2'].idxmax()
                best_model = target_results.loc[best_idx]
                f.write(f"{target_name}: {best_model['model']} ")
                f.write(f"(R² = {best_model['test_r2']:.4f}, ")
                f.write(f"MAE = {best_model['test_mae']:.4f}, ")
                f.write(f"RMSE = {best_model['test_rmse']:.4f})\n")
        
        f.write("\n\nAVERAGE PERFORMANCE ACROSS ALL TARGETS:\n")
        f.write("-" * 60 + "\n")
        f.write(avg_performance.round(4).to_string())
        
        f.write("\n\nTRAINING TIME SUMMARY (SECONDS):\n")
        f.write("-" * 60 + "\n")
        f.write(time_summary.round(2).to_string())
        
        f.write("\n\nMEMORY USAGE SUMMARY (MB):\n")
        f.write("-" * 60 + "\n")
        memory_summary = combined_results.groupby('model')['memory_used_mb'].mean().sort_values(ascending=True)
        f.write(memory_summary.round(2).to_string())
    
    print(f"\nComprehensive summary saved to: {summary_path}")
    print(f"\nAll experiments completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return combined_results


if __name__ == "__main__":
    results = run_all_centralised_baselines()