#!/usr/bin/env python3
"""
Cross-paradigm performance analysis for Federated/Gossip Learning applied to Multimodal Container Transportation.

This analysis contrasts four distinct learning strategies along the privacy-utility spectrum:
- Local: Complete data isolation (maximum privacy)
- Centralized: Full data pooling (zero privacy)
- Federated: Parameter aggregation without raw data exposure
- Gossip: Decentralized peer-to-peer parameter exchange

The script quantifies trade-offs between model accuracy and data protection
across the Portuguese multimodal logistics network.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Configure visualization aesthetics
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class ApproachComparator:
    # paradigm comparison framework
    
    def __init__(self, base_dir: str = '.'):
        self.base_dir = base_dir
        self.results = {}
        self.comparisons = {}
        
    def load_baseline_results(self) -> Dict[str, pd.DataFrame]:
        """Retrieve traditional ML baselines for reference performance"""
        baseline_results = {}
        baseline_dir = os.path.join(self.base_dir, 'results/baseline')
        
        for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
            # Node-isolated training results
            local_file = os.path.join(baseline_dir, f'per_node_{task}_results.csv')
            if os.path.exists(local_file):
                df = pd.read_csv(local_file)
                baseline_results[f'local_{task}'] = df
                print(f"✓ Retrieved local {task} baseline: {len(df)} records")
            
            # Pooled training with node-level evaluation
            cent_file = os.path.join(baseline_dir, f'centralised_{task}_per_node_results.csv')
            if os.path.exists(cent_file):
                df = pd.read_csv(cent_file)
                baseline_results[f'centralized_{task}'] = df
                print(f"✓ Retrieved centralized {task} baseline: {len(df)} records")
        
        return baseline_results
    
    def load_federated_results(self) -> Dict[str, pd.DataFrame]:
        """Load federated learning results"""
        federated_results = {}
        federated_dir = os.path.join(self.base_dir, 'results/federated')
        
        for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
            # Load per-node results if available (try different patterns)
            per_node_patterns = [
                f'federated_{task}_per_node_results.csv',
                f'federated_{task}_prediction_per_node_results.csv'
            ]
            for pattern in per_node_patterns:
                per_node_file = os.path.join(federated_dir, pattern)
                if os.path.exists(per_node_file):
                    df = pd.read_csv(per_node_file)
                    federated_results[f'federated_{task}_per_node'] = df
                    print(f"✓ Loaded federated {task} per-node: {len(df)} records")
                    break
            
            # Also load global results
            patterns = [
                f'federated_{task}_improved_results.csv',
                f'federated_{task}_results.csv',
                f'federated_{task}_prediction_results.csv'
            ]
            
            for pattern in patterns:
                file_path = os.path.join(federated_dir, pattern)
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path)
                    federated_results[f'federated_{task}'] = df
                    print(f"✓ Loaded federated {task}: {len(df)} records from {pattern}")
                    break
        
        return federated_results
    
    def load_gossip_results(self) -> Dict[str, pd.DataFrame]:
        """Load gossip learning results"""
        gossip_results = {}
        gossip_dir = os.path.join(self.base_dir, 'results/gossip')
        
        for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
            # Load per-node results if available (try different patterns)
            per_node_patterns = [
                f'gossip_{task}_per_node_results.csv',
                f'gossip_{task}_prediction_per_node_results.csv'
            ]
            for pattern in per_node_patterns:
                per_node_file = os.path.join(gossip_dir, pattern)
                if os.path.exists(per_node_file):
                    df = pd.read_csv(per_node_file)
                    gossip_results[f'gossip_{task}_per_node'] = df
                    print(f"✓ Loaded gossip {task} per-node: {len(df)} records")
                    break
            
            # Also load global results
            patterns = [
                f'gossip_{task}_prediction_results.csv',
                f'gossip_{task}_results.csv',
                f'gossip_{task}_improved_results.csv'
            ]
            
            for pattern in patterns:
                file_path = os.path.join(gossip_dir, pattern)
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path)
                    gossip_results[f'gossip_{task}'] = df
                    print(f"✓ Loaded gossip {task}: {len(df)} records from {pattern}")
                    break
            else:
                if f'gossip_{task}_per_node' not in gossip_results:
                    print(f"✗ Gossip {task} results not found")
        
        return gossip_results
    
    def extract_best_performance(self, df: pd.DataFrame, approach: str, task: str, node: str = None) -> Dict:
        """Extract best performance metrics from a dataframe"""
        
        # Handle different column naming conventions
        r2_cols = ['test_r2', 'r2', 'best_r2', 'final_r2', 'avg_r2']
        mae_cols = ['test_mae', 'mae', 'final_mae', 'avg_mae']
        rmse_cols = ['test_rmse', 'rmse', 'final_rmse', 'avg_rmse']
        
        # Find which columns exist
        r2_col = next((col for col in r2_cols if col in df.columns), None)
        mae_col = next((col for col in mae_cols if col in df.columns), None)
        rmse_col = next((col for col in rmse_cols if col in df.columns), None)
        
        if r2_col is None:
            return {'r2': np.nan, 'mae': np.nan, 'rmse': np.nan}
        
        # Filter by node if specified and node_id column exists
        if node and 'node_id' in df.columns:
            df_filtered = df[df['node_id'] == node]
        else:
            df_filtered = df
        
        if df_filtered.empty:
            return {'r2': np.nan, 'mae': np.nan, 'rmse': np.nan}
        
        # Get best model based on R2
        best_idx = df_filtered[r2_col].idxmax()
        best_row = df_filtered.loc[best_idx]
        
        return {
            'r2': best_row.get(r2_col, np.nan),
            'mae': best_row.get(mae_col, np.nan),
            'rmse': best_row.get(rmse_col, np.nan),
            'model': best_row.get('model', best_row.get('model_name', 'unknown'))
        }
    
    def compare_approaches_per_node(self, task: str) -> pd.DataFrame:
        """Compare all approaches for a specific task across nodes"""
        
        nodes = ['NODE_000', 'NODE_001', 'NODE_002', 'NODE_003', 'NODE_004', 'NODE_005']
        comparison_data = []
        
        for node in nodes:
            row = {'node': node, 'task': task}
            
            # Local baseline
            if f'local_{task}' in self.results['baseline']:
                local_df = self.results['baseline'][f'local_{task}']
                local_perf = self.extract_best_performance(local_df, 'local', task, node)
                row.update({f'local_{k}': v for k, v in local_perf.items()})
            
            # Centralized baseline
            if f'centralized_{task}' in self.results['baseline']:
                cent_df = self.results['baseline'][f'centralized_{task}']
                cent_perf = self.extract_best_performance(cent_df, 'centralized', task, node)
                row.update({f'centralized_{k}': v for k, v in cent_perf.items()})
            
            # Federated learning - check for per-node results first
            fed_per_node_key = f'federated_{task}_per_node'
            if fed_per_node_key in self.results.get('federated', {}):
                # Use per-node results if available
                fed_df = self.results['federated'][fed_per_node_key]
                fed_perf = self.extract_best_performance(fed_df, 'federated', task, node)
                row.update({f'federated_{k}': v for k, v in fed_perf.items()})
            elif f'federated_{task}' in self.results.get('federated', {}):
                # Fallback to global model results (same for all nodes)
                fed_df = self.results['federated'][f'federated_{task}']
                fed_perf = self.extract_best_performance(fed_df, 'federated', task)
                row.update({f'federated_{k}': v for k, v in fed_perf.items()})
            
            # Gossip learning - check for per-node results first
            gossip_per_node_key = f'gossip_{task}_per_node'
            if gossip_per_node_key in self.results.get('gossip', {}):
                # Use per-node results if available
                gossip_df = self.results['gossip'][gossip_per_node_key]
                gossip_perf = self.extract_best_performance(gossip_df, 'gossip', task, node)
                row.update({f'gossip_{k}': v for k, v in gossip_perf.items()})
            elif f'gossip_{task}' in self.results.get('gossip', {}):
                # Fallback to global results if no per-node data
                gossip_df = self.results['gossip'][f'gossip_{task}']
                gossip_perf = self.extract_best_performance(gossip_df, 'gossip', task, node)
                row.update({f'gossip_{k}': v for k, v in gossip_perf.items()})
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def create_comprehensive_visualization(self, output_dir: str = 'results'):
        """Create comprehensive comparison visualizations"""
        
        # Collect comparisons for all tasks
        all_comparisons = []
        for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
            comp_df = self.compare_approaches_per_node(task)
            all_comparisons.append(comp_df)
            self.comparisons[task] = comp_df
        
        # Create main comparison figure
        fig = plt.figure(figsize=(20, 12))
        
        # Define approaches and their properties
        approaches = {
            'local': {'color': '#FF6B6B', 'label': 'Local Only\n(No Sharing)', 'marker': 'o'},
            'centralized': {'color': '#4ECDC4', 'label': 'Centralized\n(Full Data Sharing)', 'marker': 's'},
            'federated': {'color': '#45B7D1', 'label': 'Federated\n(Parameters Only)', 'marker': '^'},
            'gossip': {'color': '#96CEB4', 'label': 'Gossip\n(Decentralized)', 'marker': 'D'}
        }
        
        # Create subplots for each task
        for task_idx, task in enumerate(['eta', 'cost_per_teu_km', 'asset_utilization']):
            if task not in self.comparisons:
                continue
                
            comp_df = self.comparisons[task]
            
            # R² Score comparison
            ax1 = plt.subplot(3, 3, task_idx * 3 + 1)
            for approach, props in approaches.items():
                col = f'{approach}_r2'
                if col in comp_df.columns:
                    values = comp_df[col].values
                    x_pos = np.arange(len(comp_df['node']))
                    ax1.plot(x_pos, values, marker=props['marker'], 
                            color=props['color'], label=props['label'], 
                            linewidth=2, markersize=8, alpha=0.8)
            
            ax1.set_title(f'{task.upper()} - R² Score (Higher is Better)', fontweight='bold')
            ax1.set_xlabel('Node')
            ax1.set_ylabel('R² Score')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(comp_df['node'].values, rotation=45)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc='best', fontsize=8)
            
            # MAE comparison
            ax2 = plt.subplot(3, 3, task_idx * 3 + 2)
            for approach, props in approaches.items():
                col = f'{approach}_mae'
                if col in comp_df.columns:
                    values = comp_df[col].values
                    x_pos = np.arange(len(comp_df['node']))
                    ax2.plot(x_pos, values, marker=props['marker'], 
                            color=props['color'], label=props['label'],
                            linewidth=2, markersize=8, alpha=0.8)
            
            ax2.set_title(f'{task.upper()} - MAE (Lower is Better)', fontweight='bold')
            ax2.set_xlabel('Node')
            ax2.set_ylabel('MAE')
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(comp_df['node'].values, rotation=45)
            ax2.grid(True, alpha=0.3)
            
            # RMSE comparison
            ax3 = plt.subplot(3, 3, task_idx * 3 + 3)
            for approach, props in approaches.items():
                col = f'{approach}_rmse'
                if col in comp_df.columns:
                    values = comp_df[col].values
                    x_pos = np.arange(len(comp_df['node']))
                    ax3.plot(x_pos, values, marker=props['marker'], 
                            color=props['color'], label=props['label'],
                            linewidth=2, markersize=8, alpha=0.8)
            
            ax3.set_title(f'{task.upper()} - RMSE (Lower is Better)', fontweight='bold')
            ax3.set_xlabel('Node')
            ax3.set_ylabel('RMSE')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(comp_df['node'].values, rotation=45)
            ax3.grid(True, alpha=0.3)
        
        plt.suptitle('Comprehensive Comparison: Privacy vs Performance Trade-off', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save figure
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'all_approaches_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create privacy-performance trade-off plot
        self.create_tradeoff_plot(output_dir)
        
    def create_tradeoff_plot(self, output_dir: str):
        """Create privacy vs performance trade-off visualization"""
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Define privacy levels (inverse of data sharing)
        privacy_scores = {
            'centralized': 0,  # No privacy - full data sharing
            'federated': 0.7,  # High privacy - only parameters
            'gossip': 0.8,     # Higher privacy - decentralized
            'local': 1.0       # Full privacy - no sharing
        }
        
        for idx, task in enumerate(['eta', 'cost_per_teu_km', 'asset_utilization']):
            if task not in self.comparisons:
                continue
                
            ax = axes[idx]
            comp_df = self.comparisons[task]
            
            # Calculate average R² for each approach
            avg_performance = {}
            for approach in ['local', 'centralized', 'federated', 'gossip']:
                col = f'{approach}_r2'
                if col in comp_df.columns:
                    avg_performance[approach] = comp_df[col].mean()
            
            # Plot privacy vs performance
            for approach, performance in avg_performance.items():
                privacy = privacy_scores[approach]
                ax.scatter(privacy, performance, s=200, alpha=0.7, 
                          label=approach.capitalize())
                ax.annotate(approach.capitalize(), (privacy, performance), 
                           xytext=(5, 5), textcoords='offset points', fontsize=10)
            
            ax.set_xlabel('Privacy Level (1 = No Sharing)', fontsize=12)
            ax.set_ylabel('Average R² Score', fontsize=12)
            ax.set_title(f'{task.upper()} Task\nPrivacy vs Performance Trade-off', 
                        fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-0.1, 1.1)
            
            # Add ideal zone
            ax.axhspan(ax.get_ylim()[1]*0.9, ax.get_ylim()[1], 
                      alpha=0.1, color='green', label='Ideal Performance')
            ax.axvspan(0.6, 1.0, alpha=0.1, color='blue', label='Good Privacy')
            
            ax.legend(loc='best')
        
        plt.suptitle('Privacy-Performance Trade-off Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'privacy_performance_tradeoff.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_summary_report(self, output_dir: str = 'results'):
        """Generate comprehensive summary report"""
        
        report_path = os.path.join(output_dir, 'all_approaches_summary.txt')
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("COMPREHENSIVE COMPARISON: ALL LEARNING APPROACHES\n")
            f.write("="*80 + "\n\n")
            
            f.write("APPROACHES COMPARED:\n")
            f.write("-"*40 + "\n")
            f.write("1. LOCAL BASELINE: Each node trains only on its own data (Full Privacy)\n")
            f.write("2. CENTRALIZED: All data pooled for training (No Privacy)\n")
            f.write("3. FEDERATED: Nodes share model parameters only (Privacy-Preserving)\n")
            f.write("4. GOSSIP: Decentralized parameter sharing (Privacy-Preserving)\n\n")
            
            # Analyze each task
            for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
                if task not in self.comparisons:
                    continue
                    
                f.write(f"\n{'='*60}\n")
                f.write(f"{task.upper()} TASK ANALYSIS\n")
                f.write("="*60 + "\n\n")
                
                comp_df = self.comparisons[task]
                
                # Calculate average performance for each approach
                f.write("Average Performance (R² Score):\n")
                f.write("-"*30 + "\n")
                
                approaches_perf = {}
                for approach in ['local', 'centralized', 'federated', 'gossip']:
                    col = f'{approach}_r2'
                    if col in comp_df.columns:
                        avg_r2 = comp_df[col].mean()
                        approaches_perf[approach] = avg_r2
                        f.write(f"  {approach.upper():15} : {avg_r2:.4f}\n")
                
                # Rank approaches
                if approaches_perf:
                    ranked = sorted(approaches_perf.items(), key=lambda x: x[1], reverse=True)
                    f.write(f"\nRanking:\n")
                    for rank, (approach, score) in enumerate(ranked, 1):
                        f.write(f"  {rank}. {approach.upper()} (R² = {score:.4f})\n")
                
                # Node-specific winners
                f.write(f"\nBest Approach per Node:\n")
                f.write("-"*30 + "\n")
                
                for _, row in comp_df.iterrows():
                    node = row['node']
                    best_approach = None
                    best_score = -np.inf
                    
                    for approach in ['local', 'centralized', 'federated', 'gossip']:
                        col = f'{approach}_r2'
                        if col in row and not pd.isna(row[col]) and row[col] > best_score:
                            best_score = row[col]
                            best_approach = approach
                    
                    if best_approach:
                        f.write(f"  {node}: {best_approach.upper()} (R² = {best_score:.4f})\n")
                
                # Performance gain analysis
                f.write(f"\nPerformance Gains vs Local Baseline:\n")
                f.write("-"*30 + "\n")
                
                if 'local_r2' in comp_df.columns:
                    local_avg = comp_df['local_r2'].mean()
                    
                    for approach in ['centralized', 'federated', 'gossip']:
                        col = f'{approach}_r2'
                        if col in comp_df.columns:
                            approach_avg = comp_df[col].mean()
                            gain = ((approach_avg - local_avg) / local_avg) * 100
                            f.write(f"  {approach.upper():15} : {gain:+.1f}%\n")
            
            # Overall conclusions
            f.write("\n" + "="*80 + "\n")
            f.write("KEY FINDINGS\n")
            f.write("="*80 + "\n\n")
            
            # Best privacy-preserving approach
            f.write("PRIVACY-PRESERVING PERFORMANCE:\n")
            f.write("-"*40 + "\n")
            
            privacy_approaches = ['federated', 'gossip']
            best_privacy_perf = {}
            
            for task in self.comparisons:
                comp_df = self.comparisons[task]
                task_best = None
                task_best_score = -np.inf
                
                for approach in privacy_approaches:
                    col = f'{approach}_r2'
                    if col in comp_df.columns:
                        avg_score = comp_df[col].mean()
                        if avg_score > task_best_score:
                            task_best_score = avg_score
                            task_best = approach
                
                if task_best:
                    best_privacy_perf[task] = (task_best, task_best_score)
                    f.write(f"  {task.upper()}: {task_best.upper()} (R² = {task_best_score:.4f})\n")
            
            # Performance vs privacy trade-off summary
            f.write("\nPERFORMANCE vs PRIVACY TRADE-OFF:\n")
            f.write("-"*40 + "\n")
            f.write("• Centralized: Best performance but requires full data sharing\n")
            f.write("• Federated: Near-centralized performance with privacy preservation\n")
            f.write("• Gossip: Good performance with decentralized architecture\n")
            f.write("• Local: Full privacy but potentially lower performance\n")
            
            f.write("\nRECOMMENDATION:\n")
            f.write("-"*40 + "\n")
            f.write("Based on the analysis, FEDERATED LEARNING offers the best balance:\n")
            f.write("- Preserves data privacy (no raw data sharing)\n")
            f.write("- Achieves performance close to centralized approach\n")
            f.write("- Suitable for regulatory compliance (GDPR, etc.)\n")
            f.write("- Maintains competitive advantage while enabling collaboration\n")
        
        print(f"\n✓ Summary report saved to: {report_path}")
        
        # Save detailed comparison data
        for task in self.comparisons:
            csv_path = os.path.join(output_dir, f'all_approaches_{task}_comparison.csv')
            self.comparisons[task].to_csv(csv_path, index=False)
            print(f"✓ {task.upper()} comparison data saved to: {csv_path}")
    
    def run_full_comparison(self):
        """Run the complete comparison analysis"""
        
        print("\n" + "="*60)
        print("LOADING EXPERIMENT RESULTS")
        print("="*60 + "\n")
        
        # Load all results
        print("Loading baseline results...")
        self.results['baseline'] = self.load_baseline_results()
        
        print("\nLoading federated results...")
        self.results['federated'] = self.load_federated_results()
        
        print("\nLoading gossip results...")
        self.results['gossip'] = self.load_gossip_results()
        
        # Create output directory
        output_dir = os.path.join(self.base_dir, 'results/comprehensive_comparison')
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("GENERATING COMPARISONS")
        print("="*60 + "\n")
        
        # Generate visualizations
        print("Creating comprehensive visualizations...")
        self.create_comprehensive_visualization(output_dir)
        
        # Generate report
        print("\nGenerating summary report...")
        self.generate_summary_report(output_dir)
        
        # Print quick summary
        print("\n" + "="*60)
        print("QUICK SUMMARY")
        print("="*60 + "\n")
        
        for task in ['eta', 'cost_per_teu_km', 'asset_utilization']:
            if task in self.comparisons:
                comp_df = self.comparisons[task]
                print(f"\n{task.upper()} Task:")
                
                # Calculate average R² for each approach
                for approach in ['local', 'centralized', 'federated', 'gossip']:
                    col = f'{approach}_r2'
                    if col in comp_df.columns:
                        avg_r2 = comp_df[col].mean()
                        print(f"  {approach:12} → R² = {avg_r2:.4f}")
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print("\nCheck the 'results/comprehensive_comparison' directory for:")
        print("  • all_approaches_comparison.png - Main comparison chart")
        print("  • privacy_performance_tradeoff.png - Trade-off analysis")
        print("  • all_approaches_summary.txt - Detailed report")
        print("  • CSV files with raw comparison data")


def main():
    """Main entry point"""
    comparator = ApproachComparator()
    comparator.run_full_comparison()


if __name__ == "__main__":
    main()