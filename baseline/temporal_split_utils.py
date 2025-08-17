#!/usr/bin/env python3
"""
Temporal split utils
Time series train/test splits
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


def create_temporal_split(df: pd.DataFrame, 
                         train_ratio: float = 0.8,
                         timestamp_col: str = 'timestamp',
                         verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create temporal train/test split
    """
    # check timestamp
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in dataframe")
    
    # convert to datetime
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # sort by time
    df_sorted = df.sort_values(by=timestamp_col).reset_index(drop=True)
    
    # calc split point
    min_time = df_sorted[timestamp_col].min()
    max_time = df_sorted[timestamp_col].max()
    time_range = max_time - min_time
    
    # split
    split_time = min_time + (time_range * train_ratio)
    
    # train/test sets
    train_df = df_sorted[df_sorted[timestamp_col] < split_time].copy()
    test_df = df_sorted[df_sorted[timestamp_col] >= split_time].copy()
    
    # validate
    if len(train_df) == 0:
        warnings.warn("Training set is empty after temporal split!")
    if len(test_df) == 0:
        warnings.warn("Test set is empty after temporal split!")
    
    # print stats
    if verbose:
        print(f"Temporal Split Statistics:")
        print(f"  Total samples: {len(df)}")
        print(f"  Train samples: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
        print(f"  Test samples: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
        print(f"  Train period: {train_df[timestamp_col].min()} to {train_df[timestamp_col].max()}")
        print(f"  Test period: {test_df[timestamp_col].min()} to {test_df[timestamp_col].max()}")
        
        # check overlap
        if len(train_df) > 0 and len(test_df) > 0:
            train_max = train_df[timestamp_col].max()
            test_min = test_df[timestamp_col].min()
            if train_max >= test_min:
                warnings.warn(f"WARNING: Temporal overlap detected! Train max: {train_max}, Test min: {test_min}")
        
        # check test size
        if len(test_df) < 50:
            warnings.warn(f"WARNING: Test set has only {len(test_df)} samples (< 50)")
    
    return train_df, test_df


def create_federated_temporal_splits(federated_data: Dict[str, pd.DataFrame],
                                    train_ratio: float = 0.8,
                                    timestamp_col: str = 'timestamp',
                                    verbose: bool = True) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Create temporal train/test splits for all nodes in federated setting
    
    Args:
        federated_data: Dictionary mapping node_id to dataframe
        train_ratio: Proportion of data for training (0.0 to 1.0)
        timestamp_col: Name of the timestamp column
        verbose: Whether to print split statistics
        
    Returns:
        Dictionary mapping node_id to {'train': train_df, 'test': test_df}
    """
    splits = {}
    
    if verbose:
        print("\n" + "="*80)
        print("FEDERATED TEMPORAL SPLITS")
        print("="*80)
    
    for node_id, df in federated_data.items():
        if verbose:
            print(f"\n{node_id}:")
            print("-" * 40)
        
        train_df, test_df = create_temporal_split(
            df, 
            train_ratio=train_ratio,
            timestamp_col=timestamp_col,
            verbose=verbose
        )
        
        splits[node_id] = {
            'train': train_df,
            'test': test_df
        }
    
    # Summary statistics across all nodes
    if verbose:
        print("\n" + "="*80)
        print("SUMMARY ACROSS ALL NODES")
        print("="*80)
        
        total_train = sum(len(s['train']) for s in splits.values())
        total_test = sum(len(s['test']) for s in splits.values())
        total_samples = total_train + total_test
        
        print(f"Total samples: {total_samples}")
        print(f"Total train: {total_train} ({total_train/total_samples*100:.1f}%)")
        print(f"Total test: {total_test} ({total_test/total_samples*100:.1f}%)")
        
        # Check for nodes with very few test samples
        nodes_with_few_test = []
        for node_id, split in splits.items():
            test_size = len(split['test'])
            if test_size < 50:
                nodes_with_few_test.append((node_id, test_size))
        
        if nodes_with_few_test:
            print("\nWARNING: Nodes with < 50 test samples:")
            for node_id, size in nodes_with_few_test:
                print(f"  {node_id}: {size} samples")
    
    return splits


def create_centralized_temporal_split(federated_data: Dict[str, pd.DataFrame],
                                     train_ratio: float = 0.8,
                                     timestamp_col: str = 'timestamp',
                                     verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create temporal train/test split for centralized learning
    Combines all node data first, then splits temporally
    
    Args:
        federated_data: Dictionary mapping node_id to dataframe
        train_ratio: Proportion of data for training (0.0 to 1.0)
        timestamp_col: Name of the timestamp column
        verbose: Whether to print split statistics
        
    Returns:
        Tuple of (train_df, test_df) for combined data
    """
    if verbose:
        print("\n" + "="*80)
        print("CENTRALIZED TEMPORAL SPLIT")
        print("="*80)
    
    # Combine all node data
    all_dfs = []
    for node_id, df in federated_data.items():
        df_copy = df.copy()
        # Optionally keep track of original node
        if 'original_node' not in df_copy.columns:
            df_copy['original_node'] = node_id
        all_dfs.append(df_copy)
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    if verbose:
        print(f"Combined data from {len(federated_data)} nodes")
        print(f"Total samples: {len(combined_df)}")
    
    # Create temporal split on combined data
    train_df, test_df = create_temporal_split(
        combined_df,
        train_ratio=train_ratio,
        timestamp_col=timestamp_col,
        verbose=verbose
    )
    
    # Additional statistics about node distribution in splits
    if verbose and 'original_node' in train_df.columns:
        print("\nNode distribution in splits:")
        print("Train set:")
        for node_id in sorted(train_df['original_node'].unique()):
            count = len(train_df[train_df['original_node'] == node_id])
            pct = count / len(train_df) * 100
            print(f"  {node_id}: {count} samples ({pct:.1f}%)")
        
        print("Test set:")
        for node_id in sorted(test_df['original_node'].unique()):
            count = len(test_df[test_df['original_node'] == node_id])
            pct = count / len(test_df) * 100
            print(f"  {node_id}: {count} samples ({pct:.1f}%)")
    
    return train_df, test_df


def validate_temporal_splits(train_df: pd.DataFrame, 
                            test_df: pd.DataFrame,
                            timestamp_col: str = 'timestamp') -> Dict[str, any]:
    """
    Validate that temporal splits have no data leakage
    
    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        timestamp_col: Name of the timestamp column
        
    Returns:
        Dictionary with validation results
    """
    results = {
        'is_valid': True,
        'train_size': len(train_df),
        'test_size': len(test_df),
        'train_period': None,
        'test_period': None,
        'has_overlap': False,
        'warnings': []
    }
    
    # Check if dataframes are empty
    if len(train_df) == 0:
        results['warnings'].append("Training set is empty")
        results['is_valid'] = False
    
    if len(test_df) == 0:
        results['warnings'].append("Test set is empty")
        results['is_valid'] = False
    
    if len(train_df) > 0 and len(test_df) > 0:
        # Get time periods
        train_min = train_df[timestamp_col].min()
        train_max = train_df[timestamp_col].max()
        test_min = test_df[timestamp_col].min()
        test_max = test_df[timestamp_col].max()
        
        results['train_period'] = (train_min, train_max)
        results['test_period'] = (test_min, test_max)
        
        # Check for temporal overlap
        if train_max >= test_min:
            results['has_overlap'] = True
            results['is_valid'] = False
            results['warnings'].append(f"Temporal overlap: train_max={train_max} >= test_min={test_min}")
        
        # Check if test is actually after train
        if test_min < train_min:
            results['is_valid'] = False
            results['warnings'].append(f"Test data starts before train data: test_min={test_min} < train_min={train_min}")
        
        # Warn about small test set
        if len(test_df) < 50:
            results['warnings'].append(f"Test set has only {len(test_df)} samples (< 50)")
    
    return results


def print_temporal_coverage_analysis(federated_data: Dict[str, pd.DataFrame],
                                    timestamp_col: str = 'timestamp'):
    """
    Analyze and print temporal coverage for each node
    Useful for understanding data distribution before splitting
    
    Args:
        federated_data: Dictionary mapping node_id to dataframe
        timestamp_col: Name of the timestamp column
    """
    print("\n" + "="*80)
    print("TEMPORAL COVERAGE ANALYSIS")
    print("="*80)
    
    for node_id in sorted(federated_data.keys()):
        df = federated_data[node_id]
        
        if timestamp_col not in df.columns:
            print(f"\n{node_id}: No timestamp column found")
            continue
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
            df = df.copy()
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        timestamps = df[timestamp_col]
        
        print(f"\n{node_id}:")
        print(f"  Samples: {len(df)}")
        print(f"  Period: {timestamps.min()} to {timestamps.max()}")
        print(f"  Duration: {timestamps.max() - timestamps.min()}")
        
        # Analyze time distribution
        df['hour'] = timestamps.dt.hour
        df['date'] = timestamps.dt.date
        
        print(f"  Unique dates: {df['date'].nunique()}")
        print(f"  Hours covered: {sorted(df['hour'].unique())}")
        
        # Check for gaps
        dates = pd.to_datetime(df['date'].unique())
        date_range = pd.date_range(start=dates.min(), end=dates.max(), freq='D')
        missing_dates = set(date_range.date) - set(df['date'].unique())
        
        if missing_dates:
            print(f"  Missing dates: {len(missing_dates)} days with no data")
        
        # Sample distribution
        samples_per_day = df.groupby('date').size()
        print(f"  Samples per day: min={samples_per_day.min()}, "
              f"max={samples_per_day.max()}, "
              f"mean={samples_per_day.mean():.1f}")