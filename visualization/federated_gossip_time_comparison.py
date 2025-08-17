#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

tasks = ['eta', 'cost_per_teu_km', 'asset_utilization']
task_labels = {
    'eta': 'ETA',
    'cost_per_teu_km': 'Cost per TEU-km',
    'asset_utilization': 'Asset Utilization'
}

federated_times = {}
gossip_times = {}

for task in tasks:
    fed_file = f'/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_4/results/federated/federated_{task}_prediction_results.csv'
    gossip_file = f'/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_4/results/gossip/gossip_{task}_prediction_results.csv'
    
    if os.path.exists(fed_file):
        fed_df = pd.read_csv(fed_file)
        if 'total_time_seconds' in fed_df.columns:
            fed_times_by_model = fed_df.groupby('model_name')['total_time_seconds'].first()
            for model, time in fed_times_by_model.items():
                key = f"{task_labels[task]}_{model}"
                federated_times[key] = time
    
    if os.path.exists(gossip_file):
        gossip_df = pd.read_csv(gossip_file)
        if 'total_time_seconds' in gossip_df.columns:
            gossip_times_by_model = gossip_df.groupby('model_name')['total_time_seconds'].first()
            for model, time in gossip_times_by_model.items():
                key = f"{task_labels[task]}_{model}"
                gossip_times[key] = time

labels = sorted(set(federated_times.keys()) | set(gossip_times.keys()))

fed_values = [federated_times.get(label, 0) for label in labels]
gossip_values = [gossip_times.get(label, 0) for label in labels]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 7))
bars1 = ax.bar(x - width/2, fed_values, width, label='Federated', color='#2E86AB', alpha=0.8)
bars2 = ax.bar(x + width/2, gossip_values, width, label='Gossip', color='#A23B72', alpha=0.8)

ax.set_xlabel('Task and Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
ax.set_title('Training Time Comparison: Federated vs Gossip Learning', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([label.replace('_', '\n') for label in labels], rotation=45, ha='right')
ax.legend(loc='upper left', fontsize=11)

ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

for bar1, bar2 in zip(bars1, bars2):
    height1 = bar1.get_height()
    height2 = bar2.get_height()
    ax.text(bar1.get_x() + bar1.get_width()/2., height1,
            f'{height1:.1f}s', ha='center', va='bottom', fontsize=8)
    ax.text(bar2.get_x() + bar2.get_width()/2., height2,
            f'{height2:.1f}s', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_4/visualization/federated_gossip_time_comparison.png', 
            dpi=300, bbox_inches='tight')
plt.show()

print("\nTime Comparison Summary:")
print("=" * 60)
for label in labels:
    fed_time = federated_times.get(label, 0)
    gossip_time = gossip_times.get(label, 0)
    if fed_time > 0 and gossip_time > 0:
        speedup = fed_time / gossip_time
        faster = "Federated" if fed_time < gossip_time else "Gossip"
        print(f"{label}:")
        print(f"  Federated: {fed_time:.2f}s")
        print(f"  Gossip: {gossip_time:.2f}s")
        print(f"  {faster} is {abs(speedup - 1)*100:.1f}% faster")
        print()