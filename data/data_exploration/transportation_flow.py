import plotly.graph_objects as go
import pandas as pd
from pathlib import Path

# Get the project root directory
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent

# Load all node data
dfs = []
for i in range(6):
    data_path = project_root / 'data' / 'data_generation' / 'datasets' / f'NODE_{i:03d}_data.csv'
    df = pd.read_csv(data_path)
    dfs.append(df)
    print(f"Loaded NODE_{i:03d}: {len(df)} samples")

combined_df = pd.concat(dfs)

# Calculate flows
mode_flows = combined_df['route_type'].value_counts()
origin_type_flows = combined_df['origin_type'].value_counts()
dest_type_flows = combined_df['dest_type'].value_counts()

# Create Sankey
fig = go.Figure(data=[go.Sankey(
    node=dict(
        pad=15,
        thickness=20,
        label=['Port Origin', 'Inland Origin', 'Maritime', 'Rail', 'Road', 'Port Dest', 'Inland Dest'],
        color=["#1976d2", "#795548", "#0074d9", "#2e7d32", "#d32f2f", "#1976d2", "#795548"]
    ),
    link=dict(
        source=[0, 0, 0, 1, 1, 1, 2, 3, 4, 2, 3, 4],
        target=[2, 3, 4, 2, 3, 4, 5, 5, 5, 6, 6, 6],
        value=[
            combined_df[(combined_df['origin_type']=='port') & (combined_df['route_type']=='maritime')].shape[0],
            combined_df[(combined_df['origin_type']=='port') & (combined_df['route_type']=='rail')].shape[0],
            combined_df[(combined_df['origin_type']=='port') & (combined_df['route_type']=='road')].shape[0],
            combined_df[(combined_df['origin_type']=='inland_terminal') & (combined_df['route_type']=='maritime')].shape[0],
            combined_df[(combined_df['origin_type']=='inland_terminal') & (combined_df['route_type']=='rail')].shape[0],
            combined_df[(combined_df['origin_type']=='inland_terminal') & (combined_df['route_type']=='road')].shape[0],
            combined_df[(combined_df['route_type']=='maritime') & (combined_df['dest_type']=='port')].shape[0],
            combined_df[(combined_df['route_type']=='rail') & (combined_df['dest_type']=='port')].shape[0],
            combined_df[(combined_df['route_type']=='road') & (combined_df['dest_type']=='port')].shape[0],
            combined_df[(combined_df['route_type']=='maritime') & (combined_df['dest_type']=='inland_terminal')].shape[0],
            combined_df[(combined_df['route_type']=='rail') & (combined_df['dest_type']=='inland_terminal')].shape[0],
            combined_df[(combined_df['route_type']=='road') & (combined_df['dest_type']=='inland_terminal')].shape[0],
        ]
    )
)])

fig.update_layout(
    title="Portuguese Multimodal Transportation Network Flow",
    height=600,
    font=dict(size=12)
)

# Save to same directory as script
html_output_path = script_dir / 'transportation_flow_sankey.html'
fig.write_html(str(html_output_path))
print(f"\nSankey diagram saved to: {html_output_path}")

# Try to save as PNG
try:
    png_output_path = script_dir / 'transportation_flow_sankey.png'
    fig.write_image(str(png_output_path), width=1200, height=600, scale=2)
    print(f"PNG version saved to: {png_output_path}")
except Exception as e:
    print(f"Note: Could not save PNG version. Install kaleido if needed: pip install kaleido")
    print(f"Error: {e}")

print("\nOpen the HTML file in a web browser for interactive visualization")