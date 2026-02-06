import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import matplotlib.colors as mcolors

# --- DATA ENTRY ---
# Per-layer KL divergence (nats) for each model
data_layers = np.array([
    [17.0494, 5.9411, 5.3619, 2.8234, 0.5087],  # 5-Layer LVAE
    [22.8126, 7.8055, 4.1916, 0.0035, 0.0004],  # 5-Layer Standard VAE
    [34.9337, 0.0,    0.0,    0.0,    0.0]       # 1-Layer VAE
])

# Compute total KL per model (only sum existing layers)
totals = np.array([
    data_layers[0].sum(),  # 5-Layer LVAE: all 5 layers
    data_layers[1].sum(),  # 5-Layer Standard VAE: all 5 layers
    data_layers[2, 0],     # 1-Layer VAE: only layer 0
]).reshape(-1, 1)

# Append total column
data = np.hstack([data_layers, totals])

models = ['5-Layer LVAE', '5-Layer Standard VAE', '1-Layer VAE']
layers = ['Layer 0 (Bottom)', 'Layer 1', 'Layer 2', 'Layer 3', 'Layer 4 (Top)', 'Total']

# --- CUSTOM ANNOTATIONS ---
annot_labels = np.empty_like(data, dtype=object)

# Default: format all values to 2 decimal places
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        annot_labels[i, j] = f"{data[i, j]:.2f}"

# Override: 1-Layer VAE upper layers (columns 1-4) show "-"
annot_labels[2, 1:5] = "-"

# --- PLOTTING ---
plt.figure(figsize=(12, 5))
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

# Power Norm for visibility (Gamma=0.5)
norm = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=35)

ax = sns.heatmap(data, 
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            norm=norm,
            xticklabels=layers, yticklabels=models,
            linewidths=1, linecolor='black',
            annot_kws={"size": 13, "weight": "bold"},
            cbar_kws={'label': 'KL Divergence (nats)'})

# --- LABELS ---
plt.xlabel('Hierarchy Depth', fontsize=12, fontweight='bold')
plt.yticks(rotation=0, fontsize=11) 
plt.xticks(fontsize=11)

plt.tight_layout()
plt.show()
