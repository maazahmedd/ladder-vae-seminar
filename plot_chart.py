import matplotlib.pyplot as plt
import seaborn as sns

# --- DATA ---
layers = ['Layer 0', 'Layer 1', 'Layer 2', 'Layer 3', 'Layer 4']
# Baseline
kl_baseline = [17.0, 5.9, 5.4, 2.8, 0.5]
# No BN
kl_no_bn = [21.8, 1.5, 5.7, 2.4, 0.0005]
# No Warm-up
kl_no_warmup = [36.3, 0.04, 0.02, 0.004, 0.0007]
# No Both
kl_no_both = [34.6, 0.02, 0.01, 0.003, 0.0004]

# --- PLOTTING SETUP ---
plt.figure(figsize=(10, 6))
sns.set_style("white")

# --- PLOT LINES ---

# No Warm-up (light blue, thick background line)
l_blue, = plt.plot(layers, kl_no_warmup, marker='^', markersize=8, linewidth=5, 
         color='#3498db', alpha=0.5)

# No Both (grey, thin dashed line)
l_grey, = plt.plot(layers, kl_no_both, marker='x', markersize=6, linewidth=2, 
         color='#555555', linestyle='--')

# No BN (orange)
l_orange, = plt.plot(layers, kl_no_bn, marker='s', markersize=7, linewidth=2.5, 
         color='#e67e22')

# Baseline (green)
l_green, = plt.plot(layers, kl_baseline, marker='o', markersize=8, linewidth=3, 
         color='#008b74')


# --- AESTHETICS ---
sns.despine() # Remove top and right borders

# Horizontal Grid Lines ONLY
plt.grid(axis='y', linestyle='--', alpha=0.5, color='grey') 

# Labels
plt.ylabel('KL Divergence (nats)', fontsize=11, fontweight='bold')
plt.xlabel('Hierarchy Depth', fontsize=11, fontweight='bold')

# --- LEGEND ---
legend_handles = [l_green, l_blue, l_orange, l_grey]
legend_labels = ['BN + WU', 'No WU (BN only)', 'No BN (WU only)', 'No BN + No WU']

plt.legend(handles=legend_handles, labels=legend_labels, 
           fontsize=10, loc='upper right', frameon=False)

plt.tight_layout()
plt.show()