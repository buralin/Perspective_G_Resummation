# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# %%
# Data
methods = ["GF($2$)", "CC2", "CCSD", "CCSDT", "CCSDTQ", "$G_0W_0$",'qs$GW$']
mae = [0.807, 0.769, 0.175, 0.041, 0.010, 0.453,0.336]
scaling = [r"$\mathcal{O}(N^5)$", r"$\mathcal{O}(N^5)$", r"$\mathcal{O}(N^6)$", r"$\mathcal{O}(N^8)$", r"$\mathcal{O}(N^{10})$", r"$\mathcal{O}(N^3 - N^4)$", r"$\mathcal{O}(N^4)$"]

# Create figure
fig, ax = plt.subplots(figsize=(8, 5))

# Bar plot
bars = ax.bar(
    methods,
    mae,
    edgecolor="black",
    linewidth=2
)
# Add scaling annotations above bars
for bar, scale in zip(bars, scaling):
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.03,
        scale,
        ha="center",
        va="bottom",
        fontsize=20
    )

# Labels and formatting
ax.set_ylabel("MAE / eV")
ax.set_ylim(0, max(mae) + 0.2)
# Thicker axes
for spine in ax.spines.values():
    spine.set_linewidth(2)
# Thicker ticks
ax.tick_params(width=2, length=6)
# Make x-axis labels bold/thicker
for label in ax.get_xticklabels():
    label.set_fontweight("bold")
    label.set_fontsize(20)
plt.tight_layout()
plt.show()
# %%
data_order = pd.read_csv("QUESTDB-explore-3d8f0b702090.csv")
data_order.head()
data_order_ref = data_order[data_order['Method'] == 'sCI']
data_order_ref_1 = data_order_ref[data_order_ref['State'] == 'IP #1']
data_order_ref_2 = data_order_ref[data_order_ref['State'] == 'IP #2']
data_order_ref_3 = data_order_ref[data_order_ref['State'] == 'IP #3']
data_order_ref_4 = data_order_ref[data_order_ref['State'] == 'IP #4']

data_order_gw =  data_order[data_order['Method'] == 'GW']
data_order_gw_1 =  data_order_gw[data_order_gw['State'] == 'IP #1']
data_order_gw_2 =  data_order_gw[data_order_gw['State'] == 'IP #2']
data_order_gw_3 =  data_order_gw[data_order_gw['State'] == 'IP #3']
data_order_gw_4 =  data_order_gw[data_order_gw['State'] == 'IP #4']

data_order_qsgw =  data_order[data_order['Method'] == 'qsGW']
data_order_qsgw_1 =  data_order_qsgw[data_order_qsgw['State'] == 'IP #1']
data_order_qsgw_2 =  data_order_qsgw[data_order_qsgw['State'] == 'IP #2']
data_order_qsgw_3 =  data_order_qsgw[data_order_qsgw['State'] == 'IP #3']
data_order_qsgw_4 =  data_order_qsgw[data_order_qsgw['State'] == 'IP #4']
# %%
#MAD 
def calc_mad(states,diff):
    return np.sum(np.abs(diff)) / states

values_ref = np.concatenate([
#    np.array(data_order_ref_1['Energy (eV)']),
    np.array(data_order_ref_2['Energy (eV)']),
    np.array(data_order_ref_3['Energy (eV)']),
    np.array(data_order_ref_4['Energy (eV)'])
])
values_gw = np.concatenate([
#    np.array(data_order_gw_1['Energy (eV)']),
    np.array(data_order_gw_2['Energy (eV)']),
    np.array(data_order_gw_3['Energy (eV)']),
    np.array(data_order_gw_4['Energy (eV)'])
])

values_qsgw = np.concatenate([
#    np.array(data_order_qsgw_1['Energy (eV)']),
    np.array(data_order_qsgw_2['Energy (eV)']),
    np.array(data_order_qsgw_3['Energy (eV)']),
    np.array(data_order_qsgw_4['Energy (eV)'])
])

states = len(values_ref)
print(states)
print(calc_mad(states, values_gw - values_ref))
print(calc_mad(states, values_qsgw - values_ref))
# %%
states = len( np.array(data_order_ref_1['Energy (eV)']))
print(states)
print(calc_mad(states, np.array(data_order_gw_1['Energy (eV)']) - np.array(data_order_ref_1['Energy (eV)'])))
print(calc_mad(states, np.array(data_order_qsgw_1['Energy (eV)']) - np.array(data_order_ref_1['Energy (eV)'])))
# %%
methods = ["GF($2$)", "CC2", "CCSD", "CCSDT", "CCSDTQ","$G_0W_0$ ","$G_0W_0$ (1st)", "$G_0W_0$ (rest)", "qs$GW$", 'qs$GW$ (1st)', 'qs$GW$ (rest)']
mae = [0.807, 0.769, 0.175, 0.041, 0.010, 0.453, 0.345, 0.418, 0.336, 0.209, 0.524]
# Create figure
fig, ax = plt.subplots(figsize=(8, 4))

ax.spines['left'].set_linewidth(2.5)
ax.tick_params(axis='both', which='major', length=6, width=1.5, labelsize=14)

ax.spines['top'].set_visible(False)
ax.spines['bottom'].set_linewidth(2.5)
ax.spines['right'].set_visible(False)

# Bar plot
bars = ax.bar(
    methods,
    mae,
    edgecolor="black",
    color='lightgray',
    linewidth=2
)
# Add scaling annotations above bars
for bar in bars:
    height = np.round(bar.get_height(), 2)
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.05,
        f"{height:.2f}",
        ha="center",
        va="bottom",
        fontsize=15,
        bbox=dict(facecolor='none', edgecolor='black')
    )

# Labels and formatting
ax.set_ylabel("MAE / eV")
ax.set_ylim(0, max(mae) + 0.2)
# Thicker axes
for spine in ax.spines.values():
    spine.set_linewidth(2)

# Thicker ticks
ax.tick_params(width=2, length=6)

# Make x-axis labels bold/thicker
for label in ax.get_xticklabels():
    label.set_fontweight("bold")
    label.set_fontsize(20)
    label.set_rotation(90)

plt.tight_layout()
plt.savefig("MAE_Valence_IPs_Bar.pdf")
plt.show()

# %%
