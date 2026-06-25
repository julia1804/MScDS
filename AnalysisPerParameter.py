import pandas as pd
import matplotlib.pyplot as plt
import sqlite3

con = sqlite3.connect("energiesParameter.db")
totalEnergyAttentionHeads = pd.read_sql("SELECT * FROM emissions WHERE config LIKE '%attentionHead%'", con)
totalEnergyActivations = pd.read_sql("SELECT * FROM emissions WHERE config LIKE '%activation%'", con)
totalEnergyLayers = pd.read_sql("SELECT * FROM emissions WHERE config LIKE '%layers%'", con)
con.close()

# Statistics
print("\nMean KWh per iteration ATTENTION HEADS:\n",   totalEnergyAttentionHeads.groupby("config")["kwh_per_iteration"].mean())
print("\nMedian KWh per iteration ATTENTION HEADS:\n", totalEnergyAttentionHeads.groupby("config")["kwh_per_iteration"].median())
print("\nStd KWh per iteration ATTENTION HEADS:\n",    totalEnergyAttentionHeads.groupby("config")["kwh_per_iteration"].std())

print("\nMean KWh per iteration ACTIVATIONS:\n",   totalEnergyActivations.groupby("config")["kwh_per_iteration"].mean())
print("\nMedian KWh per iteration ACTIVATIONS:\n", totalEnergyActivations.groupby("config")["kwh_per_iteration"].median())
print("\nStd KWh per iteration ACTIVATIONS:\n",    totalEnergyActivations.groupby("config")["kwh_per_iteration"].std())

print("\nMean KWh per iteration LAYERS:\n",   totalEnergyLayers.groupby("config")["kwh_per_iteration"].mean())
print("\nMedian KWh per iteration LAYERS:\n", totalEnergyLayers.groupby("config")["kwh_per_iteration"].median())
print("\nStd KWh per iteration LAYERS:\n",    totalEnergyLayers.groupby("config")["kwh_per_iteration"].std())


# Boxplot of energy consumption per config
plt.figure(figsize=(12, 6))
config_names = totalEnergyAttentionHeads["config"].unique()
data_per_config = [totalEnergyAttentionHeads[totalEnergyAttentionHeads["config"] == c]["kwh_per_iteration"].values for c in config_names]

plt.boxplot(data_per_config, tick_labels=config_names)
plt.xlabel("Configuration attention heads")
plt.ylabel("KWh per iteration")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("boxplot_attention_heads.png", dpi=300)



plt.figure(figsize=(12, 6))
config_names = totalEnergyActivations["config"].unique()
data_per_config = [totalEnergyActivations[totalEnergyActivations["config"] == c]["kwh_per_iteration"].values for c in config_names]

plt.boxplot(data_per_config, tick_labels=config_names)
plt.xlabel("Configuration activations")
plt.ylabel("KWh per iteration")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("boxplot_activations.png", dpi=300)



plt.figure(figsize=(12, 6))
config_names = totalEnergyLayers["config"].unique()
data_per_config = [totalEnergyLayers[totalEnergyLayers["config"] == c]["kwh_per_iteration"].values for c in config_names]

plt.boxplot(data_per_config, tick_labels=config_names)
plt.xlabel("Configuration layers")
plt.ylabel("KWh per iteration")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("boxplot_layers.png", dpi=300)