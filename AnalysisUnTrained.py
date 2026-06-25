from matplotlib import pyplot as plt
import scipy.stats as stats
import pandas as pd

totalEnergy = pd.read_csv("energyResults.csv")

mean = totalEnergy.groupby("model")["kwh_per_iteration"].mean()
median = totalEnergy.groupby("model")["kwh_per_iteration"].median()
std = totalEnergy.groupby("model")["kwh_per_iteration"].std()

print("Mean KWh per iteration:", mean)
print("Median KWh per iteration:", median)
print("Standard deviation KWh per iteration:", std)

trainedEnergy = totalEnergy[totalEnergy["model"] == "trained"]["kwh_per_iteration"].to_numpy()
untrainedEnergy = totalEnergy[totalEnergy["model"] == "untrained"]["kwh_per_iteration"].to_numpy()

diff = trainedEnergy - untrainedEnergy
w_stat, w_p_value = stats.wilcoxon(trainedEnergy, untrainedEnergy)
s_stat, s_p_value = stats.shapiro(diff)

print(f"\n--- Shapiro-Wilk test for normality ---")
print(f"S-statistic       : {s_stat:.4f}")
print(f"p-value           : {s_p_value:.4e}")
print("=" * 50)
print(f"\n--- Wilcoxon signed-rank (non-parametric) ---")
print(f"W-statistic       : {w_stat:.4f}")
print(f"p-value           : {w_p_value:.4e}")
print(f"differences mean   : {diff.mean():.3f}")


# Histogram of differences
plt.hist(diff, edgecolor="black", color="steelblue", bins=150)
plt.title("Distribution of Differences")
plt.xlabel("Trained − Untrained")
plt.ylabel("Count")
plt.show()


# Box plot
plt.boxplot([trainedEnergy, untrainedEnergy], labels=["Trained", "Untrained"], patch_artist=True,
                boxprops=dict(facecolor="steelblue", alpha=0.7))
plt.title("Energy Consumption by Model")
plt.ylabel("Energy")
plt.tight_layout()
plt.show()

# Plot
plt.figure(figsize=(6.8, 4.2))
plt.plot(totalEnergy[totalEnergy["model"] == "trained"]["iteration"], trainedEnergy, label="Trained")
plt.plot(totalEnergy[totalEnergy["model"] == "untrained"]["iteration"], untrainedEnergy, label="Untrained")
plt.xlabel('iteration')
plt.ylabel('KWh per iteration')
plt.legend()
plt.show()
