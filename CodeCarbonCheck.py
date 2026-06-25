# https://github.com/huggingface/transformers
# https://huggingface.co/google/gemma-3-1b-it
# https://mlco2.github.io/codecarbon/examples.html
# https://huggingface.co/datasets/fka/prompts.chat

from codecarbon import EmissionsTracker
import scipy.stats as stats
from matplotlib import pyplot as plt

# Load model directly
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import pandas as pd

prompts = pd.read_csv("prompts.csv")

tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")

# UNTRAINED MODEL
config = AutoConfig.from_pretrained("google/gemma-3-1b-it")
modelUntrained = AutoModelForCausalLM.from_config(config)

# TRAINED MODEL
modelTrained = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-it")

models = {
    "untrained": modelUntrained,
    "trained": modelTrained
}

results = []


iterations = 1000

for model_name, model in models.items():
    for i in range(iterations):
        tracker = EmissionsTracker()
        tracker.start()

        messages = [
            {"role": "system", "content": "You give clear answers with an explanation."},
            {"role": "user", "content": prompts['prompt'][i]}
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(**inputs, max_new_tokens=1)
        tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])

        tracker.stop()

        KWh = tracker.final_emissions_data.energy_consumed

        results.append({
            "model": model_name,
            "iteration": i,
            "kwh_per_iteration": KWh
        })

totalEnergy = pd.DataFrame(results)
totalEnergy.to_csv("energyResults.csv", index=False)

mean = totalEnergy.groupby("model")["kwh_per_iteration"].mean()
median = totalEnergy.groupby("model")["kwh_per_iteration"].median()
std = totalEnergy.groupby("model")["kwh_per_iteration"].std()

print("Mean KWh per iteration:", mean)
print("Median KWh per iteration:", median)
print("Standard deviation KWh per iteration:", std)

trainedEnergy = totalEnergy[totalEnergy["model"] == "trained"]["kwh_per_iteration"]
untrainedEnergy = totalEnergy[totalEnergy["model"] == "untrained"]["kwh_per_iteration"]

diff = trainedEnergy- untrainedEnergy
t_stat, t_p_value = stats.ttest_rel(trainedEnergy, untrainedEnergy)
w_stat, w_p_value = stats.wilcoxon(trainedEnergy, untrainedEnergy)


print(f"\n--- Paired t-test ---")
print(f"t-statistic       : {t_stat:.4f}")
print(f"p-value           : {t_p_value:.4e}")
print(f"\n--- Wilcoxon signed-rank (non-parametric) ---")
print(f"W-statistic       : {w_stat:.4f}")
print(f"p-value           : {w_p_value:.4e}")
print("=" * 50)

# Interpret significance
alpha = 0.01
sig = t_p_value < alpha
print(f"\nConclusion (α={alpha}): The difference is"
        f" {'SIGNIFICANT' if sig else 'NOT significant'}.")
if sig:
    direction = "less" if diff.mean() < 0 else "more"
    print(f"The trained model consumes {direction} energy on average.")

# Histogram of differences
plt.hist(diff, bins=40, edgecolor="black", color="steelblue", alpha=0.8)
plt.axvline(diff.mean(), color="red", linestyle="--", label=f"Mean = {diff.mean():.3f}")
plt.axvline(0, color="black", linestyle="-", linewidth=0.8, label="Zero")
plt.set_title("Distribution of Differences")
plt.set_xlabel("Trained − Untrained")
plt.set_ylabel("Count")
plt.legend()
plt.savefig("Histogram.png", dpi=300)

# Q-Q plot to check normality of differences
stats.probplot(diff, dist="norm")
plt.set_title("Q-Q Plot of Differences")
plt.savefig("QQPlot.png", dpi=300)

# Box plot comparison
plt.boxplot([trainedEnergy, untrainedEnergy], labels=["Trained", "Untrained"], patch_artist=True,
                boxprops=dict(facecolor="steelblue", alpha=0.7))
plt.set_title("Energy Consumption by Model")
plt.set_ylabel("Energy")
plt.tight_layout()
plt.savefig("BoxPlot.png", dpi=300)

# Plot
plt.figure(figsize=(6.8, 4.2))
plt.plot(totalEnergy[totalEnergy["model"] == "trained"]["iteration"], trainedEnergy, label="Trained")
plt.plot(totalEnergy[totalEnergy["model"] == "untrained"]["iteration"], untrainedEnergy, label="Untrained")
plt.xlabel('iteration')
plt.ylabel('KWh per iteration')
plt.legend()
plt.savefig("plotEnergy.png", dpi=300)