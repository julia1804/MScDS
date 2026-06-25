import scipy.stats as stats
from matplotlib import pyplot as plt
import pandas as pd


prompts = pd.read_csv("promptsCleaned.csv")


mean = prompts["prompt"].apply(len).mean()
median = prompts["prompt"].apply(len).median()
std = prompts["prompt"].apply(len).std()

print("Mean prompt length:", mean)
print("Median prompt length:", median)
print("Standard deviation prompt length:", std)
