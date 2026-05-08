import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("ppo_run_comparison.csv")

# Clean: keep only rows with the columns you need
df = df.dropna(subset=[
    "train_explained_variance_final",
    "train_value_loss_final"
])

# 1. Top 15 runs by final explained variance
top_ev = df.sort_values("train_explained_variance_final", ascending=False).head(15)

plt.figure(figsize=(10, 4))
plt.bar(top_ev["run"], top_ev["train_explained_variance_final"])
plt.xticks(rotation=45)
plt.ylabel("Final explained variance")
plt.title("Top 15 PPO runs by final explained variance")
plt.tight_layout()
plt.show()

# 2. Scatter: value loss vs explained variance
plt.figure(figsize=(6, 5))
plt.scatter(df["train_value_loss_final"], df["train_explained_variance_final"])

for _, row in df.iterrows():
    plt.annotate(row["run"], 
                 (row["train_value_loss_final"], row["train_explained_variance_final"]),
                 fontsize=7)

plt.xlabel("Final value loss")
plt.ylabel("Final explained variance")
plt.title("PPO run comparison")
plt.tight_layout()
plt.show()

# 3. Top 15 lowest final value loss
top_vl = df.sort_values("train_value_loss_final", ascending=True).head(15)

plt.figure(figsize=(10, 4))
plt.bar(top_vl["run"], top_vl["train_value_loss_final"])
plt.xticks(rotation=45)
plt.ylabel("Final value loss")
plt.title("Top 15 PPO runs by lowest final value loss")
plt.tight_layout()
plt.show()