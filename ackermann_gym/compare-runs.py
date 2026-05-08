from pathlib import Path
import pandas as pd

root = Path("/home/suraj/autonomy_ws/src/ackermann_gym/ppo_tensorboard/extracted_csv")

rows = []

for run_dir in sorted(root.glob("PPO_*")):
    row = {"run": run_dir.name}

    for metric in [
        "train_explained_variance.csv",
        "train_value_loss.csv",
        "train_entropy_loss.csv",
        "train_approx_kl.csv",
        "train_clip_fraction.csv",
    ]:
        path = run_dir / metric
        if path.exists():
            df = pd.read_csv(path)
            if len(df) > 0:
                name = metric.replace(".csv", "")
                row[f"{name}_final"] = df["value"].iloc[-1]
                row[f"{name}_mean"] = df["value"].mean()
                row[f"{name}_max"] = df["value"].max()

    rows.append(row)

summary = pd.DataFrame(rows)
out = root / "ppo_run_comparison.csv"
summary.to_csv(out, index=False)

print(f"Saved comparison to: {out}")
print(summary.tail(10))