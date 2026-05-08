from pathlib import Path
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Change this if needed
log_root = Path("/home/suraj/autonomy_ws/src/ackermann_gym/ppo_tensorboard")
output_root = log_root / "extracted_csv"
output_root.mkdir(exist_ok=True)

# Find PPO folders
run_dirs = sorted([p for p in log_root.iterdir() if p.is_dir() and p.name.startswith("PPO_")])

print(f"Found {len(run_dirs)} PPO runs")

summary_rows = []

for run_dir in run_dirs:
    event_files = list(run_dir.rglob("events.out.tfevents.*"))

    if not event_files:
        print(f"No event file found in {run_dir.name}")
        continue

    # Use newest event file if multiple exist
    event_file = max(event_files, key=lambda p: p.stat().st_mtime)

    ea = EventAccumulator(str(event_file))
    ea.Reload()

    scalar_tags = ea.Tags().get("scalars", [])

    run_output = output_root / run_dir.name
    run_output.mkdir(exist_ok=True)

    print(f"\nExtracting {run_dir.name}")
    print(f"Tags: {scalar_tags}")

    for tag in scalar_tags:
        events = ea.Scalars(tag)

        df = pd.DataFrame({
            "wall_time": [e.wall_time for e in events],
            "step": [e.step for e in events],
            "value": [e.value for e in events],
        })

        safe_tag = tag.replace("/", "_")
        csv_path = run_output / f"{safe_tag}.csv"
        df.to_csv(csv_path, index=False)

        # Store final value for summary
        if len(df) > 0:
            summary_rows.append({
                "run": run_dir.name,
                "tag": tag,
                "final_step": df["step"].iloc[-1],
                "final_value": df["value"].iloc[-1],
                "max_value": df["value"].max(),
                "min_value": df["value"].min(),
                "mean_value": df["value"].mean(),
            })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(output_root / "summary.csv", index=False)

print(f"\nDone. Extracted logs saved to:")
print(output_root)
print("Summary saved as summary.csv")