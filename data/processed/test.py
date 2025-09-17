import pandas as pd

# Load existing dataset
df = pd.read_parquet("data/processed/conversations.parquet")

# Rename 'label' to 'escalation_label'
df = df.rename(columns={"label": "escalation_label"})

# Save back to parquet
df.to_parquet("data/processed/conversations.parquet", index=False)

print("Renamed 'label' column to 'escalation_label'.")
