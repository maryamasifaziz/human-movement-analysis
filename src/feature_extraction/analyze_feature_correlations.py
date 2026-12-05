
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load expanded feature dataset.
df = pd.read_csv(
    "data/processed/expanded_arm_abduction_features.csv"
)

# Select numerical movement features.
feature_columns = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "range_of_motion_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2"
]

# Calculate correlations.
correlation_matrix = df[feature_columns].corr()

# Plot correlation matrix.
fig, ax = plt.subplots(figsize=(12, 9))

image = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(feature_columns)))
ax.set_yticks(range(len(feature_columns)))

ax.set_xticklabels(
    feature_columns,
    rotation=75,
    ha="right"
)

ax.set_yticklabels(feature_columns)

# Display correlation values.
for i in range(len(feature_columns)):
    for j in range(len(feature_columns)):

        ax.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(
    image,
    ax=ax,
    label="Pearson correlation"
)

ax.set_title("Correlation Between Movement Features")

plt.tight_layout()

output_path = Path(
    "outputs/plots/feature_correlation_matrix.png"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

print(f"\nPlot saved to: {output_path}")

