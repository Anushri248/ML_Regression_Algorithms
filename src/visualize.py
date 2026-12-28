
from pathlib import Path
import matplotlib.pyplot as plt

from data_loader import load_data


# Create a folder to store graphs
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "plots"
PLOT_DIR.mkdir(exist_ok=True)


def plot_target_distribution():

    df = load_data()

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["cnt"],
        bins=30,
        edgecolor="black"
    )

    plt.title("Distribution of Bike Rental Counts")
    plt.xlabel("Total Bike Rentals (cnt)")
    plt.ylabel("Frequency")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "target_distribution.png")
    plt.show()


def plot_actual_vs_predicted(y_actual, y_pred, model_name):

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_actual,
        y_pred,
        alpha=0.5
    )

    # Perfect prediction reference line
    min_value = min(y_actual.min(), y_pred.min())
    max_value = max(y_actual.max(), y_pred.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.title(f"Actual vs Predicted - {model_name}")
    plt.xlabel("Actual Bike Rentals")
    plt.ylabel("Predicted Bike Rentals")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(PLOT_DIR / f"{filename}_actual_vs_predicted.png")
    plt.show()


if __name__ == "__main__":
    plot_target_distribution()
