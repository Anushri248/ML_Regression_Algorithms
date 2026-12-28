from pathlib import Path
import matplotlib.pyplot as plt

# Import the function to load our dataset
# (Note: Change to 'from src.data_loader import load_data' if running via 'python -m src.visualize')
from data_loader import load_data


# Set up the main project folder path and create a 'plots' directory if it doesn't exist
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = PROJECT_ROOT / "plots"
PLOT_DIR.mkdir(exist_ok=True)


def plot_target_distribution():
    """Plots a histogram showing the overall distribution of total bike rentals."""
    
    # Load the dataset into a DataFrame
    df = load_data()

    # Set the size of the chart (width=10, height=5)
    plt.figure(figsize=(10, 5))

    # Create a histogram for the target column 'cnt' (total rentals)
    plt.hist(
        df["cnt"],
        bins=30,
        edgecolor="black"
    )

    # Add title and axis labels to make the chart readable
    plt.title("Distribution of Bike Rental Counts")
    plt.xlabel("Total Bike Rentals (cnt)")
    plt.ylabel("Frequency")

    # Add light horizontal grid lines and adjust spacing so labels don't get cut off
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    # Save the chart as a PNG image in the plots folder, then display it
    plt.savefig(PLOT_DIR / "target_distribution.png")
    plt.show()


def plot_actual_vs_predicted(y_actual, y_pred, model_name):
    """Creates a scatter plot comparing actual rental counts against model predictions."""
    
    # Set the size of the scatter plot
    plt.figure(figsize=(8, 6))

    # Plot actual values on the X-axis and predicted values on the Y-axis
    # alpha=0.5 makes overlapping points slightly transparent
    plt.scatter(
        y_actual,
        y_pred,
        alpha=0.5
    )

    # Find the lowest and highest values to draw a diagonal reference line
    min_value = min(y_actual.min(), y_pred.min())
    max_value = max(y_actual.max(), y_pred.max())

    # Draw a dashed line representing 100% accurate predictions (where actual == predicted)
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Perfect Prediction"
    )

    # Add dynamic title using the model's name and label both axes
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.xlabel("Actual Bike Rentals")
    plt.ylabel("Predicted Bike Rentals")

    # Show the legend, add a light grid, and optimize layout spacing
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Format the model name (e.g., "Linear Regression" -> "linear_regression") for a clean filename
    filename = model_name.lower().replace(" ", "_")
    
    # Save the plot image and display it on screen
    plt.savefig(PLOT_DIR / f"{filename}_actual_vs_predicted.png")
    plt.show()


# Only run this function if this file is executed directly (not when imported into another file)
if __name__ == "__main__":
    plot_target_distribution()
