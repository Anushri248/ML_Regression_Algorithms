from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import prepare_data

import numpy as np
from visualize import plot_actual_vs_predicted

def train_decision_tree():

    X_train, X_test, y_train, y_test = prepare_data()

    model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

  #step : plot the actual vs predicated graph
    plot_actual_vs_predicted(
    y_test,
    y_pred,
    "Decision Tree"
    )

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Decision Tree Regression Results ---")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    return model


if __name__ == "__main__":
    train_decision_tree()