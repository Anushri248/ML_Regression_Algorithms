from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from preprocess import prepare_data
import numpy as np
from visualize import plot_actual_vs_predicted

def train_linear_regression():

    #step 1. Get tranining and testing data
    X_train, X_test, y_train, y_test = prepare_data()

    #step 2. Create linear regression model
    model=LinearRegression()

    #step 3. Train the model    ---Learns patterns from training data.
    model.fit(X_train,y_train)

    
    #step 4 predict bike rental demand
    y_pred= model.predict(X_test)

    #step : plot the actual vs predicated graph
    plot_actual_vs_predicted(
    y_test,
    y_pred,
    "Linear Regression"
    )

     # Step 5: Evaluate the model
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Linear Regression Results ---")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    return model
