from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

from preprocess import prepare_data
import numpy as np

def train_decision_tree():
    X_train,X_test, y_train, y_test = prepare_data()

    model=DecisionTreeRegressor(
        criterion="squared_error",      #Uses MSE to evaluate potential splits. The tree chooses splits that reduce prediction error.
        max_depth= 5,               #Restricts the tree to a maximum depth of five. This helps control overfitting.
        random_state= 42            #Makes results reproducible.keeping traning and testing data seperate
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae= mean_absolute_error(y_test,y_pred)
    mse=mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Decision Tree Regression Results ---")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    return model

