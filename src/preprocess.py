from data_loader import load_data
import pandas as pd

#==========================================================
#                 Step 3.  Preprocessing
#==========================================================
def prepare_data():
    df=load_data()

    # Convert date column into datetime format
    df["dteday"] = pd.to_datetime(
        df["dteday"], format="%d-%m-%Y"
    )

    #sort records chronologically(to train on older records -> test on newer records)
    df= df.sort_values(
        ["dteday","hr"]
    ).reset_index(drop=True)

    #select input features
    feature_columns=[
        "season", "yr", "mnth", "hr",
        "holiday", "weekday", "workingday",
        "weathersit", "temp", "atemp",
        "hum", "windspeed"
    ]
    X=df[feature_columns]
    y=df["cnt"]

    # Split using unique dates(combine the same date together) and sort them 
    unique_dates=sorted(df["dteday"].unique())

    #calculating the position where the training period should end(80%)
    split_index= int(len(unique_dates) * 0.8)

    #This date becomes our dividing boundary.
    split_date=unique_dates[split_index]


    #Boolean condition that produces True or False for each row( to include in testing or in traning)
    train_mask = df["dteday"] < split_date      #older records before boundary
    test_mask = df["dteday"] >= split_date      #newer records after boundary


    #selects rows using labels or Boolean conditions.
    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]
    y_train=y.loc[train_mask]
    y_test=y.loc[test_mask]


    print("training features:", X_train.shape)
    print("testing features:", X_test.shape)

    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    print("Training ends:", df.loc[train_mask, "dteday"].max())
    print("Testing starts:", df.loc[test_mask, "dteday"].min())

    return X_train, X_test, y_train, y_test




X_train, X_test, y_train, y_test = prepare_data() 