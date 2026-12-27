from pathlib import Path
import pandas as pd

def load_data():
    project_root = Path(__file__).resolve().parent.parent

    file_path= project_root / "data" / "hour.csv"

    df= pd.read_csv(file_path)

    print("dataset loaded successfully!")
    print("dataset shape:",df.shape)

    return df

#==========================================================
#                 Step 1.  Load data
#==========================================================
df = load_data()

#==========================================================
#                 Step 2.  EDA
#==========================================================
print(df.info())
print(df.describe())

print('\n--- MISSING VALUES ---')
print(df.isnull().sum())
print('\n--- DUPLICATES ---')
print(df.duplicated().sum())
print('\n--- STATISTICS ---')
print(df.describe().round(2))
print('\n--- UNIQUE VALUES ---')
print(df.nunique())