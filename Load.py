from pathlib import Path
import pandas as pd

path = Path(__file__).parent / "MiningProcess_Flotation_Plant_Database.csv"
df = pd.read_csv(path, decimal=",", parse_dates=["date"])

pd.set_option("display.max_columns", None)   # show every column
pd.set_option("display.width", 200)
print(df.head())
