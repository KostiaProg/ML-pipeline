import pandas as pd
from scipy.stats import chi2_contingency

# Get data
fraud_path = "D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/fraud.csv"
car_sales_path = "D:/Code/Code/Languages/Python/AI_ML/Actual Projects/ML Pipeline/ML-pipeline/data/car_sales.csv"

fraud_df = pd.read_csv(fraud_path)
car_sales_df = pd.read_csv(car_sales_path)

# find missing values
print("FRAUD MISSING VALS")
print(fraud_df.isnull().sum())
print("\CAR SALES MISSING VALS")
print(car_sales_df.isnull().sum())

# find class imbalance (if classifier)
print("\nIMBALANCE FRAUD CHECK")
print(fraud_df["Class"].value_counts())

# create bins for km and price
print(f"\nMAX KM: {car_sales_df["Odometer (KM)"].max()}")
bins_km = [0, 10000, 25000, 50000, 75000, 100000, 125000, 150000, 175000, 200000, 225000, 250000, 275000, 300000,]
labels_km = [0, 10000, 25000, 50000, 75000, 100000, 125000, 150000, 175000, 200000, 225000, 250000, 275000]
car_sales_df["Odometer (KM)"] = pd.to_numeric(pd.cut(car_sales_df["Odometer (KM)"], bins=bins_km, labels=labels_km, right=True, include_lowest=True))

print(f"MAX PRICE: {car_sales_df["Price"].max()}")
bins_price = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000]
labels_price = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000]
car_sales_df["Price"] = pd.to_numeric(pd.cut(car_sales_df["Price"], bins=bins_price, labels=labels_price, right=True, include_lowest=True))

# Check for corelation of some rows with other
print("\nCHECK CORRELATION")
# print(car_sales_df.groupby(["Price"], as_index=False)["Make"].agg(pd.Series.mode))
# print(car_sales_df['Make'].corr(car_sales_df["Price"], method='spearman')) # Null
# print(car_sales_df.groupby('Make')[["Odometer (KM)", "Price"]].corr(method='spearman').unstack()["Odometer (KM)", "Price"]) # There is some correlation, so let it be alternative

# print(car_sales_df.groupby(["Make"], as_index=False)["Colour"].agg(pd.Series.mode)) # Null - it's usually white, the make doesn't matter 

# print(car_sales_df.groupby(["Price"], as_index=False)["Odometer (KM)"].mean()) # There is some correlation, so let it be alternative

# print(car_sales_df.groupby(["Make"], as_index=False)["Doors"].mean())
# print(car_sales_df['Doors'].corr(car_sales_df["Make"], method='spearman')) # Null - it's usually 4, the make doesn't matter 

# print(car_sales_df.groupby(["Odometer (KM)", "Make"], as_index=False)["Price"].mean())
# print(car_sales_df.groupby('Price')[["Odometer (KM)", "Make"]].corr(method='spearman').unstack()["Odometer (KM)", "Make"]) # More like null
# print(car_sales_df['Price'].corr(car_sales_df["Odometer (KM)"], method='spearman')) # like some lines higher, compare with Odometer (KM)