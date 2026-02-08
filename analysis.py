import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

FILE_PATH = 'sales_data.csv'

try:
    data = pd.read_csv(FILE_PATH, encoding='latin1')
    print("Data loaded successfully.")
except Exception as e:
    print(f"Error while loading the data from the sales_data.csv file: {e} ")


# print the first 5 rows
print('First 5 rows of the dataset:\n')
print(data.head())

# print the dataset information
print('\nDataset information:\n')
print(data.info())

# print the dataset shape in rows and columns
print('\nDataset shape (rows, columns):\n')
print(data.shape)

# ---------------------- check for missing values ----------------------
print('Missing values')
print(data.isnull().sum())

print('\n Duplicated Rows:', data.duplicated().sum())

# ---------------------- professional data cleaning ----------------------

# fill numeric columns with median
numeric_cols = data.select_dtypes(include=[np.number]).columns # this will select all the numeric columns in the dataset

for col in numeric_cols:
    median_value = data[col].median()
    data[col].fillna(median_value)
    
# fill categorical columns with mode
categorical_cols = data.select_dtypes(include=['object']).columns # this will select all the categorical columns in the dataset

for col in categorical_cols:
    mode_value = data[col].mode()[0]
    data[col].fillna(mode_value)
    
data = data.drop_duplicates()

print("\nData cleaning completed. Missing values filled and duplicates removed.")

# ---------------------- verify the cleaning process ----------------------
print('\nMissing values after cleaning:')
print(data.isnull().sum())  

print('\nNew shape:', data.shape)

# ---------------------- feature engineering ----------------------

# Convert date
data["ORDERDATE"] = pd.to_datetime(data["ORDERDATE"], errors="coerce")

# Extract time features
data["Year"] = data["ORDERDATE"].dt.year
data["Month"] = data["ORDERDATE"].dt.month
data["Day"] = data["ORDERDATE"].dt.day

print("\n New Columns Added: Year, Month, Day")

# ---------------------- Business KPI ----------------------

total_sales = data["SALES"].sum()
avg_order = data["SALES"].mean()
max_order = data["SALES"].max()
total_customers = data["CUSTOMERNAME"].nunique()

print("\n BUSINESS METRICS")
print("----------------------")
print(" Total Sales:", round(total_sales, 2))
print(" Average Order:", round(avg_order, 2))
print(" Highest Order:", round(max_order, 2))
print(" Total Customers:", total_customers)

# ---------------------- Customer analysis ----------------------

top_customers = (
    data.groupby("CUSTOMERNAME")["SALES"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\n Top 10 Customers:")
print(top_customers)

# ---------------------- Product analysis ----------------------

top_products = (
    data.groupby("PRODUCTLINE")["SALES"]
    .sum()
    .sort_values(ascending=False)
)

print("\n Product Performance:")
print(top_products)

# ---------------------- Monthly sales trend ----------------------

monthly_sales = data.groupby("Month")["SALES"].sum()

print("\n Monthly Sales:")
print(monthly_sales)

# ---------------------- Visualization: Monthly Sales -----------------------

plt.figure()
monthly_sales.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.show()

# ---------------------- Visualization: Top 10 Customers -----------------------

plt.figure()
top_customers.plot(kind="bar")
plt.title("Top 10 Customers")
plt.xlabel("Customer")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.show()

# ---------------------- Visualization: Product Lines -----------------------

plt.figure()
top_products.plot(kind="barh")
plt.title("Sales by Product Line")
plt.xlabel("Sales")
plt.ylabel("Product Line")
plt.show()

# ---------------------- Save the clean data -----------------------

data.to_csv("cleaned_sales_data.csv", index=False)

print("\n Cleaned data saved as cleaned_sales_data.csv")