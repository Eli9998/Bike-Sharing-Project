import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
#Load dataset
DSTable = pd.read_csv("hour.csv")
print("Dataset Shape (Rows, Columns):", DSTable.shape)
print("\nMissing Values:\n", DSTable.isnull().sum())
#Visuals
plt.figure(figsize=(7, 4))
plt.hist(DSTable["cnt"], bins=30, color="skyblue", edgecolor="black")
plt.title("Distribution of Hourly Bike Rentals")
plt.xlabel("Total Bike Rentals per Hour (cnt)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("chart1_distribution.png")
plt.show()
hrlyavg = DSTable.groupby("hr")["cnt"].mean()
plt.figure(figsize=(7, 4))
plt.plot(hrlyavg.index, hrlyavg.values, marker="o", color="green")
plt.title("Average Bike Rentals by Hour of the Day")
plt.xlabel("Hour of Day (0 = Midnight, 23 = 11 PM)")
plt.ylabel("Average Rentals")
plt.xticks(range(0, 24, 2))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("chart2_hourly_trend.png")
plt.show()
#Preprocessing
X = DSTable.drop(["instant", "dteday", "casual", "registered", "cnt"], axis=1)
y = DSTable["cnt"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#Model 1 -> Linear Regression
lrm = LinearRegression()
lrm.fit(X_train, y_train)
lrp = lrm.predict(X_test)
print("\n--- Linear Regression Results ---")
print("R2 Score:", round(r2_score(y_test, lrp), 4))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, lrp), 4))
#Model 2 -> Decision Tree Regressor
dtm = DecisionTreeRegressor(max_depth=8, random_state=42)
dtm.fit(X_train, y_train)
dtp = dtm.predict(X_test)
print("\n--- Decision Tree Results ---")
print("R2 Score:", round(r2_score(y_test, dtp), 4))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, dtp), 4))
