import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Data load
data = pd.read_csv("train.csv")

# 2. Features select
X = data[['OverallQual', 'GrLivArea']]
y = data['SalePrice']

# 3. Missing values fill
X = X.fillna(X.mean())

# 4. Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Model train
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Prediction
y_pred = model.predict(X_test)

# 7. Accuracy
print("Model Accuracy (R2 Score):", r2_score(y_test, y_pred))

# 8. Graph
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("House Price Prediction")
plt.show()