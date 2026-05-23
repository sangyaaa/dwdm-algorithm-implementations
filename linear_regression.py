import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

!wget -q https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv -O tips.csv

data = pd.read_csv('tips.csv')

print("Columns in the dataset:", data.columns)

print("Do you want to view top five data tuples of Dataset?")
choice = input()

if choice == 'yes':
    print(data.head())

X = data[['total_bill']]
y = data[['tip']]

plt.scatter(X, y)
plt.title("Dataset")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=1
)

model = LinearRegression().fit(X_train, y_train)

print("Slope:", model.coef_[0][0])
print("Intercept:", model.intercept_[0])

y_pred = model.predict(X_test)

print("Do you want to view Evaluation result of model?")
choice = input()

if choice == 'yes':
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color="red", label="Predicted")
plt.legend()
plt.title("Linear Regression Result")
plt.show()