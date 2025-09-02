# Import libraries
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Create the dataset
data = {
    'TV': [1, 2, 4, 7, 9, 11, 15],
    'Sales': [2, 4, 6, 9, 12, 34, 45]
}
df = pd.DataFrame(data)

# Define independent variable (X) and dependent variable (Y)
X = df['TV']
Y = df['Sales']

# Add a constant term to allow statsmodels to calculate the intercept
X = sm.add_constant(X)

# Fit the Ordinary Least Squares (OLS) regression model
model = sm.OLS(Y, X).fit()

# Print the model summary (includes coefficients, R-squared, p-values, etc.)
print(model.summary())

# Plot actual data points and the fitted regression line
plt.figure(figsize=(8, 5))
plt.scatter(df['TV'], df['Sales'], color='blue', label='Actual Data')
plt.plot(df['TV'], model.predict(X), color='red', label='Fitted Line')
plt.title("Linear Regression: Sales vs TV Advertising Budget")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.show()
