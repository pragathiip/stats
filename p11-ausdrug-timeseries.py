# Load the libraries
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Load the dataset
df = pd.read_csv("C:\\Users\\Dell\\Downloads\\AusAntidiabeticDrug.csv", parse_dates=['ds'])

# Set 'ds' as the index and set frequency to Month Start
df.set_index('ds', inplace=True)
df.index.freq = 'MS'

# Create and fit a time series forecasting model
model = ExponentialSmoothing(
    df['y'],
    trend='add',
    seasonal='add',
    seasonal_periods=12
).fit()

# Forecast the next 24 months
forecast = model.forecast(24)

# Plot the graph
plt.plot(df.index, df['y'], label='Observed', color='blue')
plt.plot(model.fittedvalues.index, model.fittedvalues, label='Fitted', color='red')
plt.plot(forecast.index, forecast, label='Forecast', color='green')
plt.legend()
plt.title("Monthly Drug Sales in Australia")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()
