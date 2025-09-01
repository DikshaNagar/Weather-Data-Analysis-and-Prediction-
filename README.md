# Weather-Data-Analysis-and-Prediction-
#Weather Data Analysis and Prediction  Analyze historical weather data and predict future temperature trends. Useful for working with time series data and basic regression techniques.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load historical weather data
data = pd.read_csv('weather_data.csv')

# Preprocess data
data['date'] = pd.to_datetime(data['date'])
data.set_index('date', inplace=True)

# Perform EDA
plt.figure(figsize=(10,6))
plt.plot(data.index, data['temperature'])
plt.xlabel('Date')
plt.ylabel('Temperature')
plt.title('Temperature Trend')
plt.show()

# Split data into training and testing sets
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

# Train ARIMA model
model = ARIMA(train_data['temperature'], order=(1,1,1))
model_fit = model.fit()

# Make predictions
predictions = model_fit.predict(start=test_data.index[0], end=test_data.index[-1])

# Evaluate model performance
mae = mean_absolute_error(test_data['temperature'], predictions)
print(f'MAE: {mae:.2f}')

# Train linear regression model
X = np.arange(len(train_data)).reshape(-1, 1)
y = train_data['temperature'].values
model = LinearRegression()
model.fit(X, y)

# Make predictions
predictions = model.predict(np.arange(len(test_data)).reshape(-1, 1))

# Evaluate model performance
mae = mean_absolute_error(test_data['temperature'], predictions)
print(f'MAE: {mae:.2f}')
