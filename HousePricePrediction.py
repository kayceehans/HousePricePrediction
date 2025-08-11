import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Generate/Load Data (Simulated House Price Data) ---
# In a real scenario, you'd load from a file:
# df = pd.read_csv('house_prices.csv')

# Let's create a simple dataset where house price depends on size
np.random.seed(42) # for reproducibility

# House sizes in square feet (features)
X = np.random.rand(100, 1) * 2000 + 500 # Sizes between 500 and 2500 sq ft

# House prices (target variable) - Base price + size effect + some noise
y = 50 * X + np.random.randn(100, 1) * 50000 + 100000 # price = 50*size + noise + base

# Convert to a Pandas DataFrame for better handling
df = pd.DataFrame({'Size_sqft': X.flatten(), 'Price': y.flatten()})

print("First 5 rows of the dataset:")
print(df.head())
print("\nDataset Info:")
df.info()

# --- 2. Explore Data (Optional but Recommended) ---
plt.figure(figsize=(10, 6))
plt.scatter(df['Size_sqft'], df['Price'], alpha=0.7)
plt.title('House Price vs. Size (Simulated Data)')
plt.xlabel('House Size (Sq. Ft.)')
plt.ylabel('House Price ($)')
plt.grid(True)
plt.show()

# --- 3. Prepare Data ---
# Separate features (X) and target (y)
X = df[['Size_sqft']] # Features must be a 2D array or DataFrame
y = df['Price']      # Target can be a 1D array or Series

# Split data into training and testing sets
# train_size=0.8 means 80% for training, 20% for testing
# random_state for reproducibility
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# --- 4. Choose and Train Model ---
# Initialize the Linear Regression model
model = LinearRegression()

# Train the model using the training data
print("\nTraining the Linear Regression model...")
model.fit(X_train, y_train)
print("Model training complete.")

# Print the model's coefficients
print(f"\nModel Coefficient (Slope): {model.coef_[0]:.2f}") # How much price changes per sqft
print(f"Model Intercept: {model.intercept_:.2f}") # Base price when size is 0 (theoretical)

# --- 5. Make Predictions ---
# Make predictions on the test set
y_pred = model.predict(X_test)

print("\nFirst 5 actual vs. predicted prices on test set:")
for i in range(5):
    print(f"Actual: ${y_test.iloc[i]:,.2f}, Predicted: ${y_pred[i]:,.2f}")

# --- 6. Evaluate Model ---
# Calculate Mean Squared Error (MSE)
# This measures the average of the squares of the errors—the average squared difference between the estimated values and the actual value.
mse = mean_squared_error(y_test, y_pred)
print(f"\nMean Squared Error (MSE): ${mse:,.2f}")

# Calculate R-squared (R2) score
# This represents the proportion of the variance in the dependent variable that is predictable from the independent variable(s).
# A higher R2 (closer to 1) indicates a better fit.
r2 = r2_score(y_test, y_pred)
print(f"R-squared (R2) Score: {r2:.2f}")

# Visualize the regression line
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, alpha=0.7, label='Actual Prices (Test Set)')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line (Predicted Prices)')
plt.title('Linear Regression: Actual vs. Predicted House Prices')
plt.xlabel('House Size (Sq. Ft.)')
plt.ylabel('House Price ($)')
plt.legend()
plt.grid(True)
plt.show()

# --- Making a prediction for a new, unseen house ---
new_house_size = np.array([[1800]]) # A new house of 1800 sq ft
predicted_price = model.predict(new_house_size)
print(f"\nPredicted price for a {new_house_size[0][0]} sq ft house: ${predicted_price[0]:,.2f}")
