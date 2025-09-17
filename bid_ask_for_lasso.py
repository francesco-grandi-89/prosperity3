import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso
import matplotlib.cm as cm
from statsmodels.graphics.tsaplots import plot_acf


# Load the CSV file with the semicolon delimiter
data = pd.read_csv('../../data/DIFF_RESIN_DIFF_KELP/6fe9c6c4-3fc9-4611-a1b6-8baa23fe1156.csv', delimiter=';')

# Filter the data for the product "KELP"
kelp_data = data[data['product'] == 'KELP']

# Extract the bid and ask prices as a NumPy array
bid_prices_array = kelp_data[['bid_price_1', 'bid_price_2', 'bid_price_3']].to_numpy()
ask_prices_array = kelp_data[['ask_price_1', 'ask_price_2', 'ask_price_3']].to_numpy()

# Extract the bid and ask volumess as a NumPy array
bid_volumes_array = kelp_data[['bid_volume_1', 'bid_volume_2', 'bid_volume_3']].to_numpy()
ask_volumes_array = kelp_data[['ask_volume_1', 'ask_volume_2', 'ask_volume_3']].to_numpy()

# Extract the PnL values as a NumPy array
PnL_array = kelp_data['profit_and_loss'].to_numpy()

# Extract the mid price and timestamp values as NumPy arrays
mid_price_array = kelp_data['mid_price'].to_numpy()
timestamp_array = kelp_data['timestamp'].to_numpy()

# Convert timestamp strings to datetime objects (adjust the format if necessary)
timestamps = pd.to_datetime(timestamp_array)

# Compute the differences between subsequent mid prices
mid_price_diff = np.diff(mid_price_array)

# Plot mid price difference vs timestamp
plt.figure(figsize=(10, 6))
plt.plot(timestamps[1:], mid_price_diff, label='Mid Price diff', marker='o', linestyle='-', color='black')
plt.xlabel('Timestamp')
plt.ylabel('Mid Price Difference')
plt.title('Mid Price Difference vs Timestamp for KELP')
plt.legend()
plt.tight_layout()
plt.show()

# Standardize mid_price_diff: subtract the mean and divide by the standard deviation
mean = np.mean(mid_price_diff)
std  = np.std(mid_price_diff)
print('MEAN', mean)
print('STD', std)
mid_price_diff = (mid_price_diff - mean) / std

# Plot mid price vs timestamp
plt.figure(figsize=(10, 6))
plt.plot(timestamps, mid_price_array, label='Mid Price', marker='o', linestyle='-')
plt.xlabel('Timestamp')
plt.ylabel('Mid Price')
plt.title('Mid Price vs Timestamp for KELP')
plt.legend()
plt.tight_layout()
plt.show()

# Plot mid price difference vs timestamp
plt.figure(figsize=(10, 6))
plt.plot(timestamps[1:], mid_price_diff, label='Mid Price diff', marker='o', linestyle='-', color='black')
plt.xlabel('Timestamp')
plt.ylabel('Mid Price Difference Rescaled')
plt.title('Mid Price Difference Rescaled vs Timestamp for KELP')
plt.legend()
plt.tight_layout()
plt.show()



# ----------------------------
# Lasso Regression: Cycle over Lag and Alpha Parameters with Cost Computation (without regularization)
# ----------------------------

# Define a range of lag values to test, e.g., from 2 to 5
lag_min = 1
lag_max = 10
lag_step = 1
lag_values = list(range(lag_min, lag_max, lag_step))


#plt.figure(figsize=(10, 6))
plot_acf(mid_price_diff, lags=lag_max)  # Adjust lags as needed
plt.title(f'Autocorrelation of mid_price_diff for Lag = {lag_max}')
plt.show()



# Define alpha values from roughly 0.01 to 1 with increments of 0.03
alphas = np.logspace(-3, -1.25, num=30)
#alphas = np.arange(0.00001, 0.3, 0.00003)

# Dictionaries to store cost values for each lag
train_costs_dict = {}
val_costs_dict = {}
test_costs_dict = {}

# Loop over lag values
for lag in lag_values:
    # Create lag features from mid_price_diff using the current lag value.
    X = []
    y = []
    for i in range(lag, len(mid_price_diff)):
        X.append(mid_price_diff[i - lag:i])
        y.append(mid_price_diff[i])
    X = np.array(X)
    y = np.array(y)
    
    # Sequentially split the data preserving time order: train (60%), validation (20%), test (20%)
    n_samples = X.shape[0]
#    print('lag',lag)
#    print('n_samples',n_samples)
    test_end = int(0.2 * n_samples)
    train_end = int(0.8 * n_samples)
    
    X_test = X[:test_end]
    y_test = y[:test_end]

    X_train = X[test_end:train_end]
    y_train = y[test_end:train_end]
    
    X_val = X[train_end:]
    y_val = y[train_end:]
    
    # Lists to store cost values for this lag
    train_costs = []
    val_costs = []
    test_costs = []
    
    # Loop over alphas for the current lag
    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=100000)
        lasso.fit(X_train, y_train)
        
        # Predict on training, validation, and test sets
        y_train_pred = lasso.predict(X_train)
        y_val_pred = lasso.predict(X_val)
        y_test_pred = lasso.predict(X_test)
        
        # Compute cost (mean squared error term) without the regularization term
        n_train = len(y_train)
        n_val = len(y_val)
        n_test = len(y_test)
        cost_train = (1 / (2 * n_train)) * np.sum((y_train - y_train_pred) ** 2)
        cost_val = (1 / (2 * n_val)) * np.sum((y_val - y_val_pred) ** 2)
        cost_test = (1 / (2 * n_test)) * np.sum((y_test - y_test_pred) ** 2)
        
        train_costs.append(cost_train)
        val_costs.append(cost_val)
        test_costs.append(cost_test)
    
    # Store the cost values for plotting later
    train_costs_dict[lag] = train_costs
    val_costs_dict[lag] = val_costs
    test_costs_dict[lag] = test_costs



# Plot Training and Validation Cost vs log10(Alpha) for each lag in a single plot
#plt.figure(figsize=(10, 6))
#for lag in lag_values:
    # Compute the logarithm of alpha values
#    log_alphas = np.log10(alphas)
    # Plot training cost (solid line)
#    plt.plot(log_alphas, train_costs_dict[lag], marker='o', linestyle='-', label=f'Train, Lag {lag}')
    # Plot validation cost (dashed line)
#    plt.plot(log_alphas, val_costs_dict[lag], marker='o', linestyle='--', label=f'Val, Lag {lag}')

#plt.xlabel('log10(Alpha)')
##plt.ylabel('Cost (MSE term)')
#plt.title('Training and Validation Cost vs log10(Alpha) for Different Lag Values')
#plt.legend()
#plt.tight_layout()
#plt.show()

# ----------------------------
# Plotting: One plot per lag value
# ----------------------------

# For each lag value, plot Training and Validation Cost vs log10(alpha)
for lag in lag_values:
    plt.figure(figsize=(10, 6))
    log_alphas = np.log10(alphas)
    # Plot training cost (solid line)
    plt.plot(log_alphas, train_costs_dict[lag], marker='o', linestyle='-', label='Train Cost')
    # Plot validation cost (dashed line)
    plt.plot(log_alphas, val_costs_dict[lag], marker='o', linestyle='--', label='Validation Cost')
    
    plt.xlabel('log10(Alpha)')
    plt.ylabel('Cost (MSE term)')
    plt.title(f'Training and Validation Cost vs log10(Alpha) for Lag = {lag}')
    plt.legend()
    plt.tight_layout()
    plt.show()


# ----------------------------
# New Plots: For each alpha, plot train_cost and val_cost vs. lag_values
# ----------------------------

# Loop over each alpha value (indexed by j)
for j, alpha in enumerate(alphas):
    # For current alpha, gather cost for each lag.
    train_costs_vs_lag = [train_costs_dict[lag][j] for lag in lag_values]
    val_costs_vs_lag = [val_costs_dict[lag][j] for lag in lag_values]
    
    plt.figure(figsize=(8, 5))
    plt.plot(lag_values, train_costs_vs_lag, marker='o', linestyle='-', label='Train Cost')
    plt.plot(lag_values, val_costs_vs_lag, marker='o', linestyle='--', label='Validation Cost')
    plt.xlabel('Lag Value')
    plt.ylabel('Cost (MSE term)')
    plt.title(f'Cost vs Lag for Alpha = {alpha:.5f}')
    plt.legend()
    plt.tight_layout()
    plt.show()


# ----------------------------
# Find the best (alpha, cost) for each lag based on minimum validation cost
# ----------------------------
best_points = []  # List to store tuples: (lag, best_alpha, train_cost, val_cost)
for lag in lag_values:
    # Convert lists to arrays for easier processing
    val_costs = np.array(val_costs_dict[lag])
    train_costs = np.array(train_costs_dict[lag])
    best_index = np.argmin(val_costs)
    best_alpha = alphas[best_index]
    best_train_cost = train_costs[best_index]
    best_val_cost = val_costs[best_index]
    best_points.append((lag, best_alpha, best_train_cost, best_val_cost))

print("Best points (lag, best_alpha, train_cost, val_cost):")
for point in best_points:
    print(point)

# ----------------------------
# Plot best_train_cost and best_val_cost vs lag_values
# ----------------------------
lags = [pt[0] for pt in best_points]
best_train_costs = [pt[2] for pt in best_points]
best_val_costs = [pt[3] for pt in best_points]

plt.figure(figsize=(10, 6))
plt.plot(lags, best_train_costs, marker='o', linestyle='-', label='Best Train Cost')
plt.plot(lags, best_val_costs, marker='o', linestyle='--', label='Best Validation Cost')
plt.xlabel('Lag Value')
plt.ylabel('Cost (MSE term)')
plt.title('Best Training and Validation Cost vs Lag Value')
plt.legend()
plt.tight_layout()
plt.show()


# Plot the Training Cost vs log10(Alpha) for each lag
plt.figure(figsize=(10, 6))
for lag in lag_values:
    plt.plot(log_alphas, train_costs_dict[lag], marker='o', linestyle='-', label=f'Lag {lag}')
plt.xlabel('log10(Alpha)')
plt.ylabel('Train Cost (MSE term)')
plt.title('Train Cost vs log10(Alpha) for Different Lag Values')
plt.legend()
plt.tight_layout()
plt.show()


# Plot the Validation Cost vs log10(Alpha) for each lag
plt.figure(figsize=(10, 6))
for lag in lag_values:
    plt.plot(log_alphas, val_costs_dict[lag], marker='o', linestyle='-', label=f'Lag {lag}')
plt.xlabel('log10(Alpha)')
plt.ylabel('Validation Cost (MSE term)')
plt.title('Validation Cost vs log10(Alpha) for Different Lag Values')
plt.legend()
plt.tight_layout()
plt.show()


# Plot the Test Cost vs log10(Alpha) for each lag
plt.figure(figsize=(10, 6))
for lag in lag_values:
    plt.plot(log_alphas, test_costs_dict[lag], marker='o', linestyle='-', label=f'Lag {lag}')
plt.xlabel('log10(Alpha)')
plt.ylabel('Test Cost (MSE term)')
plt.title('Test Cost vs log10(Alpha) for Different Lag Values')
plt.legend()
plt.tight_layout()
plt.show()



# ----------------------------
# For every lag in best_points, display the fitting parameters and produce a scatter plot comparing actual vs predicted mid_price_diff.
# ----------------------------
for point in best_points:
    lag, best_alpha, best_train_cost, best_val_cost = point
    print(f"\nProcessing lag = {lag}, Best Alpha = {best_alpha:.5f}")
    
    # Recreate features for the current lag value.
    X = []
    y = []
    for i in range(lag, len(mid_price_diff)):
        X.append(mid_price_diff[i - lag:i])
        y.append(mid_price_diff[i])
    X = np.array(X)
    y = np.array(y)
    
    # Sequentially split the data preserving time order:
    # We'll use:
    #   - The first 20% as a preliminary test split (ignored here)
    #   - The next 60% as the training set
    #   - The final 20% as the evaluation set for comparison.
    n_samples = X.shape[0]
    test_end = int(0.2 * n_samples)
    train_end = int(0.8 * n_samples)
    
    X_train = X[test_end:train_end]
    y_train = y[test_end:train_end]
    
    X_eval = X[train_end:]
    y_eval = y[train_end:]
    
    # Fit Lasso with the best alpha for the current lag on the training set.
    best_model = Lasso(alpha=best_alpha, max_iter=100000)
    best_model.fit(X_train, y_train)
    
    print("Fitting parameters:")
    print("Intercept:", best_model.intercept_)
    print("Coefficients:", best_model.coef_)
    
    # Predict on the evaluation set.
    y_pred = best_model.predict(X_eval)
    
    # Create scatter plot comparing actual vs predicted mid_price_diff values.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_eval, y_pred, alpha=0.7)
    plt.xlabel("Actual mid_price_diff")
    plt.ylabel("Predicted mid_price_diff")
    plt.title(f"Scatter Plot for Lag = {lag} (alpha = {best_alpha:.5f})")
    
    # Plot the ideal 45° line for reference.
    min_val = min(y_eval.min(), y_pred.min())
    max_val = max(y_eval.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Ideal Fit")
    plt.legend()
    plt.tight_layout()
    plt.show()


"""

# ----------------------------
# For lag = N, display the fitting parameters corresponding to the best train cost.
# ----------------------------
N = 1
best_point_lagN = next((pt for pt in best_points if pt[0] == N), None)
if best_point_lagN is not None:
    best_alpha_for_lagN = best_point_lagN[1]
    # Recreate features for lag=N
    lag = N
    X = []
    y = []
    for i in range(lag, len(mid_price_diff)):
        X.append(mid_price_diff[i - lag:i])
        y.append(mid_price_diff[i])
    X = np.array(X)
    y = np.array(y)
    
    # Sequentially split the data (using training split)
    n_samples = X.shape[0]
    test_end = int(0.2 * n_samples)
    train_end = int(0.8 * n_samples)

    X_train = X[test_end:train_end]
    y_train = y[test_end:train_end]

    # Fit Lasso with the best alpha for lag=N on the training set
    best_model = Lasso(alpha=best_alpha_for_lagN, max_iter=100000)
    best_model.fit(X_train, y_train)
    
    print("\nFitting parameters for lag=N with best train cost:")
    print("Best Alpha:", best_alpha_for_lagN)
    print("Intercept:", best_model.intercept_)
    print("Coefficients:", best_model.coef_)

    predicted = best_model.intercept_ + best_model.coef_[0] * mid_price_diff[:-1]
    actual = mid_price_diff[1:]

    # Plotting the scatter plot for comparison
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.7)
    plt.xlabel('Actual mid_price_diff')
    plt.ylabel('Predicted mid_price_diff')
    plt.title('Scatter Plot: Actual vs Predicted mid_price_diff')

    # Add a line representing the ideal equality between prediction and actual values
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal fit')
    plt.legend()
    plt.tight_layout()
    plt.show()

else:
    print("No best point found for lag = N")

"""


