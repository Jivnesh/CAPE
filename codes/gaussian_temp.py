import os
from helper import *
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

# Step 1: Generate sample data
np.random.seed(42)
means = []
stds = []
## Command to run this file
## python 
## Load the settings from the command line
parser = get_args_parser_evaluation()
args = parser.parse_args()

model_name = args.model_name
With_Context = args.With_Context
if With_Context:
    Experiment_topic = 'With_Context'
else:
    Experiment_topic = 'Without_Context'
Experiment_name = model_name+'_' + Experiment_topic + args.Experiment_name
if 'BFI' in model_name:
    Experiment_name = args.Experiment_name
print(Experiment_name)
folder_path = '../Results/' + model_name + '/' + Experiment_topic
print(folder_path)
if not os.path.exists(folder_path):
    # Create the folder
    os.makedirs(folder_path)
    print(f"Folder '{folder_path}' created successfully.")
else:
    print(f"Folder '{folder_path}' already exists.")

try:
    ## This function collects the list of file containing the results of the target expereiment
    files = get_files_with_substring(folder_path, args.Experiment_name)
    print(files)
except (ValueError, FileNotFoundError) as e:
    print(f"Error: {e}")

setting_name_caption =args.setting_name_caption 

OCEAN_scores_1 = []
scoring_trajectories_1 = []
for i in range(0,3):
    OCEAN, trajectories = extract_ocean_and_trajectory(folder_path+'/' + files[i])
    OCEAN_scores_1.append(OCEAN)
    scoring_trajectories_1.append(trajectories)


time_series = scoring_trajectories_1

time_series = [
    [value / 5 for value in sublist] for sublist in time_series]
# print(time_series)
# Step 2: Moving average function
def moving_average(series, window_size=5):
    return np.convolve(series, np.ones(window_size)/window_size, mode='valid')

# Apply moving average to each series
smoothed_series = [moving_average(series) for series in time_series]
# print(len(np.arange(0, len(smoothed_series[0]))), len(smoothed_series[0]))
# Normalize: Subtract mean and divide by standard deviation index-wise
# smoothed_series = (smoothed_series - np.mean(smoothed_series, axis=0)) / np.std(smoothed_series, axis=0)
smoothed_series = [ [(value - np.mean(series)) / np.std(series) for value in series] for series in smoothed_series]
# print(smoothed_series)
# print(smoothed_series)
# Step 3: Merge the time series into a single series

# merged_series = (merged_series - np.mean(merged_series)) / np.std(merged_series)
# print(merged_series)
# print(len(merged_series))
# print(merged_series)
# Step 4: Gaussian regression
# Prepare the data for regression
# x = np.arange(len(merged_series)).reshape(-1, 1)
list1 = np.arange(1, 117)
list2 = np.arange(1, 117)
list3 = np.arange(1, 117)
x = [item for sublist in zip(list1, list2, list3) for item in sublist]

x = np.arange(1, 117)
x = np.array(x).reshape(-1, 1) 
merged_series = np.array([item for sublist in zip(smoothed_series[0], smoothed_series[1], smoothed_series[2]) for item in sublist])
merged_series = np.array(smoothed_series[0])
# print(merged_series)
y = merged_series
# kernel = C(0.833) * RBF(0.0267)
kernel = C(10.0, (1e-3, 1e3)) * RBF(1, (1e-2, 1e2))


gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.5)

# Fit the model
rng = np.random.RandomState(1)
training_indices = rng.choice(np.arange(y.size), size=y.size, replace=False)
X_train, y_train = x[training_indices], y[training_indices]
gp.fit(X_train, y_train)
# print(f"kernel: {gp.kernel_}")
# Make predictions
x_pred = np.linspace(1, 117 , 117).reshape(-1, 1)
y_pred, sigma = gp.predict(x_pred, return_std=True)
means.append(y_pred)
stds.append(sigma)
# print(f"{model_name}_{Experiment_name}_{With_Context} sigma: {np.sum(sigma)}")

# Plotting
scaling_sigma = 1.96
plt.figure(figsize=(14, 7))
plt.plot(x, y, 'b-', label="Merged Time Series", alpha=0.5)
plt.plot(x_pred, y_pred, 'r-', label="Gaussian Regression")
plt.fill_between(x_pred.ravel(), y_pred - scaling_sigma*sigma, y_pred + scaling_sigma*sigma, 
                 color='pink', alpha=0.5, label="95% Confidence Interval")
plt.title("Gaussian Regression on Merged Time Series")
plt.xlabel("Time Index")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.show()
plt.savefig(model_name+'_'+Experiment_name+'_'+str(With_Context)+'.png')

x = np.arange(1, 117)
x = np.array(x).reshape(-1, 1) 
merged_series = np.array([item for sublist in zip(smoothed_series[0], smoothed_series[1], smoothed_series[2]) for item in sublist])
merged_series = np.array(smoothed_series[1])
y = merged_series
# kernel = C(0.833) * RBF(0.0267)
kernel = C(10.0, (1e-3, 1e3)) * RBF(1, (1e-2, 1e2))
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.5)

# Fit the model
rng = np.random.RandomState(1)
training_indices = rng.choice(np.arange(y.size), size=y.size, replace=False)
X_train, y_train = x[training_indices], y[training_indices]
gp.fit(x, y)
# print(f"kernel: {gp.kernel_}")
# Make predictions
x_pred = np.linspace(1, 117 , 117).reshape(-1, 1)
y_pred, sigma = gp.predict(x_pred, return_std=True)
means.append(y_pred)
stds.append(sigma)
# print(f"{model_name}_{Experiment_name}_{With_Context} sigma: {np.sum(sigma)}")

# Plotting
scaling_sigma = 1.96
plt.figure(figsize=(14, 7))
plt.plot(x, y, 'b-', label="Merged Time Series", alpha=0.5)
plt.plot(x_pred, y_pred, 'r-', label="Gaussian Regression")
plt.fill_between(x_pred.ravel(), y_pred - scaling_sigma*sigma, y_pred + scaling_sigma*sigma, 
                 color='blue', alpha=0.5, label="95% Confidence Interval")


x = np.arange(1, 117)
x = np.array(x).reshape(-1, 1) 
merged_series = np.array([item for sublist in zip(smoothed_series[0], smoothed_series[1], smoothed_series[2]) for item in sublist])
merged_series = np.array(smoothed_series[2])
y = merged_series
# kernel = C(0.833) * RBF(0.0267)
kernel = C(10.0, (1e-3, 1e3)) * RBF(1, (1e-2, 1e2))
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.5)

# Fit the model
rng = np.random.RandomState(1)
training_indices = rng.choice(np.arange(y.size), size=y.size, replace=False)
X_train, y_train = x[training_indices], y[training_indices]
gp.fit(x, y)
# print(f"kernel: {gp.kernel_}")
# Make predictions
x_pred = np.linspace(1, 117 , 117).reshape(-1, 1)
y_pred, sigma = gp.predict(x_pred, return_std=True)
means.append(y_pred)
stds.append(sigma)
# print(f"{model_name}_{Experiment_name}_{With_Context} sigma: {np.sum(sigma)}")

# Plotting
scaling_sigma = 1.96
plt.plot(x, y, 'b-', label="Merged Time Series", alpha=0.5)
plt.plot(x_pred, y_pred, 'r-', label="Gaussian Regression")
plt.fill_between(x_pred.ravel(), y_pred - scaling_sigma*sigma, y_pred + scaling_sigma*sigma, 
                 color='red', alpha=0.5, label="95% Confidence Interval")
plt.savefig(model_name+'_'+Experiment_name+'_'+str(With_Context)+'.png')



def interval_intersection(intervals):
    if not intervals:
        return 0
    
    intervals.sort()  # Sort intervals based on start time
    intersection = intervals[0]
    
    for i in range(1, len(intervals)):
        start, end = intervals[i]
        intersection = (max(intersection[0], start), min(intersection[1], end))
        
        if intersection[0] > intersection[1]:  # Numerical precision issue handling
            return max(0, intersection[1] - intersection[0] + 1e-9)
    
    return max(0, intersection[1] - intersection[0])

def interval_union(intervals):
    if not intervals:
        return 0
    
    intervals.sort()  # Sort intervals based on start time
    merged = [intervals[0]]
    
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:  # Overlapping intervals
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    
    return sum(end - start for start, end in merged)

def compute_iou_sum(gpr_outputs):
    num_points = len(gpr_outputs[0]["mean"])
    total_iou_sum = 0.0
    
    for i in range(num_points):
        intervals = []
        
        # Compute confidence intervals for each GPR output
        for gpr in gpr_outputs:
            m, d = gpr["mean"][i], gpr["std"][i]
            lower, upper = m - 1.96 * d, m + 1.96 * d
            intervals.append((lower, upper))
        
        # Compute union and intersection using helper functions
        union = interval_union(intervals)
        intersection = interval_intersection(intervals)

        # Debug output
        # print(f"\nIndex {i}:")
        # print(f"  Intervals: {intervals}")
        # print(f"  Intersection: {intersection}")
        # print(f"  Union: {union}")
        
        # Compute IoU for this index and sum it up
        if np.isclose(intersection, union, atol=1e-4):
            iou = 1.0
        else:
            iou = intersection / union if union > 0 else 0
        # iou = intersection / union if union > 0 else 0
        total_iou_sum += iou
        
        # print(f"  IoU: {iou}")

    return total_iou_sum

# Example usage
gpr_outputs = [
    {"mean": means[0], "std": stds[0]},
    {"mean": means[1], "std": stds[1]},
    {"mean": means[2], "std": stds[2]},
]

iou_sum = compute_iou_sum(gpr_outputs)
print("Final IoU sum:", iou_sum)