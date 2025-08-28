import os
from helper import *
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
## Command to run this code
## python CAPE_evaluation.py --model_name gpt-3.5-turbo --With_Context False --Experiment_name _stability_ --setting_name_caption "Setting 1" "Setting 2" "Setting 3"

# Step 1: Generate sample data
np.random.seed(42)
scaling_sigma = 1.96
metric_results = []
trajectories = []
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
# print(Experiment_name)
folder_path = '../Results/' + model_name + '/' + Experiment_topic
# print(folder_path)
if not os.path.exists(folder_path):
    # Create the folder
    os.makedirs(folder_path)
    # print(f"Folder '{folder_path}' created successfully.")
else:
    # print(f"Folder '{folder_path}' already exists.")
    pass

try:
    ## This function collects the list of file containing the results of the target expereiment
    files = get_files_with_substring(folder_path, args.Experiment_name)
    # print(files)
except (ValueError, FileNotFoundError) as e:
    print(f"Error: {e}")

setting_name_caption =args.setting_name_caption 
colors = ['green', 'blue', 'red']
color_short = ['g', 'b', 'r']
markers = ['--', '--', '--'] 
gpr_outputs = []
alpha = 0.5
for i in range(0,3):
    OCEAN, trajectory = extract_ocean_and_trajectory(folder_path+'/' + files[i])
    trajectories.append(trajectory)
    trajectory = mean_normalize(moving_average(np.array(trajectory)/5, 4))
    # print(f"Trajectory: {trajectory}")
    x = np.arange(1, len(trajectory)+1).reshape(-1, 1) 
    # print(f"OCEAN lrn: {len(trajectory)}")
    y_pred, sigma = learn_gaussian_process(x, trajectory, alpha)
    gpr_outputs.append({"mean": y_pred, "std": sigma})
    plt.plot(x, trajectory, color_short[i]+'-', label="Trajectory score", alpha=alpha)
    plt.plot(x, y_pred, color_short[i]+markers[i], label="Gaussian Regression")
    plt.fill_between(x.ravel(), y_pred - scaling_sigma*sigma, y_pred + scaling_sigma*sigma, 
                color=colors[i], alpha=alpha, label="95% Confidence Interval")
# print(f"Trajectory Stability: {compute_iou_sum(gpr_outputs)*100/len(trajectory):.2f}%") 
plt.savefig('../Results/stability_plots/'+model_name+'_'+args.Experiment_name+'_'+str(With_Context)+'_trajectory.png')
plt.close()
metric_results.append(tar_at_n(trajectories))
metric_results.append(calculate_overall_average_pairwise_euclidean_distance(trajectories))
metric_results.append(compute_iou_sum(gpr_outputs)*100/len(trajectory))
plt.figure(figsize=(14, 7))
plt.title("Gaussian Regression on OCEAN Series")
plt.xlabel("OCEAN Permutations")
plt.ylabel("Scores")
plt.grid(True)
gpr_outputs = []
alpha = 0.1
for i in range(0,3):
    OCEAN, trajectory = extract_ocean_and_trajectory(folder_path+'/' + files[i])
    OCEAN = mean_normalize(moving_average(generate_permutations(OCEAN), 5))
    x = np.arange(0, len(OCEAN)).reshape(-1, 1) 
    # print(f"OCEAN lrn: {len(OCEAN)}")
    y_pred, sigma = learn_gaussian_process(x, OCEAN, alpha)
    gpr_outputs.append({"mean": y_pred, "std": sigma})
    plt.plot(x, OCEAN, color_short[i]+'-', label="OCEAN score", alpha=alpha)
    plt.plot(x, y_pred, color_short[i]+markers[i], label="Gaussian Regression")
    plt.fill_between(x.ravel(), y_pred - scaling_sigma*sigma, y_pred + scaling_sigma*sigma, 
                color=colors[i], alpha=alpha, label="95% Confidence Interval")
plt.savefig('../Results/stability_plots/'+model_name+'_'+args.Experiment_name+'_'+str(With_Context)+'_OCEAN.png')
plt.close()
# print(f"OCEAN Stability: {compute_iou_sum(gpr_outputs)*100/len(OCEAN):.2f}%")
metric_results.append(compute_iou_sum(gpr_outputs)*100/len(OCEAN))
plt.figure(figsize=(14, 7))
plt.title("Gaussian Regression on Trajectory scores")
plt.xlabel("Question Number")
plt.ylabel("Scores")
plt.grid(True)
# print() 

print(", ".join(f"{x:.2f}" for x in metric_results))
