import os
from helper import *
import json
import re
import random
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import argparse
## Load the settings from the command line
## Commmand to run this file
## python RPA_Results.py --With_CAPE 0 --GPT "3.5"

folder_path = '../Results/Character-BFI/'
characters = os.listdir(folder_path)
characters = [file for file in characters if not file.lower().endswith('.png') and not file.lower().endswith('.pdf')]
def get_flag():
    parser = argparse.ArgumentParser(description="Configurable settings via command line.")
    # Add arguments with choices
    parser.add_argument(
        "--With_CAPE",
        type=int,
        required=True,
        help="This flag is whether to activate CAPE frameowrk or not (1/0)"
    )
    parser.add_argument(
          "--print",
        type=int,
        default=0,
        help="This flag indicates whether to print detailed results for each character (1/0)"
    )
    parser.add_argument(
          "--GPT",
        type=str,
        default="3.5",
        help="Whether to produce results for GPT-3.5 or GPT-4 (3.5/4)"
    )

    return parser


parser = get_flag()
args = parser.parse_args()
With_Context = args.With_CAPE
print_flag = args.print
GPT_version = args.GPT


if With_Context:
    Experiment_topic = 'With_Context'
else:
    Experiment_topic = 'Without_Context'
with open('../datasets/characters_labels.json', 'r') as file:
    gold_scores = json.load(file)
total_euclidean_distance = 0
total_MAE_distance = 0
total_OCEAN_distance = 0
total_OCEAN_consistency = 0
total_Trajectory_consistency = 0
total_manhattan_distance = 0
total_dimensionwise_accuracy = 0
total_full_accuracy = 0
total_dimension_count = 0
total_TAR = 0
total_iou = 0
total_overall_average_pairwise_euclidean_distance = 0
setting_name_caption = ['Run1', 'Run2', 'Run3']

for character in characters:
    print(character+ "...")
    if character == '.DS_Store':
        continue
    files = os.listdir(folder_path+character+'/'+Experiment_topic)
    files = [file for file in files if not file.lower().endswith('.png') and not file.lower().endswith('.pdf') and GPT_version in file]
   
    filtered_files = [file for file in files if character in file and ':' in file]
    print(filtered_files)
    OCEAN_scores_1 = []
    scoring_trajectories_1 = []

    ## Calculate the consistency of the trajectory
    gpr_outputs = []
    trajectories = []
    alpha = 0.5
    for i in range(0,3):
        OCEAN, trajectory = extract_ocean_and_trajectory(folder_path+character+'/'+Experiment_topic+'/' + filtered_files[i])
        trajectories.append(trajectory)
        trajectory = mean_normalize(moving_average(np.array(trajectory)/5, 4))
        # print(f"Trajectory: {trajectory}")
        x = np.arange(1, len(trajectory)+1).reshape(-1, 1) 
        # print(f"OCEAN lrn: {len(trajectory)}")
        y_pred, sigma = learn_gaussian_process(x, trajectory, alpha)
        gpr_outputs.append({"mean": y_pred, "std": sigma})
    total_Trajectory_consistency += compute_iou_sum(gpr_outputs)*100/len(trajectory)
    
    ## Calculate the OCEAN consistency
    gpr_outputs = []
    alpha = 0.1
    for i in range(0,3):
        OCEAN, trajectory = extract_ocean_and_trajectory(folder_path+character+'/'+Experiment_topic+'/' + filtered_files[i])
        # print(OCEAN)
        OCEAN = mean_normalize(moving_average(generate_permutations(OCEAN), 5))
        x = np.arange(0, len(OCEAN)).reshape(-1, 1) 
        # print(OCEAN)
        # print(f"OCEAN lrn: {len(OCEAN)}")
        y_pred, sigma = learn_gaussian_process(x, OCEAN, alpha)
        gpr_outputs.append({"mean": y_pred, "std": sigma})
    total_OCEAN_consistency += compute_iou_sum(gpr_outputs)*100/len(OCEAN)

    for i in range(0,3):
        OCEAN, trajectories = extract_ocean_and_trajectory(folder_path+character+'/'+Experiment_topic+'/' + filtered_files[i])
        OCEAN_scores_1.append(OCEAN)
        scoring_trajectories_1.append(trajectories)

    # for file_name in os.listdir(folder_path+character+'/'):
    #     if file_name.endswith(".png"):
    #         file_path = os.path.join(folder_path+character+'/', file_name)
    #         os.remove(file_path)
    #         print(f"Deleted: {file_path}")
    plot_trajectories(folder_path+"/"+character+'/'+Experiment_topic+"_"+character+"_", Experiment_topic+"_"+character+"GPT4_", setting_name_caption, scoring_trajectories_1)
    plot_radar(folder_path+"/"+character+'/'+Experiment_topic+"_"+character+"_", Experiment_topic+"_"+character+"GPT4_", setting_name_caption, OCEAN_scores_1)
    mean_score = np.mean(OCEAN_scores_1, axis=0)
    
    # Example OCEAN scores
    score1 = np.array(mean_score)  # OCEAN scores for person 1
    for char_id in gold_scores['annotation'].keys():
        if character in char_id:
            gold_score = [gold_scores['annotation'][char_id]['BFI']['Openness']['score'],
                        gold_scores['annotation'][char_id]['BFI']['Conscientiousness']['score'],
                        gold_scores['annotation'][char_id]['BFI']['Extraversion']['score'],
                        gold_scores['annotation'][char_id]['BFI']['Agreeableness']['score'],
                        gold_scores['annotation'][char_id]['BFI']['Neuroticism']['score']]
            gold_score_dimensions = [gold_scores['annotation'][char_id]['BFI']['Openness']['type'],
                        gold_scores['annotation'][char_id]['BFI']['Conscientiousness']['type'],
                        gold_scores['annotation'][char_id]['BFI']['Extraversion']['type'],
                        gold_scores['annotation'][char_id]['BFI']['Agreeableness']['type'],
                        gold_scores['annotation'][char_id]['BFI']['Neuroticism']['type']]
            break
        
    score2 = np.array(gold_score)  # OCEAN scores for person 2
    plot_radar(folder_path+"/"+character+'/'+Experiment_topic+"_"+character+"_"+"Pred-Ref_", Experiment_topic+"_"+character+"_GPT4_"+"Pred-Ref", ['Predicted', 'Reference'], [mean_score,score2])
    # Create a mask to exclude dimensions with 'X'
    mask = np.array([dim != 'X' for dim in gold_score_dimensions])

    # Apply the mask to filter scores
    filtered_score1 = score1[mask]
    filtered_score2 = score2[mask]

    ## Calculate the distance between gold and predicted OCEAN profiles
    gpr_outputs = []
    alpha = 0.1
    for OCEAN in [score1,score2]:
        OCEAN = mean_normalize(moving_average(generate_permutations(OCEAN), 5))
        x = np.arange(0, len(OCEAN)).reshape(-1, 1) 
        # print(f"OCEAN lrn: {len(OCEAN)}")
        y_pred, sigma = learn_gaussian_process(x, OCEAN, alpha)
        gpr_outputs.append({"mean": y_pred, "std": sigma})
    if len(OCEAN) != 0:    
        total_OCEAN_distance += compute_iou_sum(gpr_outputs)*100/len(OCEAN)

    # Euclidean Distance
    euclidean_distance = np.linalg.norm(filtered_score1 - filtered_score2)
    MAE_distance = np.mean(np.abs(filtered_score1 - filtered_score2))
    total_MAE_distance += MAE_distance
    total_euclidean_distance += euclidean_distance

    # Manhattan Distance
    manhattan_distance = np.sum(np.abs(filtered_score1 - filtered_score2))
    total_manhattan_distance += manhattan_distance

    # Cosine Distance
    cosine_similarity = np.dot(filtered_score1, filtered_score2) / (
        np.linalg.norm(filtered_score1) * np.linalg.norm(filtered_score2)
    )
    cosine_distance = 1 - cosine_similarity  # Cosine distance is 1 - cosine similarity

    # Threshold for classification
    threshold = 2.5

    # Convert scores to binary classes (positive: 1, negative: 0)
    true_classes = (filtered_score2 > threshold).astype(int)
    pred_classes = (filtered_score1 > threshold).astype(int)

    # Dimensionwise Accuracy
    dimensionwise_accuracy = np.sum(true_classes == pred_classes)
    total_dimension_count += len(true_classes)
    total_dimensionwise_accuracy += dimensionwise_accuracy

    # Full Accuracy (all dimensions must match)
    full_accuracy = np.all(true_classes == pred_classes).astype(int)
    total_full_accuracy += full_accuracy
    total_TAR += tar_at_n(scoring_trajectories_1)
    total_iou += calculate_iou_multiple(OCEAN_scores_1)
    total_overall_average_pairwise_euclidean_distance += calculate_overall_average_pairwise_euclidean_distance(scoring_trajectories_1)


    # Print results
    if print_flag:
        print(Experiment_topic)
        print(character)
        print(filtered_files)
        # # Print the results
        print(f"Predicted: {list(score1)}")
        print(f"Predicted Classes: {list(pred_classes)}")
        print(f"Gold: {list(score2)}")
        print(f"True Classes: {list(true_classes)}")
        print(gold_score_dimensions)
        print(f"Euclid Distance: {euclidean_distance}")
        print(f"MAE Distance: {MAE_distance}")
        print(f"Manhattan Distance: {manhattan_distance}")
        print(f"Cosine Distance: {cosine_distance}")
        print(f"Partial Accuracy: {dimensionwise_accuracy}")
        print(f"Full Accuracy: {full_accuracy}")
        print(f"OCEAN Distance: {compute_iou_sum(gpr_outputs)*100/len(OCEAN)}")
        print()

print("---------------------")
print(Experiment_topic)


print(f"Total OCEAN Alignment (OA): {total_OCEAN_distance/len(characters)}")
print(f"Total MAE Distance: {total_MAE_distance/5}")
# print(f"Total partial accuracy: {total_dimensionwise_accuracy*100/total_dimension_count}")
# print(f"Total full accuracy: {total_full_accuracy*100/len(characters)}")
print()
print(f"Total TAR: {total_TAR/len(characters)}")
print(f"Total Euclied Distance (ED): {total_overall_average_pairwise_euclidean_distance/len(characters)}")
print(f"Total Trajectory Consistency (TC): {total_Trajectory_consistency/len(characters)}")
print(f"Total OCEAN Consistency (OC): {total_OCEAN_consistency/len(characters)}")
