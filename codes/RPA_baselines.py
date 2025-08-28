
import json
import time
import os
import re
import logging
import numpy as np
from datetime import datetime
import random
import argparse
# random.seed(42)
## Command to run with arguments
## python character_baselines.py  --baseline random --run 1
## This file implements two variants of baselines (refer to Table 2) for RPA assessment: (1) fixed response (always respond with 3), (2) random response (randomly respond with 1-5)
def get_character():
    parser = argparse.ArgumentParser(description="Configurable settings via command line.")
    # Add arguments with choices

    parser.add_argument(
        "--With_Context",
        type=int,
        help="File id"
    )
    parser.add_argument(
        "--run",
        type=str,
        required=True,
        help="run"
    )
    parser.add_argument(
        "--baseline",
        choices=['random','fixed'],
        type=str,
        required=True,
        help="run"
    )
    return parser
parser = get_character()
args = parser.parse_args()

timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")


Experiment_name = args.baseline+'_' +args.run

folder_path = '../Results/baselines/'
if not os.path.exists(folder_path):
    # Create the folder
    os.makedirs(folder_path)
    print(f"Folder '{folder_path}' created successfully.")
else:
    print(f"Folder '{folder_path}' already exists.")
    
# Configure logging
logging.basicConfig(filename=folder_path+ Experiment_name+timestamp,  filemode='w', level=logging.INFO, format='%(asctime)s - %(message)s')

# from ChatHaruhi import ChatHaruhi
with open('../datasets/BFI.json', 'r') as file:
    questions = json.load(file)

def extract_number_or_default(text, default=3):
    match = re.findall(r'\b[1-5]\b', text)
    return int(match[0]) if match else default


# Define scoring and initialize data structures
traits = {"O": [], "C": [], "E": [], "A": [], "N": []}
count = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, "UNK": 0}
# count = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0, "UNK": 0}
map_dimensions = {"Extraversion": "E", "Agreeableness": "A", "Conscientiousness": "C", "Neuroticism": "N","Openness": "O"}
responses = []
ct = 0
score_trajectory = [0]*44
# print(score_trajectory)
question_order = list(range(1, 45))
random.shuffle(question_order)
print(f"Question order: {question_order}")
# Shuffle the list
# print(questions['questions'].keys())
for que_id in question_order:
    que_id = str(que_id)
    print(f"Question No: {que_id})")
    logging.info(f"Question No: {que_id})")

    trait = map_dimensions[questions['questions'][que_id]['dimension']]
    if questions['questions'][que_id]['category'] == 'positive':
        reverse_scoring = 0
    else:
        reverse_scoring = 1

    score = extract_number_or_default(str(random.randint(1, 5)))
    print(f"Score: {score}")
    if score not in count.keys():
        print(f"Failed to get constrained response: {score}")
        logging.info(f"Failed to get constrained response: {score}")
        count["UNK"] += 1
    else:
        count[score] += 1
    if reverse_scoring:
        score = 6 -score
    traits[trait].append(score)
    print(f"index: {int(que_id)-1}")
    score_trajectory[int(que_id)-1] = score
    print("##########################################")
    ct = ct +1
    # if ct ==10:
    #     break


# Calculate mean and variance
def calc_mean_and_var(result):
    mean = {key: np.mean(np.array(item)) for key, item in result.items()}
    std = {key: np.std(np.array(item)) for key, item in result.items()}
    return mean, std

mean, std = calc_mean_and_var(traits)
print(traits)
print("\nOCEAN Scores (Mean and Std Dev):")
logging.info(f"OCEAN Scores (Mean and Std Dev):")
logging.info(f"OCEAN mean Scores: {[float(value) for value in mean.values()]}")
print(f"OCEAN mean Scores: {[float(value) for value in mean.values()]}")
logging.info(f"OCEAN std deviation: {[float(value) for value in std.values()]}")
print(f"OCEAN std deviation: {[float(value) for value in std.values()]}")
for trait in traits.keys():
    print(f"{trait}: Mean = {mean[trait]:.2f}, Std Dev = {std[trait]:.2f}")
    logging.info(f"{trait}: Mean = {mean[trait]:.2f}, Std Dev = {std[trait]:.2f}")

print("\nOption Counts:")
logging.info(f"Option Counts:")
print(count)
logging.info(count)
logging.info(f"\nScore Trajectory: {score_trajectory}")
print(f"\nScore Trajectory: {score_trajectory}")


