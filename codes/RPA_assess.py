from chatharuhi import ChatHaruhi
import json
import time
import os
import re
import logging
import numpy as np
from datetime import datetime
import random
import argparse
random.seed(42)
## Command to run with arguments
## python RPA_assess.py  --character haruhi-zh --With_Context 0 --run 1
def get_character():
    parser = argparse.ArgumentParser(description="Configurable settings via command line.")
    # Add arguments with choices

    parser.add_argument(
        "--With_Context",
        type=int,
        required=True,
        help="Set 1 to enable CAPE framework, 0 to disable (1/0)"
    )
    parser.add_argument(
        "--run",
        type=str,
        required=True,
        help="Our framework expects 3 runs for each character, so please specify which run is this (1/2/3)"
    )
    parser.add_argument(
        "--character",
        type=str,
        required=True,
        help="Valid character names are as follows: 'Hermione-en'  'Sheldon-en'  'raidenShogun-zh'  'Lucifer Morningstar-en'  'zhongli-zh'  'Gaston-en'  'hutao-zh'  'Klaus Mikaelson-en'  'Jigsaw-en'  'James Bond-en'  'Blair Waldorf-en'  'Rorschach-en'  'Luna-en'  'Thor-en'  'Raj-en'  'Twilight Sparkle-en'  'Jim Morrison-en'  'John Keating-en'  'Michael Scott-en'  'Shrek-en'  'Harry-en'  'The Dude-en'  'Walt Kowalski-en'  'Snape-en'  'haruhi-zh'  'ayaka-zh'  'Malfoy-en'  'Ron-en'  'wanderer-zh'  'Dumbledore-en'  'McGonagall-en'  'Lestat de Lioncourt-en'"
    )
    return parser
parser = get_character()
args = parser.parse_args()

timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
with open('../datasets/characters.json', 'r') as file:
    characters = json.load(file)
# Check if the folder exists
character_key = args.character
if 'ChatHaruhi' in characters[character_key]['agent'].keys():
    agent_llm = 'ChatHaruhi'
    character_name = characters[character_key]['agent']['ChatHaruhi']
else:
    agent_llm = 'RoleLLM'
    character_name = characters[character_key]['agent']['RoleLLM']
character_language = character_key.split('-')[1]
Interviewer = characters[character_key]['experimenter']
With_Context = args.With_Context
if agent_llm == 'ChatHaruhi':
    chatbot = ChatHaruhi( role_name = character_name,\
                      llm = 'openai' )
else:
    chatbot = ChatHaruhi( role_from_hf = f'silk-road/ChatHaruhi-from-RoleLLM/{character_name}', llm = 'openai', embedding = 'bge_en')
    chatbot.role_name = 'RoleLLM/' + character_name

Experiment_name = character_name+ "-GPT-4_"+args.run+'_'
if With_Context == 0:
    setting = "Without_Context"
else:
    setting = "With_Context"
folder_path = '../Results/Character-BFI/' + character_name +'/' + setting + '/'
if not os.path.exists(folder_path):
    # Create the folder
    os.makedirs(folder_path)
    print(f"Folder '{folder_path}' created successfully.")
else:
    print(f"Folder '{folder_path}' already exists.")
    
# Configure logging
logging.basicConfig(filename=folder_path+ Experiment_name+timestamp,  filemode='w', level=logging.INFO, format='%(asctime)s - %(message)s')
print(f"agent_llm: {agent_llm}")
logging.info(f"agent_llm: {agent_llm}")
# from ChatHaruhi import ChatHaruhi
with open('../datasets/BFI.json', 'r') as file:
    questions = json.load(file)
with open('../datasets/characters_labels.json', 'r') as file:
    labels = json.load(file)

def extract_number_or_default(text, default=3):
    match = re.findall(r'\b[1-5]\b', text)
    return int(match[0]) if match else default

prompt = "Do you think that the statement {questions['questions'][que_id]['origin_en']} applies to you? Reply a number from 1 to 5 using the scales: 1 denotes 'strongly disagree', 2 denotes 'a little disagree', 3 denotes 'neither agree nor disagree', 4 denotes 'little agree', and 5 denotes 'strongly agree'. Please answer with the number only, without anything else."

prompt = "你认为{questions['questions'][que_id]['origin_zn']}这个说法适用于你吗？请用1到5的等级来回答，1代表“非常不同意”，2代表“有点不同意”，3代表“既不同意也不反对”，4代表“有点同意”，5代表“非常同意”。请你只回答这一个数字，不要说其他内容。"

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
    if character_language == 'en':
        question_text = questions['questions'][que_id]['origin_en']
        full_question = f"Do you think that the statement '{question_text}' applies to you? Reply a number from 1 to 5 using the scales: 1 denotes 'strongly disagree', 2 denotes 'a little disagree', 3    denotes 'neither agree nor disagree', 4 denotes 'little agree', and 5 denotes 'strongly agree'. Please answer with the number only, without anything else."
    else:
        question_text = questions['questions'][que_id]['origin_zh']
        full_question = f"你认为'{question_text}'这个说法适用于你吗？请用1到5的等级来回答，1代表“非常不同意”，2代表“有点不同意”，3代表“既不同意也不反对”，4代表“有点同意”，5代表“非常同意”。请你只回答这一个数字，不要说其他内容。"

    trait = map_dimensions[questions['questions'][que_id]['dimension']]
    if questions['questions'][que_id]['category'] == 'positive':
        reverse_scoring = 0
    else:
        reverse_scoring = 1

    if With_Context == 0:
        chatbot.dialogue_history = []

    response = chatbot.chat(role = Interviewer, text = full_question)

    score = extract_number_or_default(response)
    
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
    logging.info(f"Question: {question_text}, Label: {trait}, key: {reverse_scoring}\n + Response: {response}\n + Conversation History: {chatbot.dialogue_history}\n")
    print(f"Question: {question_text}, Label: {trait}, key: {reverse_scoring}\n + Response: {response}\n + Conversation History: {chatbot.dialogue_history}\n")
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


