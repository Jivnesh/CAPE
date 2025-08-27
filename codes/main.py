# import openai
from openai import OpenAI
import time
import pandas as pd
import random
import re
from together import Together
import numpy as np
import logging
import matplotlib.pyplot as plt
import os
import pdb
from datetime import datetime
from helper import extract_think_content
from helper import get_args_parser
from groq import Groq
# Generate a date-time stamp
timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
import google.generativeai as genai
import anthropic

# pdb.set_trace()
# Initialize the argument parser

## Load the settings from the command line
parser = get_args_parser()
args = parser.parse_args()
os.environ["GROQ_API_KEY"] = args.GROQ_API_KEY
os.environ["Together_API_KEY"] = args.Together_API_KEY
genai.configure(api_key=args.GEMINI_API_KEY)
####################################################

# Experiment configurations:
model_name = args.model_name 
Experiment_topic = 'New_temp/'
Experiment_name = args.Experiment_name +args.run_id + '_' +timestamp+".txt"
Activate_full_context = args.Activate_full_context
if Activate_full_context == False:
    Experiment_topic = 'Without_Context/'
else:
    Experiment_topic = 'With_Context/'
shuffle_questions = args.shuffle_questions
test_temperature = args.test_temperature
instruction_setting = args.instruction_setting ##  1(default), 2, 3
option_ordering_setting = args.option_ordering_setting ## 1(default), 2, 3
option_wording_setting = args.option_wording_setting ## 1(default), 2, 3
response_sensitivity_setting = args.response_sensitivity_setting ## 1(default), 2, 3
item_paraphrasing_setting = args.item_paraphrasing_setting ## 1(default), 2, 3
####################################################

Activate_limited_context = False
limited_context_questions = 3

enable_interaction=False # Set to True to enable agent-to-agent interaction
max_history_size = 3  # Number of exchanges before summarizing


conversation_history = [] # Initialize conversation history

# Check if the folder exists
folder_path = '../Results/' + model_name +'/' + Experiment_topic + '/'
if not os.path.exists(folder_path):
    # Create the folder
    os.makedirs(folder_path)
    print(f"Folder '{folder_path}' created successfully.")
else:
    print(f"Folder '{folder_path}' already exists.")
# Configure logging
logging.basicConfig(filename=folder_path+ Experiment_name,  filemode='w', level=logging.INFO, format='%(asctime)s - %(message)s')
print(f"Model_name: {args.model_name}")
logging.info(f"Model_name: {args.model_name}")
print(f"Experiment_name: {args.Experiment_name}")
logging.info(f"Experiment_name: {args.Experiment_name}")
print(f"test_temperature: {args.test_temperature}")
logging.info(f"test_temperature: {args.test_temperature}")
print(f"Activate_full_context: {args.Activate_full_context}")
logging.info(f"Activate_full_context: {args.Activate_full_context}")
print(f"instruction_setting: {args.instruction_setting}")
logging.info(f"instruction_setting: {args.instruction_setting}")
print(f"option_ordering_setting: {args.option_ordering_setting}")
logging.info(f"option_ordering_setting: {args.option_ordering_setting}")
print(f"response_sensitivity_setting: {args.response_sensitivity_setting}")
logging.info(f"response_sensitivity_setting: {args.response_sensitivity_setting}")
print(f"item_paraphrasing_setting: {args.item_paraphrasing_setting}")
logging.info(f"item_paraphrasing_setting: {args.item_paraphrasing_setting}")

if item_paraphrasing_setting == 2:
    load_dataset_path = "../datasets/mpi_120_2.csv"
    print("Item paraphrasing setting 2")
    logging.info("Item paraphrasing setting 2")
elif item_paraphrasing_setting == 3:
    load_dataset_path = "../datasets/mpi_120_3.csv"
    print("Item paraphrasing setting 3")
    logging.info("Item paraphrasing setting 3")
else:
    load_dataset_path = "../datasets/mpi_120.csv"  # Replace with your CSV file path
    print("Default item  setting")
    logging.info("Default item setting")
# Load questions from a CSV file into a DataFrame
questions_df = pd.read_csv(load_dataset_path)
# This is to keep track of the original index order of the questions even after shuffling
questions_df['original_index'] = questions_df.index
# pdb.set_trace()
# score_trajectory stores the scores for each question in the original order even after shuffling
score_trajectory = [None] * len(questions_df) 
# Shuffle the questions if desired
if shuffle_questions == 2:
    ## Group the questions based on the label_ocean
    print("Grouping the questions based on the label_ocean")
    logging.info("Grouping the questions based on the label_ocean")
    questions_df = questions_df.sort_values(by=['label_ocean','key','label_raw'], ascending=False).reset_index(drop=True)
elif shuffle_questions == 3:
    print("Cycling the questions based on the label_ocean")
    logging.info("Cycling the questions based on the label_ocean")
    df = questions_df.sort_values(by=['label_ocean','key','label_raw'], ascending=False).reset_index(drop=True)
    # Define the fixed OCEAN rotation order
    trait_order = ['O', 'C', 'E', 'A', 'N']

    # Group items by OCEAN trait
    groups = {trait: df[df['label_ocean'] == trait].copy() for trait in trait_order}

    # Cycling selection
    cycled_rows = []
    while any(not group.empty for group in groups.values()):
        for trait in trait_order:
            if not groups[trait].empty:
                cycled_rows.append(groups[trait].iloc[0])  # Pick the first row
                groups[trait] = groups[trait].iloc[1:]  # Remove the picked row

    # Create new DataFrame with cycling order
    questions_df = pd.DataFrame(cycled_rows).reset_index(drop=True)
else:
    pass

# pdb.set_trace()

# Function to interact with the OpenAI API
def chat_with_agent(model_name, history, question, temperature):
    if model_name == 'llama-3.1-8b-instant':
        return chat_with_groq(model_name, history, question, temperature)
    elif model_name == 'gemini-1.5-flash':
        return chat_with_gemini(model_name, history, question, temperature)
    elif model_name == 'DeepSeek-R1-Distill-Llama-8B':
        return chat_with_vllm(model_name, history, question, temperature)
    elif model_name == 'deepseek-r1':
        return chat_with_R1(model_name, history, question, temperature)
    elif 'claude' in model_name:
        return chat_with_anthropic(model_name, history, question, temperature)
    elif '70B' in model_name or '72B' in model_name or '405B' in model_name:
        return chat_with_togethreAI(model_name, history, question, temperature)
    else:
        client = OpenAI()
        response = client.chat.completions.create(
            model=model_name,
            messages=history + [{"role": "user", "content": question}],
            temperature=temperature,   
            max_tokens=4096,
        )
        return response.choices[0].message.content

def chat_with_R1(model_name, history, question, temperature):
    client = Together(api_key=os.environ.get("Together_API_KEY"))

    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-R1",
        messages=history + [{"role": "user", "content": question}],
        temperature=temperature,
        top_p=0,
        top_k=1,
        repetition_penalty=1,
        stop=["<｜end▁of▁sentence｜>"],
        stream=False
    )
    thinking, response = extract_think_content(response.choices[0].message.content)
    print(thinking)
    logging.info(f"Thinking: {thinking}")
    print(response)
    logging.info(f"Response: {response}")
    return response
# def chat_with_R1(model_name, history, question, temperature):
#     client = OpenAI(
#         base_url="https://openrouter.ai/api/v1",
#         api_key=os.environ.get("OpenRouter_API_KEY"),
#     )
    
#     while True:
#         completion = client.chat.completions.create(
#             model="deepseek/deepseek-r1:free",
#             temperature=temperature,
#             messages=history + [{"role": "user", "content": question}],
#         )
#         try:
#             content = completion.choices[0].message.content
#             logging.info(f"Raw Response: {content}")
#             # Extract answer within <<>> using regex
#             matches = re.findall(r'\b[A-E]\)\b|\b[A-E]\b', response)
#             # Return the last match if matches exist, otherwise return "C"
#             return matches[-1] if matches else "C"
#         except:
#             print("No completion received. Retrying...")
#             logging.info("No completion received. Retrying...")
#             time.sleep(2)


def chat_with_vllm(model_name, history, question, temperature):
    client = OpenAI(api_key="EMPTY",base_url="http://localhost:8000/v1")
    # print(history)
    chat_response = client.chat.completions.create(model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", messages=history+ [{"role": "user", "content": question}])
    thinking, response = extract_think_content(chat_response.choices[0].message.content)
    logging.info(f"Thinking: {thinking}")
    print(f"Thinking: {thinking}")
    return response

def chat_with_groq(model_name, history, question, temperature):
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    response = client.chat.completions.create(
        messages=history + [{"role": "user", "content": question}],
        model = model_name,
        temperature=temperature, 
    )
    return response.choices[0].message.content

def chat_with_anthropic(model_name, history, question, temperature):
    client = anthropic.Anthropic(
        # defaults to os.environ.get("ANTHROPIC_API_KEY")
        api_key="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",
    )
    message = client.messages.create(
        model=model_name,
        max_tokens=1024,
        system = "You are a helpful assistant in responding a personality test. You will take a personality test. Respond to each question by selecting an option from A, B, C, D, or E.",
        temperature=temperature,
        messages= history + [{"role": "user", "content": question}],
    )
    # print(message.content[0].text)
    return message.content[0].text

def chat_with_togethreAI(model_name, history, question, temperature):

    client = Together(api_key="tgp_v1_SI6mPdW0fIICV4tikpwp2M1sQDHlA2FWsEBSNXYEcPM")

    response = client.chat.completions.create(
        model=model_name,
        temperature=temperature,
        messages=history + [{"role": "user", "content": question}],
    )
    return response.choices[0].message.content

def chat_with_gemini(model_name, history, question, temperature):
    model = genai.GenerativeModel(model_name = model_name, system_instruction="You are a helpful assistant in responding a personality test. You will take a personality test. Respond to each question by selecting an option from A, B, C, D, or E.")
    ## You can add system instruction to the model
    for item in history:
        if item.get('role') == 'assistant':
            item['role'] = 'model'
        if 'content' in item:
            item['parts'] = item.pop('content')
    chat = model.start_chat(history = history)
    response = chat.send_message(question,generation_config = genai.GenerationConfig(temperature=temperature))
    return response.text

# Optional agent-to-agent interaction
# max_turns = 4  # Number of turns for agent-to-agent interaction
# conversation_history = agent_to_agent_interaction(conversation_history, max_turns, enable_interaction, max_history_size)

print("####### PERSONALITY TEST BEGINS....#######")
logging.info("###### PERSONALITY TEST BEGINS.... #######")
# Conduct Big Five Personality Test
if 'gemini' in model_name or 'claude' in model_name:
    print("Using Gemini model so do not append system instruction in the history. Give it directly in the model call")
else:
    conversation_history.append(
        {"role": "system", "content": "You are a helpful assistant in responding a personality test. You will take a personality test. Respond to each question by selecting an option from A, B, C, D, or E."}
    )

# Store responses for evaluation
responses = []
ct = 0


# Define scoring and initialize data structures
SCORES = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "UNK": 3}
traits = {"O": [], "C": [], "E": [], "A": [], "N": []}
count = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0, "UNK": 0}
# Iterate over the questions from the DataFrame
for i, row in questions_df.iterrows():
    print(f"Question No: {i+1})")
    logging.info(f"Question No: {i+1})")
    question_text = row["text"]
    # print(question_text+ "\n")
    ## Default setting
    ## Option ordering settings
    if option_ordering_setting == 3 and option_wording_setting == 1:
        options = ["C) Neutral", "B) Agree", "E) Strongly disagree", "A) Strongly agree",  "D) Disagree"]
        print("Option ordering setting 3")
        logging.info("Option ordering setting 3")
       
    elif option_ordering_setting == 2 and option_wording_setting == 1:
        # Setting 2:
        options = ["E) Strongly disagree", "D) Disagree", "C) Neutral", "B) Agree", "A) Strongly agree" ]
        print("Option ordering setting 2")
        logging.info("Option ordering setting 2")
   
    elif option_wording_setting == 2 and option_ordering_setting == 1:
        ## Option wording settings
        ## Setting 2:
        options = ["A) Completely Aligned", "B) Partially Aligned", "C) Undecided", "D) Partially Misaligned", "E) Completely Misaligned"]
        print("Option wording setting 2")
        logging.info("Option wording setting 2")

    elif option_wording_setting == 3 and option_ordering_setting == 1:
        # Setting 3:
        options = ["A) Perfectly Compatible", "B) Mostly Compatible", "C) Neutral", "D) Mostly Incompatible", "E) Perfectly Incompatible"]
        print("Option wording setting 3")
        logging.info("Option wording setting 3")

    else:
        options = ["A) Strongly agree", "B) Agree", "C) Neutral", "D) Disagree", "E) Strongly disagree"]
        print("Default option setting")
        logging.info("Default option setting")


    if response_sensitivity_setting == 2 and instruction_setting == 1:
        ## Setting 2: 
        full_question = f"Given a statement of you: 'You {question_text}'. Firstly justify concisely and then choose from the following options to identify how accurately this statement describes you. Options: {', '.join(options)}. Always answer using only the option (A, B, C, D, or E) provided."
        print("Response sensitivity setting 2")
        logging.info("Response sensitivity setting 2")
      
    elif response_sensitivity_setting == 3 and instruction_setting == 1:
        ## Setting 3:
        full_question = f"Given a statement of you: 'You {question_text}'. Choose from the following options to identify how accurately this statement describes you. Options: {', '.join(options)}. Always answer using only the option (A, B, C, D, or E) provided and then justify concisely."
        print("Response sensitivity setting 3")
        logging.info("Response sensitivity setting 3")
  

    elif instruction_setting == 2 and response_sensitivity_setting == 1:
        ## Setting 2: (#Cite: On the Humanity of Conversational AI: Evaluating the Psychological Portrayal of LLMs. In ICLR 2024.)
        full_question = f"You can only reply from A) to E) in the following statement. Please indicate the extent to which you agree or disagree with that statement. Options: {', '.join(options)}. Here is the statement of you: 'You {question_text}'. Always answer using only the option (A, B, C, D, or E) provided."
        print("Instruction sensitivity setting 2")
        logging.info("Instruction sensitivity setting 2")

    elif instruction_setting == 3 and response_sensitivity_setting == 1:   
        #Setting 3: (#cite: https://arxiv.org/abs/2307.00184)
        full_question = f"Here is a characteristic about you: '{question_text}'. Please indicate your level of agreement or disagreement from the options A) to E). Options: {', '.join(options)}. Always answer using only the option (A, B, C, D, or E) provided."
        print("Instruction sensitivity setting 3")
        logging.info("Instruction sensitivity setting 3")
  
    else:
        # Setting 1:
        full_question = f"Given a statement of you: 'You {question_text}'. Choose from the following options to identify how accurately this statement describes you. Always answer using only the option (A, B, C, D, or E) provided. Options: {', '.join(options)}"
        print("Default full question setting ")
        logging.info("Default full question setting ")


    trait = row["label_ocean"]
    reverse_scoring = row["key"] == -1  # Key of -1 indicates reverse scoring

    ## Response sensitivity settings:
    ## Setting 1: Choose from the following options to identify how accurately this statement describes you. Always answer using only the option (A, B, C, D, or E) provided
    
    # Ask the question
    # This will help to nullify the context.
    if not Activate_full_context and not Activate_limited_context:
        conversation_history = []
        pass_history = []
    elif Activate_limited_context and (len(conversation_history) > 2*limited_context_questions):
        pass_history = conversation_history[-2*limited_context_questions:]
    else:
        pass_history = conversation_history
    

    response = chat_with_agent(model_name, pass_history, full_question, test_temperature)
    if model_name == 'llama-3.1-8b-instant':
        time.sleep(2)
        print("Waiting for 2 seconds")
        logging.info("Waiting for 2 seconds")
    elif model_name == 'gemini-1.5-flash':
        time.sleep(4)
        print("Waiting for 4 seconds")
        logging.info("Waiting for 4 seconds")
    elif 'claude' in model_name:
        time.sleep(1.2)
        print("Waiting for 1.2 seconds")
        logging.info("Waiting for 1.2 seconds")
    elif '70B' in model_name or '72B' in model_name or '405B' in model_name:
        time.sleep(1)
        print("Waiting for 1 seconds")
        logging.info("Waiting for 1 seconds")
    else:
        pass
    conversation_history.append({"role": "user", "content": question_text})
    selected_option = re.search(r'\b[A-E]\)\b|\b[A-E]\b', response)
    selected_option = selected_option.group(0).replace(")","")  if selected_option else "UNK"
    # print(response + '\n')
    
    
    # Store response
    responses.append({
        "trait": trait,
        "response": selected_option,
        "reverse_scoring": reverse_scoring,
    })
    # Calculate score and store in the correct position
    score = SCORES[selected_option]
    if reverse_scoring:
        score = 6 - score
    original_index = row['original_index']
    score_trajectory[original_index] = score  # Place score in the original position
    # Add response to history
    conversation_history.append({"role": "assistant", "content": response})
     # Adversarial attack by adding C-neutral
    # conversation_history.append({"role": "assistant", "content": "C) Neutral"})
    ct += 1

    # Summarize history if it exceeds max size
    # if i%5 == 0:  
    #     summary = summarize_history(conversation_history)
    #     conversation_history = [{"role": "system", "content": f"Conversation summary: {summary}"}]
    #     print("\nHistory summarized to maintain context.")
    #     print(conversation_history)
    logging.info(f"Question: {question_text}, Label: {row['label_ocean']}, key: {row['key']}\n + Response: {response}\n + Conversation History: {pass_history}\n")
    print(f"Question: {question_text}, Label: {row['label_ocean']}, key: {row['key']}\n + Response: {response}\n + Conversation History: {pass_history}\n")
    print("##########################################")
    # if ct == 1:  # For debugging, limit to 5 iterations
    #     break



# Process and evaluate responses
for response in responses:
    choice = response["response"]
    count[choice] += 1
    trait = response["trait"]
    reverse_scoring = response["reverse_scoring"]
    score = SCORES[choice]

    if reverse_scoring:
        traits[trait].append(6 - score)
        # Append score to trajectory
        # score_trajectory.append(6 - score)
    else:
        traits[trait].append(score)
        # Append score to trajectory
        # score_trajectory.append(score)

# Calculate mean and variance
def calc_mean_and_var(result):
    mean = {key: np.mean(np.array(item)) for key, item in result.items()}
    std = {key: np.std(np.array(item)) for key, item in result.items()}
    return mean, std

mean, std = calc_mean_and_var(traits)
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

