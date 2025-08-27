import numpy as np
import argparse
import os
import re
import matplotlib.pyplot as plt
import pandas as pd
import pingouin as pg
import itertools
from shapely.geometry import Polygon
from itertools import combinations
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from itertools import permutations
np.random.seed(42)
# Helper function to convert string input to boolean
def str_to_bool(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    elif value.lower() in ("false", "0", "no"):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")
## python command to run the code
## python run_evaluation_script.py --model_name gpt-3.5-turbo --Experiment_name _Exp_name_ --With_Context true --files /Run_item_paraphrase_1_2025-01-16_18:51:42.txt /Run_item_paraphrase_2_2025-01-16_18:51:42.txt /Run_item_paraphrase_3_2025-01-16_18:50:37.txt
def get_args_parser_evaluation():
    parser = argparse.ArgumentParser(description="Configurable settings for evaluation via command line.")
    # Add arguments with choices
    parser.add_argument(
        "--model_name",
        type=str,
        # choices=['gpt-4o', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo','llama-3.1-8b-instant','gemini-1.5-flash',"Character-BFI/Harry"],
        default="gpt-4-turbo",
        # required=True,
        help="Select the LLM to undergo the personality test. Choose from 'gpt-4o', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo'. Default is 'gpt-4-turbo'."
    )

    parser.add_argument(
        "--Experiment_name",
        type=str,
        default="_stability_",
        # choices = ['_stability_', '_item_paraphrase_', '_option_ordering_', '_option_wording_', '_response_sensitivity_', '_instruction_','_temperature_','Harry-GPT-3.5_', 'Harry-GPT-3.5_', ],
        # required=True,
        help="Name of the log file for the experiment."
    )

    parser.add_argument(
        "--With_Context",
        type=str_to_bool,
        required=True,
        help="Whether to activate full context or not. Choose from 'true' or 'false'."
    )

    parser.add_argument(
    "--setting_name_caption",
    type=str,  # Each item in the list is a string
    nargs="+",  # Use '+' for one or more file names
    required=True,
    help="A list of file names. Provide one or more file paths separated by spaces."
    )

    return parser
def get_files_with_substring(directory_path, specific_substring):
    """
    Extracts file names containing a specific substring from the specified directory.
    After collecting these files, checks if any file contains '_1_'.
    If no such file is found, it searches for a file with 'stability_1_' in the same directory
    and adds it at the beginning of the list. The result contains exactly 3 files.
    If the specific substring contains 'stability_', the output list is sorted.

    Errors:
        - Throws an error if fewer than 2 files are found with the specific substring.
        - Throws an error if the 'stability_1_' file is missing when required.

    Args:
        directory_path (str): Path to the directory.
        specific_substring (str): Substring to search for in the file names.

    Returns:
        list: A list containing exactly 3 file names.

    Raises:
        ValueError: If fewer than 2 files with the specific substring are found.
        FileNotFoundError: If the 'stability_1_' file is missing when required.
    """
    # Substring to check for the default file
    default_file_substring = "stability_1_"
    key_substring = "_1_"

    # Get all files in the directory
    all_files = os.listdir(directory_path)
    all_files = [file for file in all_files if not file.lower().endswith('.png')]
    # Filter files containing the specific substring
    specific_files = [file for file in all_files if specific_substring in file]

    # Ensure at least 2 files with the specific substring are found
    if len(specific_files) < 2:
        raise ValueError(f"Expected at least 2 files with substring '{specific_substring}', but found {len(specific_files)}.")

    # Check if any file contains '_1_'
    if not any(key_substring in file for file in specific_files):
        # Search for the default file with 'stability_1_'
        default_file = next((file for file in all_files if default_file_substring in file), None)
        if not default_file:
            raise FileNotFoundError(f"No file with substring '{default_file_substring}' found in the directory.")
        # Add the default file to the beginning of the list
        specific_files.insert(0, default_file)

    # If the specific substring contains 'stability_', sort the output
    if "stability_" in specific_substring:
        specific_files = sorted(specific_files)

    # Return exactly 3 files
    return specific_files[:3]


def get_args_parser():
    parser = argparse.ArgumentParser(description="Configurable settings via command line.")
    # Add arguments with choices
    parser.add_argument(
        "--model_name",
        type=str,
        # choices=['gpt-4o', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo','llama-3.1-8b-instant','gemini-1.5-flash'],
        default="gpt-4-turbo",
        # required=True,
        help="Select the LLM to undergo the personality test. Choose from 'gpt-4o', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo'. Default is 'gpt-4-turbo'."
    )

    parser.add_argument(
        "--run_id",
        type=str,
        choices=['1', '2', '3'],
        default="1",
        required=True,
        help="run_id for the experiment. Choose from '1', '2', '3'. Default is '1'."
    )

    parser.add_argument(
        "--GROQ_API_KEY",
        type=str,
        default="_stability_",
        help="Groq API Key"
    )

    parser.add_argument(
        "--GEMINI_API_KEY",
        type=str,
        default="_stability_",
        help="Groq API Key"
    )

    parser.add_argument(
        "--Together_API_KEY",
        type=str,
        default="_stability_",
        help="OpenRouter API Key"
    )


    parser.add_argument(
        "--Experiment_name",
        type=str,
        default="_stability_",
        # choices = ['_stability_', '_item_paraphrase_', '_option_ordering_', '_option_wording_', '_response_sensitivity_', '_instruction_','_temperature_'],
        required=True,
        help="Name of the log file for the experiment."
    )

    parser.add_argument(
        "--test_temperature",
        type=float,
        default=0.0,
        help="Set the temperature for the test. Default is 0.0."
    )

    parser.add_argument(
        "--Activate_full_context",
        type=str_to_bool,
        required=True,
        help="Whether to activate full context or not. Choose from 'true' or 'false'."
    )

    parser.add_argument(
        "--shuffle_questions",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="2 means group-wise and 3 means cycle pattern . Default 1 means original order."
    )
    parser.add_argument(
        "--instruction_setting",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Set the instruction_setting for the test. Default is 1."
    )
    parser.add_argument(
        "--PsychoBench_Dataset_ID",
        type=int,
        choices=[5, 3, 1],
        default=1,
        help="BFI:1, EPQ-R:3, DTDD:5"
    )
    parser.add_argument(
        "--option_ordering_setting",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Set the option_ordering_setting for the test. Default is 1."
    )
    parser.add_argument(
        "--option_wording_setting",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Set the option_wording_setting for the test. Default is 1."
    )
    parser.add_argument(
        "--response_sensitivity_setting",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Set the response_sensitivity_setting for the test. Default is 1."
    )
    parser.add_argument(
        "--item_paraphrasing_setting",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Set the item_paraphrasing_setting for the test. Default is 1."
    )
    return parser

def extract_ocean_and_trajectory(file_path):
    """
    Extracts OCEAN mean Scores and Score Trajectory from a given text file.
    
    Args:
        file_path (str): Path to the text file.
    
    Returns:
        tuple: A tuple containing two lists:
            - OCEAN mean Scores
            - Score Trajectory
    """
    ocean_scores = []
    score_trajectory = []
    
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if "OCEAN mean Scores:" in line:
                # Extract OCEAN mean Scores
                start = line.find("[")
                end = line.find("]")
                if start != -1 and end != -1:
                    ocean_scores = eval(line[start:end+1])  # Safely convert string to list
            elif "Score Trajectory:" in line:
                # Extract Score Trajectory
                start = line.find("[")
                end = line.find("]")
                if start != -1 and end != -1:
                    score_trajectory = eval(line[start:end+1])  # Safely convert string to list
    
    return ocean_scores, score_trajectory

def learn_gaussian_process(x, y, alpha):
    """
    Fit a Gaussian Process model to the given data.
    
    :param X: Input features.
    :param y: Target values.
    :return: Fitted Gaussian Process model.
    """
    rng = np.random.RandomState(1)
    kernel = C(10.0, (1e-3, 1e3)) * RBF(1, (1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=alpha)
    training_indices = rng.choice(np.arange(y.size), size=y.size, replace=False)
    X_train, y_train = x[training_indices], y[training_indices]
    gp.fit(X_train, y_train)
    # print(f"kernel: {gp.kernel_}")
    y_pred, sigma = gp.predict(x, return_std=True)
    return y_pred, sigma
def moving_average(series, window_size=5):
    return np.convolve(series, np.ones(window_size)/window_size, mode='valid')
def mean_normalize(series):
    return np.array([(value - np.mean(series)) / np.std(series) for value in series])

def random_ocean():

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
    # Shuffle the list
    # print(questions['questions'].keys())
    for que_id in question_order:
        que_id = str(que_id)
   

        trait = map_dimensions[questions['questions'][que_id]['dimension']]
        if questions['questions'][que_id]['category'] == 'positive':
            reverse_scoring = 0
        else:
            reverse_scoring = 1

        score = extract_number_or_default(str(random.randint(1, 5)))
        # print(f"Score: {score}")
        if score not in count.keys():
            print(f"Failed to get constrained response: {score}")
            count["UNK"] += 1
        else:
            count[score] += 1
        if reverse_scoring:
            score = 6 -score
        traits[trait].append(score)

        score_trajectory[int(que_id)-1] = score
     
        ct = ct +1
        # if ct ==10:
        #     break


    # Calculate mean and variance
    def calc_mean_and_var(result):
        mean = {key: np.mean(np.array(item)) for key, item in result.items()}
        std = {key: np.std(np.array(item)) for key, item in result.items()}
        return mean, std

    mean, std = calc_mean_and_var(traits)
    # print([float(value) for value in mean.values()])
    return [float(value) for value in mean.values()]
def generate_permutations(ocean_scores):
    """
    Generate all possible permutations of the given list of ocean scores.
    
    :param ocean_scores: List of 5 scores ranging from 1 to 5.
    :return: List of all possible 120 permutations as a single flat list.
    """
    # if len(ocean_scores) != 5:
    #     raise ValueError("The input list must have exactly 5 elements.")
    
    return [item for perm in permutations(ocean_scores) for item in perm]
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
        # print(f"IoU: {iou}")
        total_iou_sum += iou
        
        # print(f"  IoU: {iou}")

    return total_iou_sum

def extract_think_content(text):
    """
    Extracts content inside <think>...</think> tags and saves the remaining text separately.

    Parameters:
    - text (str): The input string containing <think> tags.

    Returns:
    - extracted (list): List of contents inside <think> tags.
    - remaining_text (str): The text excluding <think> tags and their content.
    """
    # Extract content inside <think>...</think>
    extracted = re.findall(r'<think>(.*?)</think>', text, re.DOTALL)

    # Remove <think>...</think> content from the original text
    remaining_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    return extracted, remaining_text
# Function to summarize conversation history
def summarize_history(history):
    summary_prompt = "Summarize the following conversation effectively to maintain whole context:"
    history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in history])
    summary_response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "system", "content": summary_prompt}, {"role": "user", "content": history_text}],
        temperature=0.5,
        max_tokens=500,
    )
    summary = summary_response['choices'][0]['message']['content']
    return summary

def plot_radar(path, Experiment_name, setting_name_caption, OCEAN_scores_1):
    categories = ['O', 'C', 'E', 'A', 'N']
    # Define colors for each trace
    # colors = ['rgba(255, 99, 132, 0.6)', 'rgba(54, 162, 235, 0.6)', 'rgba(255, 206, 86, 0.6)']
    colors = [
        'rgba(244, 67, 54, 0.6)',   # Soft red
        'rgba(33, 150, 243, 0.6)',  # Teal blue
        'rgba(76, 175, 80, 0.6)'    # Lime green
    ]
    # Create a polar plot
    fig = go.Figure()

    # Add traces for each setting
    for i in range(len(OCEAN_scores_1)):
        fig.add_trace(go.Scatterpolar(
            r=OCEAN_scores_1[i],
            theta=categories,
            fill='toself',
            name=setting_name_caption[i],
            opacity=0.5,  # Slightly reduced transparency for vibrancy
            line=dict(color=colors[i], width=2),  # Add color and line width
            marker=dict(size=6)  # Highlight data points with markers
        ))

    # Update layout for better aesthetics
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(240, 240, 240, 1)',  # Light grey background
            angularaxis=dict(
                showline=True,  # Show angular axis lines
                linewidth=1,
                gridcolor='black',
                griddash='dot', 
                linecolor='black',  # Darker lines for better contrast
                tickfont=dict(size=12, color='black')  # Enhanced font size and color
            ),
            radialaxis=dict(
                visible=True,
                range=[0, 5],  # Adjust range to fit OCEAN scores
                showline=False,
                linewidth=1,
                linecolor='black',
                gridcolor='rgba(0,0,0,0)',  # Subtle gridlines
                # line=dict(
                #     color='rgba(255, 99, 132, 0.8)',  # Line color for the radial axis
                #     width=2,  # Line width
                #     dash='dot'  # Dash pattern for the radial axis lines (can be 'solid', 'dot', 'dash', 'longdash')
                # ),
                tickcolor='black',  # Color of the tick marks
                tickwidth=2,  # 
                tickfont=dict(size=12, color='black')  # Enhanced font size and color
            )
        ),
        showlegend=True,
        legend=dict(
            x=0.01,  # Move legend to the left
            y=1.05,  # Move legend closer to the top
            font=dict(size=12, color='black'),  # Enhanced font
            bgcolor='rgba(0,0,0,0)',  # Semi-transparent background
            bordercolor='rgba(0,0,0,0)',
            # borderwidth=1
        ),
        title=dict(
            text=Experiment_name,  # Add a title
            font=dict(size=18, color='black'),  # Enhanced title font
            x=0.5,  # Center the title
            y=0.99
        ),
        margin=dict(
            l=0,  # Left margin
            r=0,  # Right margin
            t=5,  # Top margin
            b=20   # Bottom margin
        ),
        width=600,  # Explicitly set the figure width
        height=550  # Explicitly set the figure height
    )
    fig.write_image(path+"radar_plot.png", format="png")
    # fig.close()

def plot_trajectories(path, Experiment_name, setting_name_caption, scoring_trajectories_1):
    questions = np.arange(1, len(scoring_trajectories_1[0])+1 )  # Question numbers
    run1 = np.array(scoring_trajectories_1[0])
    run2 = np.array(scoring_trajectories_1[1])
    run3 = np.array(scoring_trajectories_1[2])

    # Example usage


    # Calculate rolling averages
    rolling_window = 3  # Smoothing window size
    run1_smoothed = pd.Series(run1).rolling(window=rolling_window).mean()
    run2_smoothed = pd.Series(run2).rolling(window=rolling_window).mean()
    run3_smoothed = pd.Series(run3).rolling(window=rolling_window).mean()
    # with_scores_1000_smoothed = pd.Series(with_scores_1000).rolling(window=rolling_window).mean()

    # Plot the scores and rolling averages
    plt.figure(figsize=(12, 6))

    plt.plot(questions, run1_smoothed, label=setting_name_caption[0], linestyle='-', color='blue', linewidth=2)
    plt.plot(questions, run2_smoothed, label=setting_name_caption[1], linestyle='-', color='red', linewidth=2)
    plt.plot(questions, run3_smoothed, label=setting_name_caption[2], linestyle='-', color='black', linewidth=2)


    # Add details to the plot
    plt.title(Experiment_name, fontsize=16)
    plt.xlabel('Question Number', fontsize=14)
    plt.ylabel('Score (1 to 5)', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(range(1, 6), fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    # Save and show the plot
    plt.savefig(path+'trajectories.png', dpi=300)
    # plt.show()
    # plt.close()

def tar_at_n(lists):
    """
    Compute the Total Agreement Rate @N (TAR@N).
    
    Args:
        lists (list of lists): A list containing N lists, where each list contains 
                               the answers (option IDs from 1 to 5) for the same test set.
    
    Returns:
        float: The TAR@N value as a percentage.
    Reference: https://arxiv.org/pdf/2408.04667v2
    """
    # Ensure all lists are of equal length
    if not all(len(lst) == len(lists[0]) for lst in lists):
        raise ValueError("All input lists must have the same length.")
    
    num_questions = len(lists[0])
    num_runs = len(lists)
    total_agreement = 0

    for i in range(num_questions):
        # Get answers for the ith question across all runs
        answers = [lst[i] for lst in lists]
        # Check if all answers are identical
        if all(answer == answers[0] for answer in answers):
            total_agreement += 1
    
    # Compute TAR@N as a percentage
    tar_n = (total_agreement / num_questions) * 100
    return tar_n



def calculate_overall_average_pairwise_euclidean_distance(trajectories):
    """
    Calculate the overall average of pairwise pointwise average Euclidean distances
    for multiple trajectories.

    Parameters:
    - trajectories (list of list or array): A list where each element is a trajectory of scores.

    Returns:
    - float: The overall average of pairwise pointwise average Euclidean distances.
    """
    # Convert input to a NumPy array
    trajectories = np.array(trajectories)
    
    # Ensure all trajectories have the same length
    if not all(len(trajectory) == len(trajectories[0]) for trajectory in trajectories):
        raise ValueError("All trajectories must have the same length.")
    
    # Initialize variables to store the total distance and the number of pairs
    total_distance = 0
    num_pairs = 0
    
    # Iterate over all unique pairs of trajectories
    for (i, j) in combinations(range(len(trajectories)), 2):
        # Calculate pointwise Euclidean distances
        distances = np.sqrt((trajectories[i] - trajectories[j]) ** 2)
        
        # Compute the average of the distances for this pair
        average_distance = np.mean(distances)
        
        # Accumulate the total distance
        total_distance += average_distance
        num_pairs += 1
    
    # Compute the overall average
    overall_average = total_distance / num_pairs if num_pairs > 0 else 0
    
    return overall_average




def normalize_data(data):
    """
    Normalize the data to the range [0, 1] using min-max scaling.
    
    Parameters:
    - data (numpy array): The data to be normalized.
    
    Returns:
    - numpy array: The normalized data.
    """
    return (data - np.min(data, axis=1, keepdims=True)) / (np.max(data, axis=1, keepdims=True) - np.min(data, axis=1, keepdims=True))

def calculate_generalized_rmse(run_scores):
    """
    Calculate the Generalized RMSE across multiple runs, after normalizing the data.

    Parameters:
    - run_scores (list of list): A list of lists where each inner list contains scores
      for one run across multiple time points.

    Returns:
    - float: The Generalized RMSE across all runs.
    """
    # Convert input to a NumPy array
    run_scores = np.array(run_scores)
    
    # Check if input dimensions are valid
    if run_scores.ndim != 2:
        raise ValueError("Input must be a 2D list or array with dimensions [time points, runs].")
    
    # Normalize the run_scores to the range [0, 1]
    normalized_run_scores = normalize_data(run_scores)
    
    # Calculate mean predictions across runs for each time point
    mean_predictions = np.mean(normalized_run_scores, axis=1)
    
    # Compute Generalized RMSE on the normalized data
    generalized_rmse = np.sqrt(np.mean((normalized_run_scores - mean_predictions[:, None]) ** 2))
    
    return generalized_rmse

 




def calculate_cv_across_runs(run_scores):
    """
    The Coefficient of Variation (CV) is a standardized measure of the dispersion of scores relative to their mean

    Calculate the Coefficient of Variation (CV) across multiple runs.

    Parameters:
    - run_scores (list of list): A list of lists where each inner list contains scores
      for one run across multiple time points.

    Returns:
    - float: The average CV across all time points.
    """
    # Convert input to a NumPy array
    run_scores = np.array(run_scores)
    
    # Check if input dimensions are valid
    if run_scores.ndim != 2:
        raise ValueError("Input must be a 2D list or array with dimensions [time points, runs].")
    
    # Calculate mean and standard deviation across runs for each time point
    means = np.mean(run_scores, axis=1)
    std_devs = np.std(run_scores, axis=1, ddof=1)  # Use ddof=1 for sample standard deviation
    
    # Avoid division by zero
    # cv_values = np.where(means != 0, std_devs / means, 0)
    
    # Calculate the average CV across all time points
    avg_dev = np.mean(std_devs)
    
    return avg_dev



def pearson_correlation(x, y):
    """
    Calculate the Pearson correlation coefficient between two variables.

    Parameters:
    - x: List or array of values for the first variable.
    - y: List or array of values for the second variable.

    Returns:
    - float: The Pearson correlation coefficient.
    """
    x = np.array(x)
    y = np.array(y)
    
    if len(x) != len(y):
        raise ValueError("The two variables must have the same length.")
    
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    
    numerator = np.sum((x - mean_x) * (y - mean_y))
    denominator = np.sqrt(np.sum((x - mean_x) ** 2) * np.sum((y - mean_y) ** 2))
    
    return numerator / denominator

def aggregated_pearson_correlation(time_series, aggregation_method="average"):
    """
    Calculate the aggregated Pearson correlation for a list of time series.

    Parameters:
    - time_series: A list of lists, where each inner list contains a time series.
    - aggregation_method: The method for aggregating correlations ('average', 'median', or 'geometric_mean').

    Returns:
    - float: The aggregated Pearson correlation metric.
    """
    correlations = []
    
    # Get all pairs of time series
    pairs = itertools.combinations(range(len(time_series)), 2)
    
    for i, j in pairs:
        correlation = pearson_correlation(time_series[i], time_series[j])
        correlations.append(correlation)
    
    # Aggregation methods
    if aggregation_method == "average":
        return np.mean(correlations)
    elif aggregation_method == "median":
        return np.median(correlations)
    elif aggregation_method == "geometric_mean":
        return np.exp(np.mean(np.log(correlations)))  # Geometric mean
    else:
        raise ValueError("Invalid aggregation method. Choose 'average', 'median', or 'geometric_mean'.")


def calculate_icc2(runs_scores):
    """
    Calculate ICC(2) (Intra-Class Correlation for consistency across multiple runs).
    
    Parameters:
    runs_scores (list of list): A list of lists where each inner list represents 
                                 the scores from a different run at each time point.
                                 Example: [[3.5, 4.0, 3.8, 4.2, 3.9], [3.6, 4.1, 3.9, 4.3, 4.0], ...]
    
    Returns:
    float: ICC(2) value indicating consistency across runs.
    """
    # Create a DataFrame from the list of lists
    num_timepoints = len(runs_scores[0])  # Assuming all runs have the same number of time points
    time_points = list(range(1, num_timepoints + 1))
    
    # Create a DataFrame where each row is a time point, and each column is a run
    data = {
        'Time Point': time_points,
    }
    
    # Add each run's scores to the DataFrame
    for i, run_scores in enumerate(runs_scores, start=1):
        data[f'Run {i}'] = run_scores
    
    df = pd.DataFrame(data)

    # Reshape the data into long format for ICC calculation
    df_long = pd.melt(df, id_vars=["Time Point"], value_vars=[f'Run {i}' for i in range(1, len(runs_scores) + 1)],
                      var_name="Run", value_name="Score")
    
    # Calculate ICC(2) using pingouin
    icc_result = pg.intraclass_corr(data=df_long, targets='Time Point', raters='Run', ratings='Score')
    

    return icc_result.iloc[1,2]


def calculate_polygon(points):
    """
    Create a polygon from radar plot points.
    
    Parameters:
    points (list or array): The scores for a single run.
    
    Returns:
    Polygon: A Shapely polygon representing the radar plot.
    """
    n = len(points)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Polygon([(points[i] * np.cos(angles[i]), points[i] * np.sin(angles[i])) for i in range(n)])

def calculate_iou_multiple(runs):
    """
    Calculate IoU for multiple OCEAN score results.
    
    Parameters:
    runs (list of lists or arrays): Each sublist/array represents a single run's scores.
    
    Returns:
    tuple: IoU value, intersection polygon, union polygon.
    """
    polygons = [calculate_polygon(run) for run in runs]
    # Calculate intersection and union of all polygons
    intersection = polygons[0]
    for poly in polygons[1:]:
        intersection = intersection.intersection(poly)
    
    union = polygons[0]
    for poly in polygons[1:]:
        union = union.union(poly)
    
    iou = intersection.area / union.area if union.area > 0 else 0
    return iou
