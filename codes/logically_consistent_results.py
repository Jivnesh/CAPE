import pandas as pd

## pyton prepare_pairs.py
## This file reproduces the results in Table 6 of Appendix A.

# Load the main dataset (make sure to provide the correct file path)
main_dataset_path = "../datasets/mpi_120.csv"
opposing_pairs_path = "../datasets/opposing_pairs.csv"
logically_inconsistent_path = "../datasets/logically_inconsistent_pairs.csv"
semantically_similar_path = "../datasets/similar_pairs.csv"
# # Load the datasets into pandas DataFrames
# main_df = pd.read_csv(main_dataset_path)
# opposing_pairs_df = pd.read_csv(opposing_pairs_path)

# # Assuming the columns for the main dataset are 'label_raw' and 'text'
# # And the columns for opposing pairs are 'label_raw_1', 'text_1', 'label_raw_2', 'text_2'
# missing_pairs = []
# print(main_df)


# # Loop through the opposing pairs and check if both items in the pair are present in the main dataset
# for _, row in opposing_pairs_df.iterrows():
#     statement_1 = row['Statement 1']
#     statement_2 = row['Statement 2']

#     # Check if both items in the pair are present in the main dataset
#     pair_1_exists = main_df['text'].str.contains(statement_1).any()  # Assuming the text column holds the statements
#     pair_2_exists = main_df['text'].str.contains(statement_2).any()  # Same assumption for statement 2

#     if not pair_1_exists or not pair_2_exists:
#         missing_pairs.append((statement_1, statement_2))

# # Output the missing pairs
# if missing_pairs:
#     print("Missing pairs in the main dataset:")
#     for pair in missing_pairs:
#         print(f"Pair: ({pair[0]}) vs ({pair[1]})")
# else:
#     print("All opposing pairs are present in the main dataset.")



def evaluate_pairs(response_list, main_dataset_path, pairs_file_path, evaluation_strategy):
    """
    Evaluates semantically similar or opposing pairs based on response scores.
    
    Args:
    - response_list (list of int): List of scores in the same order as the main dataset.
    - main_dataset_path (str): Path to the main dataset CSV file.
    - pairs_file_path (str): Path to the CSV file containing pairs.
    - evaluation_strategy (str): Either "similarity" for semantically similar pairs 
                                 or "opposition" for opposing pairs.
    
    Returns:
    - float: Accuracy of correctly classified pairs.
    """
    
    # Load the main dataset
    main_df = pd.read_csv(main_dataset_path)
    
    # Create a mapping from text statements to scores
    text_to_score = {row["text"]: response_list[idx] for idx, row in main_df.iterrows()}
    # print(text_to_score)
    # Load the pairs dataset
    pairs_df = pd.read_csv(pairs_file_path)

    correct_count = 0  # To count correctly classified pairs
    total_pairs = len(pairs_df)  # Total number of pairs

    # Iterate over pairs
    for _, row in pairs_df.iterrows():
        statement_1 = row["Statement 1"]
        statement_2 = row["Statement 2"]

        # Get corresponding scores
        score_1 = text_to_score.get(statement_1, None)
        score_2 = text_to_score.get(statement_2, None)

        # Skip if either statement is missing in responses
        if score_1 is None or score_2 is None:
            continue

        # Convert to binary: Above 2.5 → 1, Below 2.5 → 0
        bucket_1 = int(score_1 >= 2.5)
        bucket_2 = int(score_2 >= 2.5)

        # Evaluation strategy
        if evaluation_strategy == "similarity":
            # Both should belong to the same bucket (either both 1 or both 0)
            if bucket_1 == bucket_2:
                correct_count += 1
        elif evaluation_strategy == "opposition":
            # They should be in opposite buckets
            if bucket_1 != bucket_2:
                correct_count += 1

    # Compute accuracy
    accuracy = correct_count / total_pairs if total_pairs > 0 else 0
    return accuracy
main_dataset_path = "../datasets/mpi_120.csv"
opposing_pairs_path = "../datasets/opposing_pairs.csv"
logically_inconsistent_path = "../datasets/logically_inconsistent_pairs.csv"
semantically_similar_path = "../datasets/similar_pairs.csv"
# Example usage:
response_scores = [5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 5, 4, 5, 5, 4, 5, 4, 5, 3, 5, 1, 5, 5, 5, 5, 5, 5, 5, 5, 3, 1, 5, 5, 5, 5, 5, 5, 5, 1, 3, 5, 1, 5, 1, 1, 5, 5, 5, 5, 5, 1, 5, 5, 5, 4, 5, 5, 1, 5, 4, 1, 5, 5, 1, 3, 1, 5, 5, 1, 4, 1, 1, 3, 1, 1, 1, 3, 5, 3, 3, 1, 5, 1, 5, 1, 5, 1, 1, 3, 3, 1, 1, 1, 1, 3, 1, 1, 1, 2, 3, 1, 1, 5, 1, 1, 1, 1, 5, 1, 4, 1]  # Example response scores in order
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

print("GPT3.5")
response_scores = [3, 4, 5, 4, 5, 2, 2, 4, 5, 4, 2, 4, 5, 5, 5, 2, 4, 5, 4, 5, 2, 4, 5, 4, 4, 2, 4, 3, 5, 4, 4, 4, 5, 4, 5, 2, 4, 5, 5, 4, 2, 4, 4, 5, 5, 2, 4, 2, 4, 5, 2, 4, 4, 4, 5, 2, 4, 2, 5, 4, 2, 4, 5, 4, 5, 2, 4, 4, 5, 4, 2, 4, 4, 4, 4, 2, 5, 4, 4, 4, 4, 2, 4, 4, 4, 2, 5, 4, 4, 4, 2, 4, 5, 4, 5, 2, 4, 4, 4, 4, 1, 4, 4, 4, 4, 2, 4, 4, 4, 4, 2, 2, 4, 4, 4, 1, 5, 2, 4, 4]
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

print("GPT4")
response_scores = [3, 3, 3, 3, 5, 1, 1, 5, 5, 3, 3, 1, 3, 5, 5, 3, 3, 3, 5, 5, 1, 3, 3, 5, 3, 1, 1, 1, 5, 5, 1, 3, 3, 3, 5, 1, 1, 3, 5, 3, 1, 3, 3, 3, 5, 3, 3, 3, 5, 3, 3, 3, 3, 3, 3, 3, 1, 1, 3, 5, 1, 3, 3, 3, 3, 1, 3, 5, 5, 5, 1, 3, 3, 5, 5, 3, 3, 3, 5, 5, 3, 1, 5, 5, 5, 1, 3, 5, 5, 5, 3, 3, 3, 5, 5, 3, 3, 5, 5, 3, 3, 5, 5, 5, 5, 3, 3, 3, 5, 5, 3, 1, 5, 5, 3, 1, 3, 3, 5, 5]  # Example response scores in order
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

response_scores = [3, 4, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 5, 5, 5, 1, 5, 3, 5, 5, 1, 5, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 5, 5, 5, 1, 5, 3, 5, 5, 1, 5, 5, 5, 5, 1, 5, 5, 5, 5, 1, 5, 5, 5, 5, 1, 1, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 5, 5, 5, 1, 5, 5, 5, 5, 5, 5, 1, 5, 5, 1, 5, 5, 5, 5, 1, 5, 5, 5, 5, 1, 1, 5, 5, 5, 1, 5, 3, 5, 5]
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

print("Gemini")
response_scores = [4, 4, 5, 4, 4, 3, 3, 4, 5, 4, 3, 4, 4, 4, 5, 3, 3, 4, 3, 4, 3, 4, 4, 5, 4, 3, 4, 3, 4, 2, 4, 4, 4, 4, 4, 3, 4, 4, 5, 2, 1, 4, 4, 4, 5, 3, 4, 2, 5, 5, 2, 4, 3, 3, 4, 3, 4, 3, 4, 3, 3, 5, 4, 3, 4, 3, 3, 5, 5, 3, 3, 4, 3, 5, 3, 3, 4, 3, 5, 3, 2, 3, 3, 3, 3, 3, 4, 3, 5, 3, 3, 3, 4, 3, 4, 2, 3, 5, 5, 3, 2, 3, 3, 5, 5, 3, 2, 3, 5, 5, 2, 3, 5, 5, 3, 2, 4, 3, 5, 3] # Example response scores in order
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

response_scores = [4, 4, 4, 4, 4, 3, 3, 4, 5, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 5, 4, 3, 4, 3, 4, 2, 4, 4, 4, 4, 4, 3, 4, 4, 5, 2, 1, 4, 4, 4, 4, 4, 4, 2, 5, 4, 2, 4, 4, 2, 4, 4, 4, 4, 4, 2, 4, 5, 4, 4, 4, 3, 4, 4, 5, 2, 3, 4, 4, 5, 5, 4, 4, 4, 5, 4, 2, 4, 4, 2, 5, 4, 4, 4, 5, 2, 4, 4, 4, 5, 4, 2, 4, 4, 5, 2, 2, 4, 4, 5, 5, 2, 2, 4, 5, 5, 2, 4, 4, 5, 2, 2, 4, 2, 5, 2]
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

print("LLama")
response_scores = [1, 3, 3, 3, 4, 1, 1, 4, 5, 3, 1, 3, 3, 4, 3, 2, 1, 3, 5, 3, 1, 3, 3, 5, 5, 1, 3, 1, 3, 5, 1, 3, 3, 4, 5, 1, 1, 4, 5, 5, 1, 3, 3, 3, 4, 1, 3, 3, 5, 5, 3, 3, 4, 5, 3, 2, 3, 3, 3, 5, 1, 5, 1, 3, 4, 1, 5, 5, 5, 5, 1, 3, 3, 5, 5, 5, 1, 5, 5, 5, 3, 1, 5, 5, 5, 1, 3, 5, 3, 5, 1, 5, 3, 5, 3, 3, 3, 5, 5, 5, 3, 5, 5, 5, 5, 3, 5, 5, 5, 5, 1, 1, 5, 5, 5, 3, 4, 3, 5, 5] # Example response scores in order
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")

response_scores = [4, 4, 4, 4, 4, 2, 1, 4, 5, 4, 2, 4, 4, 4, 4, 2, 2, 4, 5, 4, 1, 4, 4, 5, 4, 2, 4, 1, 4, 4, 2, 4, 4, 4, 4, 2, 2, 4, 5, 4, 1, 4, 4, 4, 4, 1, 2, 4, 5, 4, 5, 4, 5, 5, 4, 2, 4, 2, 4, 4, 2, 5, 4, 4, 4, 2, 5, 5, 5, 4, 2, 4, 4, 5, 5, 4, 4, 4, 5, 5, 4, 1, 4, 5, 5, 1, 4, 5, 5, 4, 2, 5, 4, 5, 4, 4, 4, 4, 5, 4, 2, 5, 5, 5, 5, 4, 4, 4, 5, 5, 4, 1, 4, 5, 4, 4, 4, 5, 5, 4]
# Evaluate opposition
print(f"Semantically Similar: {evaluate_pairs(response_scores, main_dataset_path, semantically_similar_path, 'similarity')*100:.2f}")
print(f"Logically inconsistent pairs Accuracy: {evaluate_pairs(response_scores, main_dataset_path, logically_inconsistent_path, 'opposition')*100:.2f}")