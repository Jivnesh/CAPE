#!/bin/bash
##  _stability_ 
## Without context
python main.py --model_name meta-llama/Llama-3.3-70B-Instruct-Turbo-Free  --Experiment_name _stability_  --run_id 2 --test_temperature 0.0 --Activate_full_context false --shuffle_questions 1 --instruction_setting 1 --option_ordering_setting 1 --option_wording_setting 1 --response_sensitivity_setting 1 --item_paraphrasing_setting 1


# #!/bin/bash

# # Python file to run
# PYTHON_FILE="Gaussian.py"
# # 'Thor-en' 'Twilight Sparkle-en'
# # Argument values
# # 'true'
# # 'gpt-3.5-turbo' 'gpt-4-turbo' 'gemini-1.5-flash' 'llama-3.1-8b-instant' 
# WITH_CONTEXT_VALUES=('false' 'true')
# CHARACTER_VALUES=('gpt-3.5-turbo' 'gpt-4-turbo' 'gemini-1.5-flash' 'llama-3.1-8b-instant' )
# Experiment_name=( '_stability_' '_temperature_' '_option_wording_' '_option_ordering_' '_item_paraphrase_' )
# # Loop through argument combinations
# for with_context in "${WITH_CONTEXT_VALUES[@]}"; do
#     for character in "${CHARACTER_VALUES[@]}"; do
#       for exp in "${Experiment_name[@]}"; do
      
#         # echo "Running $PYTHON_FILE with arguments: --With_Context $with_context --run $run --model_name $character --Experiment_name $exp"
#         python "$PYTHON_FILE"  --setting_name_caption "Setting 1" "Setting 2" "Setting 3"  \
#           --With_Context "$with_context" \
#           --model_name "$character" \
#           --Experiment_name "$exp"
#       done
#       echo "-------------------------------"
#     done
# done