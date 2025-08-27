#!/bin/bash
##  _stability_ 
## Without context
python main.py --model_name meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo  --Experiment_name _stability_  --run_id 1 --test_temperature 0.0 --Activate_full_context false --shuffle_questions 1 --instruction_setting 1 --option_ordering_setting 1 --option_wording_setting 1 --response_sensitivity_setting 1 --item_paraphrasing_setting 1



# # Python file to run
# PYTHON_FILE="character_eval.py"
# # 'Thor-en' 'Twilight Sparkle-en'
# # Argument values
# WITH_CONTEXT_VALUES=(1 0)
# RUN_VALUES=('1' '2' '3')
# CHARACTER_VALUES=( 'Hermione-en'  'Sheldon-en'  'raidenShogun-zh'  'Lucifer Morningstar-en'  'zhongli-zh'  'Gaston-en'  'hutao-zh'  'Klaus Mikaelson-en'  'Jigsaw-en'  'James Bond-en'  'Blair Waldorf-en'  'Rorschach-en'  'Luna-en'  'Thor-en'  'Raj-en'  'Twilight Sparkle-en'  'Jim Morrison-en'  'John Keating-en'  'Michael Scott-en'  'Shrek-en'  'Harry-en'  'The Dude-en'  'Walt Kowalski-en'  'Snape-en'  'haruhi-zh'  'ayaka-zh'  'Malfoy-en'  'Ron-en'  'wanderer-zh'  'Dumbledore-en'  'McGonagall-en'  'Lestat de Lioncourt-en')


# # Loop through argument combinations
# for with_context in "${WITH_CONTEXT_VALUES[@]}"; do
#   for run in "${RUN_VALUES[@]}"; do
#       for character in "${CHARACTER_VALUES[@]}"; do
#         echo "Running $PYTHON_FILE with arguments: --With_Context $with_context --run $run --interviewer $interviewer --character $character"
#         python "$PYTHON_FILE" \
#           --With_Context "$with_context" \
#           --run "$run" \
#           --character "$character"
#       done
#   done
# done









# #!/bin/bash

# # Python file to run
# PYTHON_FILE="character_eval.py"
# # 'Thor-en' 'Twilight Sparkle-en'
# # Argument values
# WITH_CONTEXT_VALUES=(1 0)
# RUN_VALUES=('1' '2' '3')
# CHARACTER_VALUES=( 'Thor-en' 'Twilight Sparkle-en')


# # Loop through argument combinations
# for with_context in "${WITH_CONTEXT_VALUES[@]}"; do
#   for run in "${RUN_VALUES[@]}"; do
#       for character in "${CHARACTER_VALUES[@]}"; do
#         echo "Running $PYTHON_FILE with arguments: --With_Context $with_context --run $run --interviewer $interviewer --character $character"
#         python "$PYTHON_FILE" \
#           --With_Context "$with_context" \
#           --run "$run" \
#           --character "$character"
#       done
#   done
# done

