#!/bin/bash


# Python file to run
PYTHON_FILE="CAPE_evaluation.py"

WITH_CONTEXT_VALUES=('false' 'true')
llm_name=('gpt-3.5-turbo' 'gpt-4-turbo' 'gemini-1.5-flash' 'claude-3-5-haiku-20241022' 'llama-3.1-8b-instant' 'Llama-3.3-70B-Instruct-Turbo-Free' 'Meta-Llama-3.1-405B-Instruct-Turbo' )
Experiment_name=( '_stability_' '_temperature_' '_option_wording_' '_option_ordering_' '_instruction_' '_item_paraphrase_' )
RUN_VALUES=('1' '2' '3')
# Loop through argument combinations
for with_context in "${WITH_CONTEXT_VALUES[@]}"; do
    echo "TAR ED TC OC"
    for character in "${llm_name[@]}"; do
      for exp in "${Experiment_name[@]}"; do
      
        # echo "Running $PYTHON_FILE with arguments: --With_Context $with_context --run $run --model_name $character --Experiment_name $exp"
        python "$PYTHON_FILE"  --setting_name_caption "Setting 1" "Setting 2" "Setting 3"  \
          --With_Context "$with_context" \
          --model_name "$character" \
          --Experiment_name "$exp"
      done
      echo "-------------------------------"
    done
done