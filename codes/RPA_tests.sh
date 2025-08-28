#!/bin/bash
PYTHON_FILE="RPA_assess.py"
WITH_CONTEXT_VALUES=(1 0)
RUN_VALUES=('1' '2' '3')
CHARACTER_VALUES=( 'Hermione-en'  'Sheldon-en'  'raidenShogun-zh'  'Lucifer Morningstar-en'  'zhongli-zh'  'Gaston-en'  'hutao-zh'  'Klaus Mikaelson-en'  'Jigsaw-en'  'James Bond-en'  'Blair Waldorf-en'  'Rorschach-en'  'Luna-en'  'Thor-en'  'Raj-en'  'Twilight Sparkle-en'  'Jim Morrison-en'  'John Keating-en'  'Michael Scott-en'  'Shrek-en'  'Harry-en'  'The Dude-en'  'Walt Kowalski-en'  'Snape-en'  'haruhi-zh'  'ayaka-zh'  'Malfoy-en'  'Ron-en'  'wanderer-zh'  'Dumbledore-en'  'McGonagall-en'  'Lestat de Lioncourt-en')


for with_context in "${WITH_CONTEXT_VALUES[@]}"; do
  for run in "${RUN_VALUES[@]}"; do
      for character in "${CHARACTER_VALUES[@]}"; do
        echo "Running $PYTHON_FILE with arguments: --With_Context $with_context --run $run --interviewer $interviewer --character $character"
        python "$PYTHON_FILE" \
          --With_Context "$with_context" \
          --run "$run" \
          --character "$character"
      done
  done
done
