# Overfitting

## How I spot it
Training loss keeps falling while validation loss turns upward. The gap between the two is the thing to watch, not either number alone.

## What helped in my projects
Early stopping with a patience of 5 epochs gave the biggest gain. Dropout of 0.3 helped a little. More data beat every trick.

## Mistake to remember
I once scaled features using the whole dataset before splitting it. The test score looked great because information had leaked from the test rows into training.
