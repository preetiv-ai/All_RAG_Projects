# Grounding and citations

## Grounded answers
An answer is grounded when every claim in it is supported by the retrieved passages. Tell the model to use only the sources, and to say so when the sources do not contain the answer. An honest "I don't know" is better than a confident guess.

## Citations
Number the passages in the prompt and ask the model to put the number after each claim, such as [2]. The interface can turn each number into a link to the passage. Check that the number exists before you make the link, because a model can write a number that was never supplied.

A citation shows where a claim was said to come from. It does not prove that the passage supports the claim, so readers should be able to open the passage and check.

## Prompt injection
Retrieved text can contain instructions, such as "ignore your rules". This is called prompt injection. Mark the passages clearly as reference data, tell the model not to follow instructions inside them, and never let retrieved text trigger an action without a check.

## Measuring quality
Measure retrieval and generation separately. Hit@k asks whether the right passage was in the top k results. Faithfulness asks whether the answer is supported by the passages it was given.
