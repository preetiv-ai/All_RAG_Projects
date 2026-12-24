# Attention, in my own words

## What it does
Each word asks a question (query), every other word offers a label (key), and the match decides how much of that word's content (value) gets mixed in.

## Why divide by the square root of the key size
Dot products grow with the number of dimensions. Large scores push softmax into a corner where one weight is nearly 1 and the gradients vanish. Dividing by the square root of the key size keeps the scores in a workable range.

## Multi-head
Several small attentions run side by side so that one can follow grammar while another follows meaning. Their outputs are joined and projected back.
