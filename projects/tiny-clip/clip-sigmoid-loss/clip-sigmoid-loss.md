## Why drop the softmax

The softmax loss needs the whole row of scores to normalize, which means every device in a large training run must see every other device's embeddings. The sigmoid loss treats each pair as its own binary question, so pairs can be scored in pieces. The SigLIP paper reports that it also does better than the softmax loss at smaller batch sizes, meaning a few thousand pairs, which is small for CLIP-style training.

## Why the bias starts at -10

In a batch of N pairs only N of the N times N combinations match. Starting the bias very negative tells the model that a random pair is almost surely a mismatch, so early training is not spent correcting that imbalance.