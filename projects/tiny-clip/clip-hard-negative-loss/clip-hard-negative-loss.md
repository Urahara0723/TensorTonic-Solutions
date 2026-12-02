## Why the shortcut happens

In a random batch, the caption red circle and blue square almost never competes with blue circle and red square. Both use the same words, so a model that only checks which words appear, a bag of words, still wins nearly every comparison it is shown. Yuksekgonul and colleagues found exactly this in real CLIP models: good retrieval scores, but near chance at telling which attribute goes with which object.

## The fix

Make the training comparisons harder. NegCLIP adds, for each caption, versions with swapped words as extra negatives, so the only way to lower the loss is to read how the words are put together.