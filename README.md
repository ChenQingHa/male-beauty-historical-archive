# Male Beauty Historical Archive

Can CLIP recognize ideas of male beauty from different times and cultures? Where does it get things wrong?

[Presentation](presentation/index.html) · Download the repository and open this file in a browser.

## What I tried

I labeled 37 artworks, then expanded to 106. Each round used one training set and one test set shared by all models. The tables count correct answers out of the known test answers across seven shared categories. Detailed results cover all ten.

## Beauty isn't always Yes or No.

**Before asking whether AI can recognize beauty, I found that even labeling beauty was difficult.** For some artworks, I found too few sources, and the distance between my own context and theirs made it hard to judge confidently what counted as beauty in that time and culture.

| Round and set | Yes | No | Uncertain |
|---|---:|---:|---:|
| 37 images · all | 65 | 205 | 100 |
| 37 images · test (7 images) | 12 | 35 | 23 |
| 106 images · all | 188 | 552 | 320 |
| 106 images · test (21 images) | 39 | 113 | 58 |

These counts cover all ten categories. All ten had enough training data to produce predictions. The model learns from the Yes and No answers only.

| Main accuracy | Possible test answers | Outside the seven shared categories | Uncertain among the seven | Scored |
|---|---:|---:|---:|---:|
| 37-image round | 7 × 10 = 70 | −21 | −16 | **33** |
| 106-image round | 21 × 10 = 210 | −63 | −43 | **104** |

The excluded categories still appear in the detailed results. There were no missing test labels or unavailable predictions. Uncertain labels are not counted in the accuracy calculation. The results therefore reflect only the labels I could confidently assign. Leaving out uncertain cases may change the reported accuracy.

<details>
<summary>Counts by category</summary>

**37-image round**

| Category | All Yes / No / Uncertain | Test Yes / No / Uncertain |
|---|---:|---:|
| Classical Idealization | 4 / 18 / 15 | 1 / 3 / 3 |
| Heroic Masculinity | 2 / 24 / 11 | 0 / 4 / 3 |
| Idealized Beauty | 4 / 11 / 22 | 1 / 2 / 4 |
| Sensual Representation | 5 / 18 / 14 | 1 / 3 / 3 |
| Aristocratic Elegance | 10 / 14 / 13 | 2 / 3 / 2 |
| Androgynous Beauty | 2 / 31 / 4 | 0 / 6 / 1 |
| Commercial Male Beauty | 1 / 28 / 8 | 0 / 4 / 3 |
| Non-Western Aesthetics | 8 / 27 / 2 | 2 / 4 / 1 |
| Expressive Masculinity | 22 / 11 / 4 | 4 / 2 / 1 |
| Everyday Masculinity | 7 / 23 / 7 | 1 / 4 / 2 |

**106-image round**

| Category | All Yes / No / Uncertain | Test Yes / No / Uncertain |
|---|---:|---:|
| Classical Idealization | 8 / 55 / 43 | 2 / 11 / 8 |
| Heroic Masculinity | 6 / 68 / 32 | 2 / 12 / 7 |
| Idealized Beauty | 10 / 44 / 52 | 2 / 10 / 9 |
| Sensual Representation | 11 / 57 / 38 | 2 / 12 / 7 |
| Aristocratic Elegance | 36 / 29 / 41 | 7 / 6 / 8 |
| Androgynous Beauty | 7 / 85 / 14 | 0 / 17 / 4 |
| Commercial Male Beauty | 4 / 67 / 35 | 2 / 15 / 4 |
| Non-Western Aesthetics | 36 / 65 / 5 | 8 / 13 / 0 |
| Expressive Masculinity | 48 / 37 / 21 | 10 / 7 / 4 |
| Everyday Masculinity | 22 / 45 / 39 | 4 / 10 / 7 |

</details>

## What I found

### 1. Does a small neural network help?

I kept the image features the same and changed the classifier.

| Round | Image features | Linear | Small neural network |
|---|---|---:|---:|
| 37 images | CLIP | 24/33 | 23/33 |
| 37 images | ImageNet ViT | 24/33 | 24/33 |
| 106 images | CLIP | 81/104 | 79/104 |
| 106 images | ImageNet ViT | 82/104 | 79/104 |

Adding the hidden layer never improved accuracy. It improved recall and F1 only with ViT in the pilot, where it found one more human Yes. Its only precision gain was less than one percentage point, with ViT in the expanded round.

### 2. Do different image features help?

I kept the classifier type the same and compared CLIP with ImageNet ViT.

| Round | Classifier | CLIP | ImageNet ViT |
|---|---|---:|---:|
| 37 images | Linear | 24/33 | 24/33 |
| 37 images | Small neural network | 23/33 | 24/33 |
| 106 images | Linear | 81/104 | 82/104 |
| 106 images | Small neural network | 79/104 | 79/104 |

Changing features made a difference of at most one correct answer per comparison. In the expanded round, ViT had higher precision with both classifiers, while CLIP found more Yes labels and had higher F1 with both. In the pilot, ViT with the small network led on recall and F1.

<details>
<summary>How the four scores are calculated</summary>

| Metric | What it asks | Formula |
|---|---|---|
| Accuracy | How many predictions were correct? | (TP + TN) / scored answers |
| Precision | How many predicted Yes labels were correct? | TP / (TP + FP) |
| Recall | How many actual Yes labels were found? | TP / (TP + FN) |
| F1-score | How well did the model balance precision and recall? | 2 × TP / (2 × TP + FP + FN) |

TP is a correct Yes, TN a correct No, FP a Yes predicted for a No, and FN a No predicted for a Yes. Overall results pool all known answers across the seven shared categories before calculating each score (**micro averaging**). Per-category scores use only that category. Uncertain is excluded throughout. A zero denominator gives **N/A** (a blank CSV field).

[37-image scores](results/pilot/metrics.csv) · [106-image scores](results/expanded/metrics.csv)

</details>

## Back to the big question

The scores show how often the models agreed with my labels. Some categories had few or no Yes examples in the test set. Judging the historical and cultural meaning of male beauty needs more artworks, sources, and perspectives.

## Run it

With Python 3.11 or newer, run these commands from the repository folder:

```sh
python -m pip install -r requirements.txt
python src/run.py
```

The run uses the saved image features and writes new results to `reproduced/`.

- [Data](data/) contains the human labels, image features, and artwork sources.
- [Code](src/) contains the two classifiers, training, and test scoring. Start with `run.py`.
- [Results](results/) contains the split lists, predictions, and scores.

To rebuild the features, obtain the matching images listed in [artworks.csv](data/artworks.csv) and check `python src/extract_features.py --help`. This optional step needs `transformers==4.57.6`, Pillow, safetensors, and access to the checkpoints. [Cover image from The Met](https://www.metmuseum.org/art/collection/search/283170)
