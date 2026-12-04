# Male Beauty Historical Archive

**[Explore the interactive project](https://chenqingha.github.io/male-beauty-historical-archive/)**

The website is the main presentation of this project. It includes the complete research process, interactive experiments, four evaluation metrics, and their corresponding findings.

Can a general-purpose vision-language model recognize historically and culturally specific ideas of male beauty from images? To what extent can it recognize them, and where does it fail?

## Let's try. (Out of curiosity.)

Having learned a few machine learning techniques in this course, I wanted to see how far they could take me. I labeled 37 artworks, then expanded to 106. I compared a linear classifier with a small neural network, then compared image features from frozen CLIP and ImageNet ViT. Each round kept one fixed test set for every model.

## Beauty isn't always Yes or No.

**Before asking whether AI can recognize beauty, I found that even labeling beauty was difficult.** Some works had too few sources, and the distance between my own context and theirs made it hard to judge what counted as beauty. I kept all ten categories and skipped Uncertain answers when training and scoring. The main scores compare the same seven categories, with 33 known test answers in the first round and 104 in the second.

## What I found

**Does a small neural network help?** It never got more answers right overall. It did find one extra Yes with ViT in the first round.

**Do different image features help?** CLIP and ViT were at most one correct answer apart. In the second round, ViT's Yes answers were more often right, while CLIP found more of my Yes labels.

Use the interactive website to switch between all four metrics and see how the comparisons change.

<details>
<summary>All four scores and what they show</summary>

| Round | Model | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| 37 images | CLIP + Linear | 72.7% (24/33) | 71.4% | 41.7% | 52.6% |
| 37 images | CLIP + Small neural network | 69.7% (23/33) | 66.7% | 33.3% | 44.4% |
| 37 images | ImageNet ViT + Linear | 72.7% (24/33) | 71.4% | 41.7% | 52.6% |
| 37 images | ImageNet ViT + Small neural network | 72.7% (24/33) | 66.7% | 50.0% | 57.1% |
| 106 images | CLIP + Linear | 77.9% (81/104) | 68.8% | 62.9% | 65.7% |
| 106 images | CLIP + Small neural network | 76.0% (79/104) | 66.7% | 57.1% | 61.5% |
| 106 images | ImageNet ViT + Linear | 78.8% (82/104) | 74.1% | 57.1% | 64.5% |
| 106 images | ImageNet ViT + Small neural network | 76.0% (79/104) | 75.0% | 42.9% | 54.5% |

| Metric | Changing the classifier | Changing the image features |
|---|---|---|
| Accuracy | The small network tied once and scored lower three times. | CLIP and ViT were at most one correct answer apart. |
| Precision | The small network improved slightly in one comparison, with ViT in the second round. | They tied in the first round. ViT's Yes answers were more often right in the second. |
| Recall | With ViT, the small network found one extra Yes in the first round. It found fewer in the other three comparisons. | CLIP found more Yes labels with either classifier in the second round. ViT found more with the small network in the first. |
| F1-score | The small network scored higher once, with ViT in the first round. | CLIP scored higher with either classifier in the second round. In the first round, the linear models tied and ViT scored higher with the small network. |

Each overall score pools the known test answers across the seven shared categories before calculating the metric (micro averaging). Accuracy counts all correct answers. Precision starts from predicted Yes answers, recall starts from human Yes answers, and F1 balances precision and recall. Blank scores mean the metric had no relevant cases.

[37-image results](results/pilot/metrics.csv) | [106-image results](results/expanded/metrics.csv)

</details>

## Run it

With Python 3.11 or newer, run these from the repository folder:

```sh
python -m pip install -r requirements.txt
python src/run.py
```

This uses the saved image features and writes a fresh copy of the results to `reproduced/`.

[Source code](src/) | [Annotations and features](data/) | [Artwork sources](data/artworks.csv) | [Saved results](results/)

## FAIL.

**The big question remains unanswered.** I tested how often the models agreed with my labels. Some categories had few or no Yes examples in the test set. Studying the bigger question would take more images, more reading, and a wider range of cultures and periods.

**A starting point, not an answer.**
