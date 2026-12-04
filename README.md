# Male Beauty Historical Archive

Can CLIP recognize ideas of male beauty from different times and cultures? Where does it get things wrong?

[Presentation](presentation/index.html) · Download the repository and open this file in a browser.

## What I tried

I first changed the words I gave CLIP. Then I labeled 37 artworks, expanded to 106, and compared two image models and two classifiers.

## What I found

### 1. Does changing the prompt make a difference?

I asked CLIP about six visible attributes in 21 images using three prompt styles. CLIP made its predictions without training on these images.

| Prompt comparison | Predictions that changed |
|---|---:|
| Basic vs. descriptive | 49/126 |
| Basic vs. historical | 43/126 |
| Descriptive vs. historical | 28/126 |

Wording changed what CLIP predicted. This comparison measured agreement between prompts. It did not establish which wording was more accurate. [Earlier prompt runs and separate zero-shot scoring](results/zero_shot_summary.csv)

### 2. Does changing the model or classifier help?

Within each round, the four models used the same training and test images. The table counts correct answers out of the known test answers across seven shared categories. The detailed results cover all ten.

| Model | 37 images | 106 images |
|---|---:|---:|
| CLIP + Linear | 24/33 | 81/104 |
| CLIP + Small neural network | 23/33 | 79/104 |
| ImageNet ViT + Linear | 24/33 | 82/104 |
| ImageNet ViT + Small neural network | 24/33 | 79/104 |

The four models performed similarly. A more complex classifier did not improve the overall results in these experiments.

## Back to the big question

The experiments show how much the predictions changed and how often the models agreed with my labels. Some categories had few or no Yes examples in the test set. Judging the historical and cultural meaning of male beauty needs more artworks, sources, and perspectives.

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
