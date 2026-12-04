# Male Beauty Historical Archive

Can CLIP recognize ideas of male beauty from different times and cultures? Where does it get things wrong?

[Presentation](presentation/index.html) · Download the repository and open this file in a browser.

## What I tried

I labeled 37 artworks, then expanded to 106. Each round used one training set and one test set shared by all models. The tables count correct answers out of the known test answers across seven shared categories. Detailed results cover all ten.

## What I found

### 1. Does a small neural network help?

I kept the image features the same and changed the classifier.

| Round | Image features | Linear | Small neural network |
|---|---|---:|---:|
| 37 images | CLIP | 24/33 | 23/33 |
| 37 images | ImageNet ViT | 24/33 | 24/33 |
| 106 images | CLIP | 81/104 | 79/104 |
| 106 images | ImageNet ViT | 82/104 | 79/104 |

The small neural network tied once and scored lower in the other three comparisons.

### 2. Do different image features help?

I kept the classifier type the same and compared CLIP with ImageNet ViT.

| Round | Classifier | CLIP | ImageNet ViT |
|---|---|---:|---:|
| 37 images | Linear | 24/33 | 24/33 |
| 37 images | Small neural network | 23/33 | 24/33 |
| 106 images | Linear | 81/104 | 82/104 |
| 106 images | Small neural network | 79/104 | 79/104 |

The image models tied twice. ImageNet ViT got one more answer right in each of the other two comparisons.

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
