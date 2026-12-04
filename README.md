# Male Beauty Historical Archive

Can CLIP recognize ideas of male beauty from different times and cultures? Where does it get things wrong?

[Presentation](presentation/index.html) · Download the repository and open this file in a browser.

## What I tried

I labeled 37 artworks, then expanded to 106. I compared a linear classifier and a small neural network using image features from CLIP and ImageNet ViT. Each round used the same training and test images for every model. Only clear Yes and No answers counted.

## What I found

| Model | 37 images | 106 images |
|---|---:|---:|
| CLIP + Linear | 24/33 | 81/104 |
| CLIP + Small neural network | 23/33 | 79/104 |
| ImageNet ViT + Linear | 24/33 | 82/104 |
| ImageNet ViT + Small neural network | 24/33 | 79/104 |

Each number is correct answers out of the known test answers across seven shared categories. The detailed results include all ten categories.

Three models tied in the first round. In the second, ImageNet ViT with the linear classifier got one more answer right than CLIP with the linear classifier. Some categories had few or no Yes examples in the test set. The scores show how often the models agreed with my labels. Historical and cultural interpretation still needs more evidence.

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
