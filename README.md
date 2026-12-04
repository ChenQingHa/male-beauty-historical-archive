# Male Beauty Historical Archive

Can a general-purpose vision-language model recognize historically and culturally specific ideas of male beauty from images? To what extent can it recognize them, and where does it fail?

## What I tried

I compared two classifiers, a linear model and a small neural network, using frozen image features from CLIP ViT-B/32 and ImageNet ViT-B/16. Within each round, all four conditions used the same training and test images. The 37-image round used 30 for training and 7 for testing. The 106-image round used 85 for training and 21 for testing. All ten attributes were trained and reported. Overall accuracy uses the same seven attributes in both rounds. Only explicit human Yes and No answers contributed to loss and accuracy.

| Model | 37 images | 106 images |
|---|---:|---:|
| CLIP + Linear | 24/33 (72.7%) | 81/104 (77.9%) |
| CLIP + MLP | 23/33 (69.7%) | 79/104 (76.0%) |
| ImageNet ViT + Linear | 24/33 (72.7%) | 82/104 (78.8%) |
| ImageNet ViT + MLP | 24/33 (72.7%) | 79/104 (76.0%) |

Three conditions tied in the pilot. ImageNet ViT + Linear led in the expanded round by one correct answer over CLIP + Linear. In the pilot, Heroic Masculinity, Androgynous Beauty and Commercial Male Beauty had no positive test samples. The expanded test set also had no Androgynous Beauty positives. The available No answers are scored, and positive recognition is unavailable for those cases. The counts are for individual known image–attribute answers. These scores measure agreement with one annotator. Small test sets and uneven historical documentation limit the findings.

## Run it

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -r requirements.txt
python src/run.py
```

The command trains the eight heads from the included image features, reconstructs the seed-42 split, and checks it against the submitted split file. Each head runs for 100 epochs and is scored only after training. New files go to `reproduced/`. CPU results were checked against the submitted records using PyTorch 2.15.0 and NumPy 2.5.5. Small numeric differences may occur on other versions or hardware.

The two human annotation exports are included verbatim. `data/artworks.csv` lists the original artwork sources, recorded rights, screening status, and image hashes. The 106 source image files are kept outside the repository. The compact feature archive is the input needed to reproduce classification. The presentation includes one cover image, *Actor in Samurai Armor*, which the Met marks as public domain. [Met artwork record](https://www.metmuseum.org/art/collection/search/283170)

To rebuild the features, obtain the matching image files from their sources where available and place them at the relative paths in `data/artworks.csv`. The extractor checks their SHA-256 hashes. It uses the two checkpoints pinned in `data/protocol.json`. This step requires `transformers==4.57.6`, `Pillow` and `safetensors` in addition to the base requirements, plus access to the checkpoints. A source may currently serve a different file version.

```sh
python src/extract_features.py /path/to/original/project --output rebuilt_features.npz
python src/run.py --features rebuilt_features.npz --output reproduced_from_images
```

## Where to look

| File | Role |
|---|---|
| `src/data.py` | Read human labels and re-create the fixed split. |
| `src/extract_features.py` | Optional feature extraction with pretrained library models. |
| `src/models.py`, `src/train.py` | The two classifier heads and the training loop. |
| `src/evaluate.py`, `src/run.py` | Score test predictions and run both rounds. |
| `results/` | Saved splits, test predictions, scores, label counts and training losses. |

[Presentation](presentation/index.html) · After downloading the repository, open this file in a browser. The folder contains all assets needed for the presentation.
