"""Reproduce the two fixed test rounds from the recorded image features."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from data import DATA, load_round, protocol
from evaluate import metrics
from models import LinearProbe, NonlinearClassifier
from train import fit


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_round(name, config, feature_file, output):
    ids, targets, features, train, test = load_round(name, config, feature_file)
    labels = config["labels"]
    settings = SimpleNamespace(**config["settings"])
    predictions, scores, history = [], [], []
    eligible = ((targets[train] == 0).any(dim=0) & (targets[train] == 1).any(dim=0)).tolist()
    trained = [j for j, available in enumerate(eligible) if available]
    counts = [
        dict(split=split, label=label, images=len(indices),
             **{key:int((targets[indices,j] == value).sum()) for key,value in
                (("yes",1),("no",0),("uncertain",-1),("missing",-2))})
        for split, indices in (("train",train),("test",test)) for j,label in enumerate(labels)
    ]
    # BIG DECISION: change one factor at a time and use exactly the same images for all four heads.
    for encoder, image_features in features.items():
        for head, kind in (("linear",LinearProbe),("mlp",NonlinearClassifier)):
            key = f"{encoder}-{head}"
            # Only labels with both training classes get an output. Others are reported as N/A.
            model, epochs, _, _ = fit(kind,image_features[train],targets[train][:,trained],settings)
            history.extend(dict(model=key, **epoch) for epoch in epochs)
            with torch.inference_mode():
                logits = model(image_features[test]).tolist()
            recorded = []
            for i, values in zip(test, logits):
                by_label_logit = dict(zip(trained, values))
                for j, label in enumerate(labels):
                    value = by_label_logit.get(j)
                    # The sign of a logit gives the same answer as applying sigmoid and thresholding at 0.5.
                    recorded.append(dict(model=key,image_id=ids[i],label=label,truth=int(targets[i,j]),
                                         logit=value,prediction=None if value is None else int(value >= 0)))
            predictions.extend(recorded)
            # Keep predictions for inspection. Only human Yes/No entries can be scored.
            known = [row for row in recorded if row["truth"] >= 0 and row["prediction"] is not None]
            per_label = []
            for j, label in enumerate(labels):
                subset = [row for row in known if row["label"] == label]
                train_yes = int((targets[train,j] == 1).sum())
                test_yes = int((targets[test,j] == 1).sum())
                if not eligible[j]:
                    note = "Insufficient training data."
                elif not subset:
                    note = "No scored test samples."
                elif test_yes == 0:
                    note = "No positive test samples."
                elif min(train_yes,test_yes) <= 2:
                    note = "Limited positive samples."
                else:
                    note = ""
                per_label.append(dict(model=key,label=label,train_yes=train_yes,test_yes=test_yes,note=note,
                                      **(metrics(subset) if subset else {})))
            # This second filter is for cross-round comparison only. All ten labels are reported above.
            comparable = [row for row in known if row["label"] in config["comparison_labels"]]
            overall = dict(model=key,label="micro",**metrics(comparable))
            class_f1 = [row["f1"] for row in per_label if row["label"] in config["comparison_labels"]
                        and row.get("f1") is not None]
            overall["macro_f1"] = float(np.mean(class_f1)) if class_f1 else None
            scores.extend([overall,*per_label])
    directory = output / name
    directory.mkdir(parents=True,exist_ok=True)
    write_rows(directory / "predictions.csv",predictions)
    write_rows(directory / "metrics.csv",scores)
    write_rows(directory / "training_history.csv",history)
    write_rows(directory / "label_distribution.csv",counts)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,default=DATA/"image_features.npz")
    parser.add_argument("--output",type=Path,default=Path("reproduced"))
    args = parser.parse_args()
    if args.output.resolve() == (DATA.parent / "results").resolve():
        parser.error("Choose an output directory other than the submitted results.")
    torch.set_num_threads(1)
    config = protocol()
    for name in ("pilot","expanded"):
        for score in run_round(name,config,args.features,args.output):
            if score["label"] == "micro":
                print(name,score["model"],f"{score['accuracy']:.1%}")


if __name__ == "__main__":
    main()
