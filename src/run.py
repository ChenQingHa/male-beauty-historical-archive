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


HEADS = {"linear": LinearProbe, "mlp": NonlinearClassifier}


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def trainable_labels(targets, train):
    """Return columns with both Yes and No in the training rows."""
    known = targets[train]
    return [j for j, available in enumerate(
        ((known == 0).any(dim=0) & (known == 1).any(dim=0)).tolist()) if available]


def predict(model, features, ids, targets, test, labels, trained, name):
    """Apply the fitted head to test images. Keep one record per image and label."""
    with torch.inference_mode():
        logits = model(features[test]).tolist()
    recorded = []
    for i, values in zip(test, logits):
        by_label_logit = dict(zip(trained, values))
        for j, label in enumerate(labels):
            value = by_label_logit.get(j)
            # A logit at least zero is equivalent to sigmoid(logit) at least 0.5.
            recorded.append(dict(model=name,image_id=ids[i],label=label,truth=int(targets[i,j]),
                                 logit=value,prediction=None if value is None else int(value >= 0)))
    return recorded


def evaluate_predictions(name, recorded, targets, train, test, trained, config):
    """Score only human Yes/No answers, using the same seven labels for the main totals."""
    known = [row for row in recorded if row["truth"] >= 0 and row["prediction"] is not None]
    per_label = []
    for j, label in enumerate(config["labels"]):
        subset = [row for row in known if row["label"] == label]
        train_yes = int((targets[train,j] == 1).sum())
        test_yes = int((targets[test,j] == 1).sum())
        if j not in trained:
            note = "Insufficient training data."
        elif not subset:
            note = "No scored test samples."
        elif test_yes == 0:
            note = "No positive test samples."
        elif min(train_yes,test_yes) <= 2:
            note = "Limited positive samples."
        else:
            note = ""
        per_label.append(dict(model=name,label=label,train_yes=train_yes,test_yes=test_yes,note=note,
                              **(metrics(subset) if subset else {})))
    # Pool known decisions across the shared labels before calculating the micro metrics.
    comparable = [row for row in known if row["label"] in config["comparison_labels"]]
    overall = dict(model=name,label="micro",**metrics(comparable))
    class_f1 = [row["f1"] for row in per_label if row["label"] in config["comparison_labels"]
                and row.get("f1") is not None]
    overall["macro_f1"] = float(np.mean(class_f1)) if class_f1 else None
    return [overall,*per_label]


def display_scores(score):
    columns = (("Accuracy","accuracy"),("Precision","precision"),("Recall","recall"),("F1","f1"))
    return " | ".join(f"{title} {score[key]:.1%}" if score[key] is not None else f"{title} N/A"
                      for title,key in columns)


def run_round(name, config, feature_file, output):
    print(f"\n[{name}] Loading human annotations and saved features from {feature_file.name}...", flush=True)
    ids, targets, features, train, test = load_round(name, config, feature_file)
    print(f"[{name}] {len(ids)} images, {targets.shape[1]} labels, {len(train)} train / {len(test)} test", flush=True)
    shapes = ", ".join(f"{encoder.upper()} {tuple(x.shape)}" for encoder,x in features.items())
    print(f"[{name}] Saved embeddings: {shapes}", flush=True)
    labels = config["labels"]
    settings = SimpleNamespace(**config["settings"])
    predictions, scores, history = [], [], []
    trained = trainable_labels(targets, train)
    counts = [
        dict(split=split, label=label, images=len(indices),
             **{key:int((targets[indices,j] == value).sum()) for key,value in
                (("yes",1),("no",0),("uncertain",-1),("missing",-2))})
        for split, indices in (("train",train),("test",test)) for j,label in enumerate(labels)
    ]
    # BIG DECISION: change one factor at a time and use exactly the same images for all four heads.
    for encoder, image_features in features.items():
        for head, kind in HEADS.items():
            key = f"{encoder}-{head}"
            # Only labels with both training classes get an output. Others are reported as N/A.
            print(f"[{name}] Training {key} for {settings.epochs} epochs...", flush=True)
            model, epochs, _, _ = fit(kind,image_features[train],targets[train][:,trained],settings)
            history.extend(dict(model=key, **epoch) for epoch in epochs)
            print(f"[{name}] Evaluating {key} on the fixed test set...", flush=True)
            recorded = predict(model,image_features,ids,targets,test,labels,trained,key)
            predictions.extend(recorded)
            scores.extend(evaluate_predictions(key,recorded,targets,train,test,trained,config))
    directory = output / name
    directory.mkdir(parents=True,exist_ok=True)
    write_rows(directory / "predictions.csv",predictions)
    write_rows(directory / "metrics.csv",scores)
    write_rows(directory / "training_history.csv",history)
    write_rows(directory / "label_distribution.csv",counts)
    print(f"[{name}] Saved predictions, metrics, training history and label counts to {directory}", flush=True)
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
    summaries = []
    for name in ("pilot","expanded"):
        for score in run_round(name,config,args.features,args.output):
            if score["label"] == "micro":
                summaries.append((name,score))
    print("\nFinal test scores (seven shared categories, micro average)")
    for name, score in summaries:
        print(f"{name:8} {score['model']:11} {display_scores(score)}")


if __name__ == "__main__":
    main()
