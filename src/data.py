"""Read human labels, align image features, and recreate the fixed split."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train import annotations


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ENCODING = {"Yes": 1, "No": 0, "Uncertain": -1, "1": 1, "0": 0, "": -2}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_split(groups, labels, seed):
    """Choose one group-safe assignment before fitting any classifier."""
    rng = np.random.default_rng(seed)
    members = {}
    for i, group in enumerate(groups):
        members.setdefault(group, []).append(i)
    candidates = [np.array(ids) for ids in members.values() if (labels[ids] >= 0).any()]
    totals = np.stack([(labels == value).sum(axis=0) for value in (0, 1)])
    target_size = round(len(groups) * .2)
    best_rank = None
    # BIG DECISION: keep related works together and preserve each label's Yes/No coverage.
    for _ in range(4096):
        order = rng.permutation(len(candidates))
        sizes = np.cumsum([len(candidates[i]) for i in order])
        end = int(np.abs(sizes[:-1] - target_size).argmin()) + 1
        test = np.sort(np.concatenate([candidates[i] for i in order[:end]]))
        # SMALL STEP: count No/Yes by split-stratification label before any model is fitted.
        counts = np.stack([(labels[test] == value).sum(axis=0) for value in (0, 1)])
        uncovered = ((counts == 0) | (counts == totals)).sum()
        imbalance = np.square((counts - totals * .2) / np.maximum(1, totals)).sum()
        rank = (abs(len(test) - target_size), uncovered, imbalance)
        if best_rank is None or rank < best_rank:
            best_rank, best_test = rank, test
    train = np.setdiff1d(np.arange(len(groups)), best_test)
    assert {groups[i] for i in train}.isdisjoint(groups[i] for i in best_test)
    return train.tolist(), best_test.tolist()


def load_round(name, protocol, feature_file):
    """Return image IDs, [N,10] targets, frozen feature matrices and split indices."""
    path = DATA / ("pilot.json" if name == "pilot" else "expanded.csv")
    if digest(path) != protocol["annotation_sha256"][name]:
        raise ValueError(f"Annotation export does not match the recorded hash: {path.name}")
    human = annotations(path)
    artworks = {row["image_id"]:row for row in read_csv(DATA / "artworks.csv")}
    with np.load(feature_file, allow_pickle=False) as arrays:
        ids = arrays[name + "_ids"].tolist()
        features = {encoder:torch.from_numpy(arrays[f"{name}_{encoder}"]) for encoder in ("clip", "vit")}
    # SMALL STEP: align human labels to input rows by ID, preserving unknown values for masking.
    assert len(set(ids)) == len(ids) and set(ids) == set(human)
    assert features["clip"].shape == (len(ids),512) and features["vit"].shape == (len(ids),768)
    labels = protocol["labels"]
    y = torch.tensor([[ENCODING[human[key]["annotations"].get(label,"")] for label in labels]
                      for key in ids], dtype=torch.float32)
    groups = [artworks[key]["group"] for key in ids]
    # Keep the original split recipe so restoring labels does not move test images.
    comparison = [labels.index(label) for label in protocol["comparison_labels"]]
    train, test = fixed_split(groups, y[:,comparison].numpy(), protocol["settings"]["seed"])
    manifest = [dict(split=role, image_id=ids[i], group=groups[i])
                for role, indices in (("train",train),("test",test)) for i in indices]
    if manifest != read_csv(ROOT / "results" / name / "splits.csv"):
        raise ValueError("Recreated split differs from the submitted split")
    return ids, y, features, train, test


def protocol():
    return json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
