"""CPU-only controlled comparison on frozen image vectors."""

import csv
import json
from time import perf_counter

import torch
from torch import nn


def annotations(path):
    # BIG DECISION: human labels stay separate from images and model outputs.
    # SMALL STEP: parse CSV or JSON into an image-ID dictionary with named label values.
    if path.suffix.lower() == ".csv":
        rows = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for entry in csv.DictReader(stream):
                row = rows.setdefault(entry["image_id"], dict(image_id=entry["image_id"],
                    review_state=entry["review_state"], annotations={}))
                if entry["label"] in row["annotations"]:
                    raise ValueError("Repeated image/label in annotation CSV")
                row["annotations"][entry["label"]] = entry["value"]
        rows = list(rows.values())
    else:
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Repeated image ID in annotation export")
    return by_id


def masked_loss(criterion, logits, targets):
    # BIG DECISION: some aesthetic judgments cannot be assigned confidently.
    # Uncertain remains in the annotation export and contributes no training loss.
    # SMALL STEP: matching [batch, K] tensors become two vectors of known entries.
    # BCEWithLogitsLoss combines the sigmoid and binary cross-entropy; mean gives a scalar.
    known = targets >= 0
    return criterion(logits[known], targets[known]).mean()


def fit(model_type, x_train, y_train, args):
    # BIG DECISION: train only a new head for exactly 100 epochs in the recorded runs.
    # Only training tensors enter this function. The caller evaluates the final epoch.
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = model_type(x_train.shape[1], y_train.shape[1])
    starting = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    history = []
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=rng)
        for offset in range(0, len(order), args.batch_size):
            batch = order[offset:offset + args.batch_size]
            if not (y_train[batch] >= 0).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            # Forward pass: one raw logit per image and modeled attribute.
            logits = model(x_train[batch])
            objective = masked_loss(criterion, logits, y_train[batch])
            objective.backward()  # SMALL STEP: compute gradients through the head.
            optimizer.step()  # Adam applies those gradients to the head's parameters.
        model.eval()
        with torch.no_grad():
            # Record training loss with the current weights; this pass makes no updates.
            training_loss = float(masked_loss(criterion, model(x_train), y_train))
        history.append(dict(epoch=epoch, train_loss=training_loss,
                            weight_l2=float(torch.cat([p.detach().flatten() for p in model.parameters()]).norm())))
    assert any(not torch.equal(p, starting[name]) for name, p in model.named_parameters())
    return model, history, args.epochs, perf_counter() - start
