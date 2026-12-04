"""Compare known human answers with the model's held-out predictions."""

import numpy as np


def metrics(rows):
    # SMALL STEP: one value per scored image/attribute pair, after masking unknown labels.
    truth = np.array([r["truth"] for r in rows])
    prediction = np.array([r["prediction"] for r in rows])
    logits = np.array([r["logit"] for r in rows])
    tn = int(((truth == 0) & (prediction == 0)).sum())
    tp = int(((truth == 1) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())
    # BIG DECISION: these test counts evaluate agreement without updating weights.
    return dict(n=len(truth), tn=tn, fp=fp, fn=fn, tp=tp,
                bce=float((np.logaddexp(0, logits) - truth * logits).mean()),
                accuracy=(tp + tn) / len(truth), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))
