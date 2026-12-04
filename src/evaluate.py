"""Compare known human answers with the model's held-out predictions."""

import numpy as np


def ratio(numerator, denominator):
    """Return no score when the question has no relevant cases."""
    return numerator / denominator if denominator else None


def metrics(rows):
    # SMALL STEP: one value per scored image/attribute pair, after masking unknown labels.
    truth = np.array([r["truth"] for r in rows])
    prediction = np.array([r["prediction"] for r in rows])
    logits = np.array([r["logit"] for r in rows])
    tn = int(((truth == 0) & (prediction == 0)).sum())
    tp = int(((truth == 1) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())
    # BIG DECISION: pool known image/label decisions first for the shared-label micro scores.
    # SMALL STEP: use all answers for accuracy, predicted Yes for precision and human Yes for recall.
    # Compute F1 directly from the counts. A zero denominator is unavailable, rather than a score of zero.
    return dict(n=len(truth), tn=tn, fp=fp, fn=fn, tp=tp,
                bce=float((np.logaddexp(0, logits) - truth * logits).mean()) if len(truth) else None,
                accuracy=ratio(tp + tn, len(truth)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))
