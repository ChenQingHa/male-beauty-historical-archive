from torch import nn


class LinearProbe(nn.Module):
    """Map [N,D] to [N,K] via HWᵀ + b."""

    def __init__(self, input_dim, num_labels):
        super().__init__()
        # BIG DECISION: one affine map tests how far a simple decision rule can go.
        # SMALL STEP: float inputs [B, D] become [B, K] logits via xW^T + b (K=10 in both rounds).
        self.classifier = nn.Linear(input_dim, num_labels)

    def forward(self, x):
        return self.classifier(x)


class NonlinearClassifier(nn.Module):
    """Map [N,D] to [N,8] with ReLU, then to [N,K] raw logits."""

    def __init__(self, input_dim, num_labels, hidden_dim=8):
        super().__init__()
        # BIG DECISION: a single small ReLU layer adds a nonlinear alternative.
        # SMALL STEP: the shapes are [B, D] -> [B, 8] -> [B, 8] -> [B, K].
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_labels)
        )

    def forward(self, x):
        return self.classifier(x)
