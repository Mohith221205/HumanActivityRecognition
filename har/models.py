"""Classifiers. Each owns its feature extraction, in `prepare`.

`fit` takes prepared input, so evaluation can prepare once and reuse it in every
fold. `predict_proba` takes raw windows, so live detection cannot mix them up.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import sequence_features, summary_features


class SummaryModel:
    """A scikit-learn classifier on per-window summary features."""

    prepare = staticmethod(summary_features)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, prepared, labels):
        self.estimator.fit(prepared, labels)
        self.classes_ = self.estimator.classes_
        return self

    def predict_proba(self, windows):
        return self.estimator.predict_proba(self.prepare(windows))


class TemporalCNN:
    """A small 1D convolutional network over the keypoint sequence. Needs PyTorch."""

    prepare = staticmethod(sequence_features)

    def __init__(self, epochs=6, seed=0):
        self.epochs, self.seed = epochs, seed

    def _build(self, channels, classes):
        from torch import nn

        def block(a, b, dilation):
            return [nn.Conv1d(a, b, 5, padding=2 * dilation, dilation=dilation),
                    nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(0.2)]

        return nn.Sequential(*block(channels, 64, 1), *block(64, 64, 2), *block(64, 64, 4),
                             nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, classes))

    def fit(self, prepared, labels):
        import torch

        torch.manual_seed(self.seed)
        self.classes_, y = np.unique(labels, return_inverse=True)
        x = torch.from_numpy(np.asarray(prepared))
        y = torch.from_numpy(y)
        weight = len(y) / (len(self.classes_) * torch.bincount(y).float())
        self.net = self._build(x.shape[1], len(self.classes_))
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
        batches = max(1, len(y) // 128)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=2e-3, total_steps=self.epochs * batches)
        self.net.train()
        for _ in range(self.epochs):
            for batch in torch.randperm(len(y)).tensor_split(batches):
                optimiser.zero_grad()
                loss_fn(self.net(x[batch]), y[batch]).backward()
                optimiser.step()
                schedule.step()
        self.net.eval()
        return self

    def predict_proba(self, windows):
        import torch

        with torch.inference_mode():
            return self.net(torch.from_numpy(self.prepare(windows))).softmax(1).numpy()


class Familiarity:
    """How far a window is from anything in the training data.

    A classifier must pick one of the activities it knows, and can be confident
    about a pose it has never seen. This catches those cases.
    """

    MIN_SPREAD = 0.25    # keeps features that barely vary from dominating
    MAX_EXAMPLES = 4000
    KEEP = 98            # percentile of genuine, held-out windows to accept

    def __init__(self):
        self.limit = float("inf")

    def fit(self, summaries):
        step = max(1, -(-len(summaries) // self.MAX_EXAMPLES))
        self.centre = summaries.mean(0)
        self.spread = np.maximum(summaries.std(0), self.MIN_SPREAD)
        examples = ((summaries[::step] - self.centre) / self.spread).astype(np.float32)
        self.neighbours = NearestNeighbors(n_neighbors=min(5, len(examples))).fit(examples)
        return self

    def distance(self, windows):
        x = ((summary_features(windows) - self.centre) / self.spread).astype(np.float32)
        return self.neighbours.kneighbors(x)[0].mean(1) / np.sqrt(x.shape[1])

    def calibrate(self, dataset):
        """Set the limit from recordings the reference examples do not include."""
        summaries, held_out = dataset.prepared("random-forest"), []
        groups = sorted(set(dataset.owner))
        for group in groups if len(groups) > 1 else []:
            others = Familiarity().fit(summaries[dataset.owner != group])
            # An activity recorded once is unfamiliar by definition when held out.
            known = set(dataset.labels[dataset.owner != group])
            held_out += [others.distance(w) for s, w in zip(dataset.sessions, dataset.plain)
                         if s.group == group and s.activity in known]
        if held_out:
            self.limit = float(np.percentile(np.concatenate(held_out), self.KEEP))
        return self.fit(summaries)


def random_forest():
    return SummaryModel(RandomForestClassifier(
        200, max_depth=15, min_samples_leaf=3, max_samples=0.4,
        class_weight="balanced_subsample", random_state=0))


def logistic_regression():
    return SummaryModel(make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")))


CANDIDATES = {
    "random-forest": random_forest,
    "logistic-regression": logistic_regression,
    "temporal-cnn": TemporalCNN,
}
