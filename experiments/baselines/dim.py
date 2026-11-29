"""Difference in means."""

from experiments.baselines.base import BaseMethod, collect, midpoint_bias


class DifferenceInMeans(BaseMethod):
    """The unit-norm difference between the mean activations of the two classes."""

    def fit(self, train_loader, val_loader=None) -> None:
        acts, y, _ = collect(train_loader, "cpu")
        direction = acts[y == 1].mean(dim=0) - acts[y == 0].mean(dim=0)
        self.direction = direction / (direction.norm() + 1e-8)
        self.bias = midpoint_bias(acts @ self.direction, y)
