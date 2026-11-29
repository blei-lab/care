"""CARE: Context-Aided Representation Extraction.

CARE learns a concept direction from language-model activations collected in several environments.
It decomposes the direction into a shared part, common to all environments, and an orthogonal
residual for each environment.
"""

from care.losses import care_loss
from care.model import CAREModel, CAREOutput
from care.trainer import CAREConfig, accuracy, fit_care, train_care

__all__ = ["CAREModel", "CAREOutput", "CAREConfig", "care_loss", "train_care", "fit_care", "accuracy"]
