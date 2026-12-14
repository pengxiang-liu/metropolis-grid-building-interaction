# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the metrics to evaluate the performance of the neural 
network model.
"""

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------- #
# combo metric
class combo_metric(object):
    """Collect metrics for multiple prediction heads."""

    def __init__(self, data_loader, **kwargs):
        """
        Create the metrics configured for each head.
        Args:
        - data_loader (DataLoader): Validation data loader.
        - kwargs: Metric names and options grouped by output head.
        """
        self.data_loader = data_loader
        self.metrics = {}
        for head, content in kwargs.items():
            self.metrics[head] = {}
            for k, v in content.items():
                self.metrics[head][k] = eval(k)(data_loader, **v)
    
    def update(self, outputs, targets):
        """Update each head with its predictions and targets."""
        for head in self.metrics.keys():
            output = outputs[head]
            target = targets[head]
            for k in self.metrics[head].keys():
                self.metrics[head][k].update(output, target)
    
    def compute(self):
        """Compute the metrics for every head."""
        for head in self.metrics.keys():
            for k in self.metrics[head].keys():
                self.metrics[head][k].compute()
    
    def __str__(self):
        """Format metric results with head name prefixes."""
        info = ""
        for head in self.metrics.keys():
            prefix = f"[{head}] "
            for k in self.metrics[head].keys():
                text = self.metrics[head][k].__str__()
                text = text.replace("\n", f"\n{prefix}")
                info += f"{prefix}{text}\n"
        return info[:-1]  # remove the last \n


# ----------------------------------------------------------------------- #
# mean absolute error
class mean_absolute_error(object):
    """Track mean absolute error across validation batches."""

    def __init__(self, data_loader, mode = "regression", mae_list = None):
        """
        Store the data loader, mode and batch errors.
        Args:
        - data_loader (DataLoader): Validation data loader.
        - mode (str): Supported mode, "regression".
        - mae_list (list): Initial batch errors to accumulate.
        """
        self.data_loader = data_loader
        self.mode = mode
        self.mae_list = list(mae_list) if mae_list is not None else []

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """Update the error for the configured mode."""
        match self.mode:
            case "regression":
                self.update_reg(pred, gt)
            case _:
                raise ValueError(f"mode {self.mode} is not supported.")
    
    def update_reg(self, pred: torch.Tensor, gt: torch.Tensor):
        """Append the mean absolute error of one batch."""
        error = F.l1_loss(pred, gt, reduction = "mean")
        self.mae_list.append(error.item())

    def compute(self):
        """Average the accumulated batch errors."""
        mae = sum(self.mae_list) / len(self.mae_list)
        return mae

    def __str__(self):
        """Format the current error for logging."""
        mae = self.compute()
        return f"MAE: {mae:.3f}"


# ----------------------------------------------------------------------- #
# mean squared error
class mean_squared_error(object):
    """Track mean squared error across validation batches."""

    def __init__(self, data_loader, mode, mse_list: list | None = None):
        """
        Store the data loader, mode and batch errors.
        Args:
        - data_loader (DataLoader): Validation data loader.
        - mode (str): Supported mode, "regression".
        - mse_list (list): Initial batch errors to accumulate.
        """
        self.data_loader = data_loader
        self.mode = mode
        self.mse_list = list(mse_list) if mse_list is not None else []
    
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """Update the error for the configured mode."""
        match self.mode:
            case "regression":
                self.update_reg(pred, gt)
            case _:
                raise ValueError(f"mode {self.mode} is not supported.")
    
    def update_reg(self, pred: torch.Tensor, gt: torch.Tensor):
        """Append the mean squared error of one batch."""
        error = F.mse_loss(pred, gt, reduction = "mean")
        self.mse_list.append(error.item())
    
    def compute(self):
        """Average the accumulated batch errors."""
        mse = sum(self.mse_list) / len(self.mse_list)
        return mse

    def __str__(self):
        """Format the current error for logging."""
        mse = self.compute()
        return f"MSE: {mse:.3f}"


# ----------------------------------------------------------------------- #
# top-1 accuracy
class top1_accuracy(object):
    """Track overall and per-class top-1 accuracy."""

    def __init__(self, data_loader, num_classes):
        """
        Initialize class counts and accuracy settings.
        Args:
        - data_loader (DataLoader): Validation data loader.
        - num_classes (int): Number of target classes.
        """
        self.data_loader = data_loader
        self.num_classes = num_classes
        self.correct_per_class = torch.zeros(num_classes)
        self.total_per_class = torch.zeros(num_classes)
        self.correct_total = 0
        self.total = 0

    def update(self, outputs, targets):
        """Count correct predictions for each target class."""
        preds = outputs.argmax(dim = 1)
        for i in range(targets.size(0)):
            label = targets[i]
            pred = preds[i]
            if label == pred:
                self.correct_per_class[label] += 1
                self.correct_total += 1
            self.total_per_class[label] += 1
            self.total += 1

    def compute(self):
        """Calculate per-class and overall accuracy."""
        acc_per_class = self.correct_per_class / self.total_per_class
        acc_total = self.correct_total / self.total
        return acc_per_class.tolist(), acc_total

    def __str__(self):
        """Format per-class and overall accuracy."""
        acc_per_class, acc_total = self.compute()
        acc_per_class = [f"{acc:.3f}" for acc in acc_per_class]
        acc_total = f"{acc_total:.3f}"
        return (
            f"top1_accuracy per class: {acc_per_class}\n"
            f"top1_accuracy: {acc_total}"
        )


# ----------------------------------------------------------------------- #
# confusion matrix
class confusion_matrix(object):
    """Track counts by target row and predicted column."""

    def __init__(self, data_loader, num_classes):
        """
        Initialize the class count matrix.
        Args:
        - data_loader (DataLoader): Validation data loader.
        - num_classes (int): Number of target classes.
        """
        self.data_loader = data_loader
        self.num_classes = num_classes
        self.matrix = torch.zeros(num_classes, num_classes,
                                  dtype = torch.int64)

    def update(self, outputs, targets):
        """Count predictions for each target and predicted class pair."""
        preds = outputs.argmax(dim = 1).cpu()
        indices = targets.cpu() * self.num_classes + preds
        counts = torch.bincount(indices, minlength = self.num_classes ** 2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self):
        """Return the accumulated class counts."""
        return self.matrix

    def __str__(self):
        """Format normalized rows with zero-based indices and four decimals."""
        matrix = self.compute().to(dtype = torch.float64)
        matrix = matrix / matrix.sum(dim = 1, keepdim = True).clamp_min(1)
        row_width = len(str(max(self.num_classes - 1, 0)))
        rows = [
            f"{index:>{row_width}}: [" + ", ".join(
                f"{value:.4f}" for value in row
            ) + "]"
            for index, row in enumerate(matrix.tolist())
        ]
        return "\n".join(rows) if rows else "confusion matrix: []"


# ----------------------------------------------------------------------- #
# macro-averaged F1
class macro_f1(confusion_matrix):
    """Track macro-averaged F1 across all target classes."""

    def compute(self):
        """Average per-class F1 over the accumulated class counts."""
        matrix = super().compute().to(dtype = torch.float64)
        total_per_class = matrix.sum(dim = 0) + matrix.sum(dim = 1)
        f1_per_class = 2 * matrix.diag() / total_per_class.clamp_min(1)
        return f1_per_class.mean().item()

    def __str__(self):
        """Format macro-averaged F1 for logging."""
        f1 = self.compute()
        return f"macro_f1: {f1:.3f}"
