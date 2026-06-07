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

import copy
import torch
import torch.nn.functional as F

from .distributed import *


# ----------------------------------------------------------------------- #
# combo metric
class combo_metric(object):

    def __init__(self, data_loader, **kwargs):
        self.data_loader = data_loader
        self.metrics = {}
        for head, content in kwargs.items():
            self.metrics[head] = {}
            for k, v in content.items():
                metric = eval(f"{k}(data_loader, **v)")
                self.metrics[head][k] = copy.deepcopy(metric)
    
    def update(self, outputs, targets):
        for head in self.metrics.keys():
            output = outputs[head]
            target = targets[head]
            for k in self.metrics[head].keys():
                self.metrics[head][k].update(output, target)
    
    def compute(self):
        for head in self.metrics.keys():
            for k in self.metrics[head].keys():
                self.metrics[head][k].compute()
    
    def __str__(self):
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

    def __init__(self, data_loader, mode = "regression", mae_list = []):
        self.data_loader = data_loader
        self.mode = mode
        self.mae_list = mae_list

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        match self.mode:
            case "salient_object_detection":
                self.update_sod(pred, gt)
            case "regression":
                self.update_reg(pred, gt)
            case _:
                raise ValueError(f"mode {self.mode} is not supported.")
    
    def update_sod(self, pred: torch.Tensor, gt: torch.Tensor):
        batch_size, c, h, w = gt.shape
        assert batch_size == 1, f"validation mode batch_size must be 1, \
            but got batch_size: {batch_size}."
        resize_pred = F.interpolate(pred, (h, w), mode = "bilinear", 
                                    align_corners = False)
        error_pixel = torch.sum(torch.abs(resize_pred - gt), 
                                dim = (1, 2, 3)) / (h * w)
        self.mae_list.extend(error_pixel.tolist())

    def update_reg(self, pred: torch.Tensor, gt: torch.Tensor):
        error = F.l1_loss(pred, gt, reduction = "mean")
        self.mae_list.append(error.item())

    def compute(self):
        mae = sum(self.mae_list) / len(self.mae_list)
        return mae

    def gather_from_all_processes(self):
        if not torch.distributed.is_available():
            return
        if not torch.distributed.is_initialized():
            return
        torch.distributed.barrier()
        gather_mae_list = []
        for i in all_gather(self.mae_list):
            gather_mae_list.extend(i)
        self.mae_list = gather_mae_list

    def __str__(self):
        mae = self.compute()
        return f"MAE: {mae:.3f}"


# ----------------------------------------------------------------------- #
# mean squared error
class mean_squared_error(object):

    def __init__(self, data_loader, mode, mse_list: list = []):
        self.data_loader = data_loader
        self.mode = mode
        self.mse_list = mse_list
    
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        match self.mode:
            case "regression":
                self.update_reg(pred, gt)
            case _:
                raise ValueError(f"mode {self.mode} is not supported.")
    
    def update_reg(self, pred: torch.Tensor, gt: torch.Tensor):
        error = F.mse_loss(pred, gt, reduction = "mean")
        self.mse_list.append(error.item())
    
    def compute(self):
        mse = sum(self.mse_list) / len(self.mse_list)
        return mse

    def gather_from_all_processes(self):
        if not torch.distributed.is_available():
            return
        if not torch.distributed.is_initialized():
            return
        torch.distributed.barrier()
        gather_mse_list = []
        for i in all_gather(self.mse_list):
            gather_mse_list.extend(i)
        self.mse_list = gather_mse_list

    def __str__(self):
        mse = self.compute()
        return f"MSE: {mse:.3f}"


# ----------------------------------------------------------------------- #
# top k accuracy
class top_k_accuracy(object):

    def __init__(self, data_loader, num_classes, k: int = 1):
        self.data_loader = data_loader
        self.num_classes = num_classes
        self.k = k
        self.correct_per_class = torch.zeros(num_classes)
        self.total_per_class = torch.zeros(num_classes)
        self.correct_total = 0
        self.total = 0

    def update(self, outputs, targets):
        _, preds = outputs.topk(self.k, dim = 1, largest = True, 
                                sorted = True)
        for i in range(targets.size(0)):
            label = targets[i]
            pred = preds[i]
            if label in pred:
                self.correct_per_class[label] += 1
                self.correct_total += 1
            self.total_per_class[label] += 1
            self.total += 1

    def compute(self):
        acc_per_class = self.correct_per_class / self.total_per_class
        acc_total = self.correct_total / self.total
        return acc_per_class.tolist(), acc_total

    def __str__(self):
        acc_per_class, acc_total = self.compute()
        acc_per_class = [f"{acc:.3f}" for acc in acc_per_class]
        acc_total = f"{acc_total:.3f}"
        return (
            f"top-{self.k} accuracy per class: {acc_per_class}\n"
            f"top-{self.k} accuracy: {acc_total}"
        )