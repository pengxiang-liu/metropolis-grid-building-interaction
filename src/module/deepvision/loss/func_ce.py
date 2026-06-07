# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the cross entropy loss function for the neural network 
training.
"""

import torch
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss


# ----------------------------------------------------------------------- #
# binary cross entropy with logits
def bce_with_logits_loss(cfg, output, target):

    def calculate_loss(output, target):
        loss_func = BCEWithLogitsLoss()
        return loss_func(output, target)
    
    if isinstance(output, dict):
        total_loss = 0
        for k in output.keys():
            weight = cfg["network"]["head"][k]["loss_weight"]
            loss = calculate_loss(output[k], target)
            total_loss += loss * weight
        return total_loss
    if isinstance(output, list):
        total_loss = 0
        for i in range(len(output)):
            loss = calculate_loss(output[i], target)
            total_loss += loss
        return total_loss
    if isinstance(output, torch.Tensor):
        loss = calculate_loss(output, target)
        return loss


# ----------------------------------------------------------------------- #
# cross_entropy
def cross_entropy_loss(cfg, output, target):

    def calculate_loss(output, target, ignore_index = -100):
        loss_func = CrossEntropyLoss(ignore_index = ignore_index)
        return loss_func(output, target)
    
    ignore_index = cfg["loss"]["ignore_index"] \
        if "ignore_index" in cfg["loss"] else -100
    if isinstance(output, dict):
        total_loss = 0
        for k in output.keys():
            weight = cfg["network"]["head"][k]["loss_weight"]
            loss = calculate_loss(output[k], target, ignore_index)
            total_loss += loss * weight
        return total_loss
    if isinstance(output, list):
        total_loss = 0
        for i in range(len(output)):
            loss = calculate_loss(output[i], target, ignore_index)
            total_loss += loss
        return total_loss
    if isinstance(output, torch.Tensor):
        loss = calculate_loss(output, target, ignore_index)
        return loss