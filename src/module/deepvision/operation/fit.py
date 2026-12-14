# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the pipeline module for training and validation of the 
neural network model.
"""

import torch
from .log import MetricLogger, SmoothedValue
from .metric import *


# ----------------------------------------------------------------------- #
# train the model for one epoch
def train_one_epoch(cfg, model, optimizer, data_loader, epoch, 
                    lr_scheduler, scaler = None, loss_func = None):
    """
    Train the model for one epoch.
    Args:
    - cfg (dict): Device, logging and model update settings.
    - model (torch.nn.Module): Model to train.
    - optimizer (torch.optim.Optimizer): Parameter optimizer.
    - data_loader (DataLoader): Training batches.
    - epoch (int): Current epoch index.
    - lr_scheduler: Learning rate scheduler stepped after each batch.
    - scaler (torch.amp.GradScaler or None): Mixed precision gradient
      scaler.
    - loss_func (callable): Loss function accepting outputs and labels.
    Returns:
    - tuple[float, float]: Average batch loss and final learning rate.
    """
    # local config
    device = cfg["basic"]["device"]
    print_freq = cfg["log"]["print_freq"]
    # set the model to training mode
    model.train()
    # update the model parameters
    model = update_model_parameters(model, cfg, epoch)
    # set the logger
    metric_logger = MetricLogger(delimiter = "  ")
    metric_logger.add_meter(
        'lr', SmoothedValue(window_size = 1, fmt = '{value:.6f}')
    )
    header = 'Epoch: [{}]'.format(epoch)
    # iterate over the data
    for inputs, labels in metric_logger.log_every(
        data_loader, device, print_freq, header
    ):
        inputs = move_to_device(inputs, device)
        labels = move_to_device(labels, device)
        with torch.amp.autocast("cuda", enabled = scaler is not None):
            outputs = model(inputs)
            loss = loss_func(outputs, labels)
        # update the model
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        # update the learning rate
        lr_scheduler.step()
        # update the metric logger
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(loss = loss.item(), lr = lr)
    # return the loss and learning rate
    return metric_logger.meters["loss"].global_avg, lr


# ----------------------------------------------------------------------- #
# validate the model
def validate(cfg, model, data_loader):
    """
    Evaluate the model with the configured metrics.
    Args:
    - cfg (dict): Device, metric and logging settings.
    - model (torch.nn.Module): Model to evaluate.
    - data_loader (DataLoader): Validation batches.
    Returns:
    - dict: Metric objects updated with validation predictions.
    """
    # local config
    metric = cfg["metric"]
    device = cfg["basic"]["device"]
    print_freq = cfg["log"]["print_freq"] * cfg["basic"]["batch_size"]
    # model evaluation
    model.eval()
    metric_group = {}
    for i in metric:
        metric_group[i] = eval(i)(data_loader, **metric[i])
    metric_logger = MetricLogger(delimiter = "  ")
    header = 'Test:'
    with torch.no_grad():
        for inputs, labels in metric_logger.log_every(
            data_loader, device, print_freq, header
        ):
            inputs = move_to_device(inputs, device)
            labels = move_to_device(labels, device)
            if "metropolis_es" in cfg["dataset"]:
                outputs = model.infer_modes(inputs, {"typical": model.refer})
                outputs["es"] = outputs["es"]["typical"]
            else:
                outputs = model(inputs)
            # get the decode outputs if necessary
            if isinstance(outputs, dict) and "decode" in outputs:
                outputs = outputs["decode"]
            # update the metric
            for i in metric:
                metric_group[i].update(outputs, labels)
    # return the metric group
    return metric_group


# ----------------------------------------------------------------------- #
# update model parameters
def update_model_parameters(model, cfg, epoch):
    """
    Apply attribute callbacks and freeze model parts.
    Args:
    - model (torch.nn.Module): Model to update.
    - cfg (dict): Callback ranges, epoch count and freeze settings.
    - epoch (int): Current epoch index.
    Returns:
    - torch.nn.Module: Updated model.
    """

    # change attribute values
    if "callbacks" in cfg["network"]:
        # calculate the decay rate
        rate = epoch / cfg["basic"]["epochs"]
        for k, v in cfg["network"]["callbacks"].items():
            exec(f"model.{k} = {v[0] - (v[0] - v[1]) * rate}")
    
    # change status
    if "freeze" in cfg:
        for name in cfg["freeze"]:
            if cfg["freeze"][name] == True:
                for param in getattr(model, name).parameters():
                    param.requires_grad = False
                getattr(model, name).eval()

    # return the model
    return model


# ----------------------------------------------------------------------- #
# move the data to the device
def move_to_device(data, device):
    """
    Move tensors in nested dictionaries or lists to a device.
    Args:
    - data (torch.Tensor, dict or list): Tensor data to move.
    - device (str or torch.device): Destination device.
    Returns:
    - torch.Tensor, dict or list: Data on the requested device.
    Raises:
    - ValueError: A value is not a tensor, dictionary or list.
    """
    if torch.is_tensor(data):
        data = data.to(device)
    else:
        match data:
            case dict():
                for i in data:
                    data[i] = move_to_device(data[i], device)
            case list():
                for i in range(len(data)):
                    data[i] = move_to_device(data[i], device)
            case _:
                raise ValueError("Unknown data type")
    return data
