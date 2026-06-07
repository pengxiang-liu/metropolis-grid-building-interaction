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
# train one epoch for segmentation task
def train_one_epoch(cfg, model, optimizer, data_loader, epoch, 
                    lr_scheduler, scaler = None, loss_func = None):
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
            if cfg["basic"]["task"] == "detection":
                loss_dict = model(inputs, labels)
                loss = sum(loss for loss in loss_dict.values())
            else:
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
            outputs = model(inputs)
            # get the decode outputs if necessary
            if isinstance(outputs, dict) and "decode" in outputs:
                outputs = outputs["decode"]
            # update the metric
            for i in metric:
                metric_group[i].update(outputs, labels)
        for i in metric:
            if hasattr(metric_group[i], "reduce_from_all_processes"):
                metric_group[i].reduce_from_all_processes()
            if hasattr(metric_group[i], "gather_from_all_processes"):
                metric_group[i].gather_from_all_processes()
            if hasattr(metric_group[i], "synchronize_between_processes"):
                metric_group[i].synchronize_between_processes()
    # return the metric group
    return metric_group


# ----------------------------------------------------------------------- #
# update model parameters
def update_model_parameters(model, cfg, epoch):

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