# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the ResNet model using the timm library.
"""

import timm


# ----------------------------------------------------------------------- #
# define the ResNet-18 model
def resnet18(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = timm.create_model(
        model_name = "resnet18", num_classes = num_classes,
        pretrained = pretrain_backbone
    )
    return model


# ----------------------------------------------------------------------- #
# define the ResNet-34 model
def resnet34(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = timm.create_model(
        model_name = "resnet34", num_classes = num_classes,
        pretrained = pretrain_backbone
    )
    return model


# ----------------------------------------------------------------------- #
# define the ResNet-50 model
def resnet50(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = timm.create_model(
        model_name = "resnet50", num_classes = num_classes,
        pretrained = pretrain_backbone
    )
    return model


# ----------------------------------------------------------------------- #
# define the ResNet-101 model
def resnet101(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = timm.create_model(
        model_name = "resnet101", num_classes = num_classes,
        pretrained = pretrain_backbone
    )
    return model


# ----------------------------------------------------------------------- #
# define the ResNet-152 model
def resnet152(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = timm.create_model(
        model_name = "resnet152", num_classes = num_classes,
        pretrained = pretrain_backbone
    )
    return model