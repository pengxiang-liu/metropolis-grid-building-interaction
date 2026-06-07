# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the ResNet-Fusion model using the timm library.
"""

import timm
import torch
import torch.nn as nn


# ----------------------------------------------------------------------- #
# define the ResNet-Fusion model
class ResNetFusion(nn.Module):
    
    def __init__(self, model_name, num_classes, pretrained):
        super(ResNetFusion, self).__init__()
        # create the backbones using timm
        self.backbone1 = timm.create_model(
            model_name, 
            pretrained = pretrained, 
            num_classes = 0,
            global_pool = "avg"
        )
        self.backbone2 = timm.create_model(
            model_name, 
            pretrained = pretrained, 
            num_classes = 0,
            global_pool = "avg"
        )
        # define the fusion fully connected layer
        fusion_dim = 512
        self.fusion_fc = nn.Sequential(
            nn.Linear(2048 * 2, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace = True),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, num_classes)
        )
    
    def forward(self, x1, x2):
        # extract features from the backbones
        f1 = self.backbone1(x1)
        f2 = self.backbone2(x2)
        # concatenate the features
        f = torch.cat((f1, f2), dim = 1)
        # pass through the fusion fully connected layer
        out = self.fusion_fc(f)
        return out


# ----------------------------------------------------------------------- #
# define the ResNet-50 fusion model
def resnet50_fusion(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = ResNetFusion(
        model_name = "resnet50",
        num_classes = num_classes,
        pretrained = pretrain_backbone,
    )
    return model


# ----------------------------------------------------------------------- #
# define the ResNet-101 fusion model
def resnet101_fusion(cfg):
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the model using timm
    model = ResNetFusion(
        model_name = "resnet101",
        num_classes = num_classes,
        pretrained = pretrain_backbone,
    )
    return model