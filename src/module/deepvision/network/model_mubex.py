# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to create the MUBEX model for end-to-end 
prediction of building energy consumption based on geo-spatial data.
"""

import os
import re
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------- #
# define the MoE switch block
class SwitchBlock(nn.Module):

    def __init__(self, dim_1, dim_2, num_experts, tau = 1.0):
        """
        Initializes the SwitchBlock with Gumbel-Softmax.
        Args:
            dim_1 (int): Dimension of the first input tensor.
            dim_2 (int): Dimension of the second input tensor.
            num_experts (int): Number of experts (output dimension).
            tau (float): Temperature parameter for Gumbel-Softmax.
        """
        super(SwitchBlock, self).__init__()
        assert dim_1 * dim_2 == num_experts, "Invalid dimension!"
        self.dim_1, self.dim_2 = dim_1, dim_2
        self.num_experts = num_experts
        self.tau = tau
    
    def gumbel_softmax(self, logits, tau = 1.0, hard = False):
        """
        Gumbel-Softmax function to sample from the categorical distribution.
        Args:
            logits (torch.Tensor): Logits for the categorical distribution.
            tau (float): Temperature (0: one-hot, 1: standard, inf: uniform distribution)
            hard (bool): If True, use hard Gumbel-Softmax.
        Returns:
            torch.Tensor: Sampled probabilities."""
        
        # during evaluation, disable uncertainty by using deterministic softmax
        if not self.training:
            p = F.softmax(logits / tau, dim = -1)
            if hard:
                p_hard = torch.zeros_like(p)
                p_hard.scatter_(-1, p.argmax(-1, keepdim = True), 1.0)
                p = (p_hard - p).detach() + p  # Straight-Through Estimator
            return p
        else:
            # add Gumbel noise for stochastic sampling
            noise = torch.rand_like(logits)
            gumbel_noise = -torch.log(-torch.log(noise + 1e-20) + 1e-20)
            # add Gumbel noise to logits and scale by tau
            y = (logits + gumbel_noise * 0.01) / tau  # lower the noise level
            # apply softmax to get probabilities
            p = F.softmax(y, dim = -1)
            # optional: use hard Gumbel-Softmax
            if hard:
                p_hard = torch.zeros_like(p)
                p_hard.scatter_(-1, p.argmax(-1, keepdim = True), 1.0)
                p = (p_hard - p).detach() + p  # Straight-Through Estimator
            return p

    def forward(self, x1, x2):
        """
        Forward pass for the SwitchBlock.
        Args:
            x1 (torch.Tensor): Input tensor 1 (batch_size, dim_1).
            x2 (torch.Tensor): Input tensor 2 (batch_size, dim_2).
        Returns:
            torch.Tensor: Output tensor (batch_size, num_experts).
        """
        # split the input into two parts
        x1 = F.softmax(x1, dim = -1)
        x2 = F.softmax(x2, dim = -1)
        # compute the outer product of the two parts
        z = torch.einsum("bi,bj->bij", x1, x2)
        # reshape the output to the desired shape
        z = z.view(-1, self.num_experts)
        # gumbel softmax
        use_hard = False if self.training else True
        out = self.gumbel_softmax(z, tau = self.tau, hard = use_hard)
        return out


# ----------------------------------------------------------------------- #
# define the fusion block
class FusionBlock(nn.Module):
    
    def __init__(self, dim_1, dim_2, num_neurons, num_heads = 4, 
                 dropout = 0.1):
        """
        Initializes the FusionBlock with Cross-Attention.
        Args:
            dim_1 (int): Dimension of the first input tensor (query source).
            dim_2 (int): Dimension of the second input tensor (key/value source).
            num_neurons (int): Output dimension (embedding dimension for attention).
            num_heads (int): Number of attention heads. Defaults to 4.
            dropout (float): Dropout rate. Defaults to 0.1.
        """
        super(FusionBlock, self).__init__()
        self.embed_dim = num_neurons
        self.num_heads = num_heads
        # linear projections for query, key, value
        self.q_proj = nn.Linear(dim_1, self.embed_dim)
        self.k_proj = nn.Linear(dim_2, self.embed_dim)
        self.v_proj = nn.Linear(dim_2, self.embed_dim)
        # multi-head attention layer
        self.attention = nn.MultiheadAttention(
            self.embed_dim, num_heads, dropout = dropout, 
            batch_first = True
        )
        # layer normalization and Feedforward network
        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.norm2 = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim * 4, self.embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x1, x2):
        """
        Forward pass for the FusionBlock.
        Args:
            x1 (torch.Tensor): Input tensor 1 (batch_size, dim_1).
            x2 (torch.Tensor): Input tensor 2 (batch_size, dim_2).
        Returns:
            torch.Tensor: Fused output tensor (batch_size, num_neurons).
        """
        # project inputs to query, key, value
        # add sequence dimension (length 1) for attention input
        q = self.q_proj(x1).unsqueeze(1)  # (batch_size, 1, embed_dim)
        k = self.k_proj(x2).unsqueeze(1)  # (batch_size, 1, embed_dim)
        v = self.v_proj(x2).unsqueeze(1)  # (batch_size, 1, embed_dim)
        # apply multi-head attention
        #   q: (batch_size, 1, embed_dim)
        #   k: (batch_size, 1, embed_dim)
        #   v: (batch_size, 1, embed_dim)
        attn_output, _ = self.attention(q, k, v)
        # attn_output: (batch_size, 1, embed_dim)
        # add & norm (Residual connection 1)
        x = self.norm1(q + attn_output) # (batch_size, 1, embed_dim)
        # feedforward network
        ffn_output = self.ffn(x) # (batch_size, 1, embed_dim)
        # add & norm (Residual connection 2)
        x = self.norm2(x + ffn_output) # (batch_size, 1, embed_dim)
        # remove sequence dimension
        out = x.squeeze(1) # (batch_size, embed_dim)
        return out


# ----------------------------------------------------------------------- #
# define the expert block
class ExpertBlock(nn.Module):

    def __init__(self, input_dim, output_dim, latent_dim = 16):
        """
        Initializes the ExpertBlock with two fully connected layers.
        Args:
            input_dim (int): Input dimension.
            output_dim (int): Output dimension.
            latent_dim (int): Latent dimension for the first layer.
        """
        super(ExpertBlock, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, latent_dim)
        self.fc2 = nn.Linear(latent_dim, output_dim)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim = -1)
    
    def forward(self, x):
        """
        Forward pass for the ExpertBlock.
        Args:
            x (torch.Tensor): Input tensor (batch_size, input_dim).
        Returns:
            out (torch.Tensor): Output tensor (batch_size, output_dim).
        """
        x = self.relu(self.fc1(x))
        out = self.softmax(self.fc2(x))
        return out


# ----------------------------------------------------------------------- #
# MUBEX model
class MUBEX(nn.Module):

    def __init__(self, backbone, num_classes = 10, channels = [10, 8, 1, 7], 
                 pretrain_backbone = False, weights = None):
        """
        Initializes the MUBEX model.
        Args:
            backbone (str): Backbone model type ("resnet" or "vit").
            num_classes (int): Number of output classes.
            channels (list): List of channel dimensions for each component.
            pretrain_backbone (bool): If True, use pretrained backbone.
            weights (dict): Dictionary of pretrained weights for each component.
        """
        super(MUBEX, self).__init__()
        
        # set the backbone
        model_zoo = {
            "resnet": ["resnet50", "resnet50", "resnet50", "resnet18"],
            "vit": ["vit_base_patch16_224", "vit_base_patch16_224",
                    "vit_base_patch16_224", "vit_tiny_patch16_224"],
        }
        # feature extraction backbone
        self.backbone_ut = timm.create_model(
            model_zoo[backbone][0], num_classes = channels[0],
            pretrained = pretrain_backbone
        )
        self.backbone_cy = timm.create_model(
            model_zoo[backbone][1], num_classes = channels[1],
            pretrained = pretrain_backbone
        )
        self.backbone_ht = timm.create_model(
            model_zoo[backbone][2], num_classes = channels[2],
            pretrained = pretrain_backbone
        )
        self.backbone_fp = timm.create_model(
            model_zoo[backbone][3], num_classes = channels[3],
            pretrained = pretrain_backbone
        )

        # set log-vars for weigh losses (https://arxiv.org/abs/1705.07115)
        self.log_vars = nn.Parameter(torch.zeros(4))

        # get the dimensions
        [dim_ut, dim_cy, dim_ht, dim_fp] = channels
        num_experts = dim_ut * dim_cy
        num_neurons = dim_ht + dim_fp

        # switch layer
        self.switch_layer = SwitchBlock(dim_ut, dim_cy, num_experts)
        # fusion layer
        self.fusion_layer = FusionBlock(dim_ht, dim_fp, num_neurons)
        # expert layers
        self.expert_layer = nn.ModuleList(
            [ExpertBlock(num_neurons, num_classes) 
             for _ in range(num_experts)]
        )

        # transfer learning
        for name, path in weights.items():
            if path is not None and os.path.exists(path):
                m = getattr(self, name)
                m.load_state_dict(
                    torch.load(path, map_location = "cpu")["model"], 
                    strict = False
                )

    def forward(self, x):
        """
        Forward pass for the MUBEX model.
        Args:
            x (dict): Input data containing "image", "shape", and "refer".
        Returns:
            Dictionary containing "ut", "cy", "ht", "es", and "log_vars".
        """
        # satellite pipeline
        im_sat, im_shp = x["image"], x["shape"]
        
        # middle feature extraction
        v_ut = self.backbone_ut(im_sat)
        v_cy = self.backbone_cy(im_sat)
        v_ht = self.backbone_ht(im_sat)
        v_fp = self.backbone_fp(im_shp)

        # switch and fusion
        v_switch = self.switch_layer(v_ut, v_cy)
        v_fusion = self.fusion_layer(v_ht, v_fp)

        # calculate the outputs of the experts
        out = 0
        n_expert = x["refer"].shape[1]
        for n in range(n_expert):
            v_expert = self.expert_layer[n](v_fusion)
            v_demand = v_expert.unsqueeze(1) @ x["refer"][:, n, :, :]
            out += v_demand * v_switch[:, n].view(-1, 1, 1)
        v_es = out.squeeze(1)

        # # weight coefficients of experts (shape: 80 x 10)
        # v_wt = []
        # for n in range(n_expert):
        #     v1 = self.expert_layer[n](v_fusion)
        #     v2 = v_switch[:, n].view(-1, 1)
        #     v_wt.append(v1 * v2 * v_ht)
        # v_wt = torch.stack(v_wt).permute(1, 0, 2)  # shape: batch x n_expert x num_classes

        # return
        return {"ut": v_ut, "cy": v_cy, "ht": v_ht, "es": v_es,
                "log_vars": self.log_vars}


# ----------------------------------------------------------------------- #
# MUBEX model for ResNet backbone
def mubex_resnet(cfg):
    """
    MUBEX model for ResNet backbone.
    Args:
        cfg (dict): Configuration dictionary containing model parameters.
    Returns:
        model (MUBEX): MUBEX model instance.
    """
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # update weights file-path by city name
    searching = re.search('metropolis_(.*)_es', cfg["output"]["folder"])
    city_name = searching.group(1)
    weights = cfg["network"]["pretrained_weights"]["mubex_resnet"]
    for k, v in weights.items():
        freeze = cfg["freeze"][k]
        w = v.replace("/TBD/", f"/{city_name.title()}/")
        w = w.replace("_TBD_", f"_{city_name}_")
        weights[k] = w if freeze else None
    # create the model
    model = MUBEX(
        backbone = "resnet", num_classes = num_classes, 
        pretrain_backbone = pretrain_backbone,
        weights = weights
    )
    return model


# ----------------------------------------------------------------------- #
# MUBEX model for ViT backbone
def mubex_vit(cfg):
    """
    MUBEX model for ViT backbone.
    Args:
        cfg (dict): Configuration dictionary containing model parameters.
    Returns:
        model (MUBEX): MUBEX model instance.
    """
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # update weights file-path by city name
    searching = re.search('metropolis_(.*)_es', cfg["output"]["folder"])
    city_name = searching.group(1)
    weights = cfg["network"]["pretrained_weights"]["mubex_vit"]
    for k, v in weights.items():
        freeze = cfg["freeze"][k]
        w = v.replace("/TBD/", f"/{city_name.title()}/")
        w = w.replace("_TBD_", f"_{city_name}_")
        weights[k] = w if freeze else None
    # create the model
    model = MUBEX(
        backbone = "vit", num_classes = num_classes, 
        pretrain_backbone = pretrain_backbone,
        weights = weights
    )
    return model