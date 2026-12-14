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
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepvision.backbone import create_backbone


# ----------------------------------------------------------------------- #
# Replace available predictions with known attributes.
def _apply_known(x, known, classification = False):
    """
    Use finite known values, retaining predictions for unknown samples.
    """
    if known is None:
        return x
    known = known.to(x)
    mask = torch.isfinite(known)
    if classification:
        values = known[mask]
        if torch.any((values < 0) | (values >= x.shape[-1]) |
                     (values != values.long())):
            raise ValueError("Known category indices are invalid.")
        known = F.one_hot(
            known.masked_fill(~mask, 0).long(), num_classes = x.shape[-1]
        ).to(x)
        mask = mask.unsqueeze(-1)
    return torch.where(mask, known, x)


# ----------------------------------------------------------------------- #
# Route paired attribute predictions to experts.
class SwitchBlock(nn.Module):
    """Route paired attribute predictions to experts."""

    def __init__(self, dim_1, dim_2, num_experts, tau = 1.0):
        """
        Initializes the SwitchBlock with Gumbel-Softmax.
        Args:
        - dim_1 (int): Dimension of the first input tensor.
        - dim_2 (int): Dimension of the second input tensor.
        - num_experts (int): Number of experts (output dimension).
        - tau (float): Temperature parameter for Gumbel-Softmax.
        """
        super(SwitchBlock, self).__init__()
        assert dim_1 * dim_2 == num_experts, "Invalid dimension!"
        self.dim_1, self.dim_2 = dim_1, dim_2
        self.num_experts = num_experts
        self.tau = tau
    
    def gumbel_softmax(self, logits, tau = 1.0, hard = False):
        """Sample routing probabilities with Gumbel noise during training."""
        
        # use deterministic softmax during evaluation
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
            y = (logits + gumbel_noise * 0.01) / tau
            # apply softmax to get probabilities
            p = F.softmax(y, dim = -1)
            # optional: use hard Gumbel-Softmax
            if hard:
                p_hard = torch.zeros_like(p)
                p_hard.scatter_(-1, p.argmax(-1, keepdim = True), 1.0)
                p = (p_hard - p).detach() + p  # Straight-Through Estimator
            return p

    def forward(self, x1, x2, known = None):
        """
        Route predictions while respecting known use and year categories.
        """
        # split the input into two parts
        x1 = F.softmax(x1, dim = -1)
        x2 = F.softmax(x2, dim = -1)
        # replace known probabilities and identify the permitted experts
        if known is not None:
            mask_1 = _apply_known(
                torch.ones_like(x1), known.get("ut"), True
            )
            mask_2 = _apply_known(
                torch.ones_like(x2), known.get("cy"), True
            )
            mask = torch.einsum("bi,bj->bij", mask_1, mask_2)
            x1 = _apply_known(x1, known.get("ut"), True)
            x2 = _apply_known(x2, known.get("cy"), True)
        # compute the outer product of the two parts
        z = torch.einsum("bi,bj->bij", x1, x2)
        # reshape the output to the desired shape
        z = z.view(-1, self.num_experts)
        if known is not None:
            z = z.masked_fill(
                mask.view(-1, self.num_experts) == 0, -torch.inf
            )
        # gumbel softmax
        use_hard = False if self.training else True
        out = self.gumbel_softmax(z, tau = self.tau, hard = use_hard)
        return out


# ----------------------------------------------------------------------- #
# Fuse two feature vectors through cross-attention.
class FusionBlock(nn.Module):
    """Fuse two feature vectors through cross-attention."""
    
    def __init__(self, dim_1, dim_2, num_neurons, num_heads = 4, 
                 dropout = 0.1):
        """
        Initializes the FusionBlock with Cross-Attention.
        Args:
        - dim_1 (int): Feature dimension of the query source.
        - dim_2 (int): Feature dimension of the key/value source.
        - num_neurons (int): Embedding and output dimension.
        - num_heads (int): Number of attention heads. Defaults to 4.
        - dropout (float): Dropout rate. Defaults to 0.1.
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
        """Forward pass for the FusionBlock."""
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
# Predict normalized output weights for one expert.
class ExpertBlock(nn.Module):
    """Predict normalized output weights for one expert."""

    def __init__(self, input_dim, output_dim, latent_dim = 16):
        """
        Initializes the ExpertBlock with two fully connected layers.
        Args:
        - input_dim (int): Input dimension.
        - output_dim (int): Output dimension.
        - latent_dim (int): Latent dimension for the first layer.
        """
        super(ExpertBlock, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, latent_dim)
        self.fc2 = nn.Linear(latent_dim, output_dim)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim = -1)
    
    def forward(self, x):
        """Forward pass for the ExpertBlock."""
        x = self.relu(self.fc1(x))
        out = self.softmax(self.fc2(x))
        return out


# ----------------------------------------------------------------------- #
# Predict building attributes and energy consumption.
class MUBEX(nn.Module):
    """Predict building attributes and energy consumption."""

    def __init__(self, backbone, num_classes = 10,
                 channels = [10, 8, 1, 7], pretrain_backbone = False,
                 weights = None):
        """
        Initialize the attribute backbones and energy experts.
        Args:
        - backbone (str): Backbone family, "resnet" or "swin".
        - num_classes (int): Number of weights predicted by each expert.
        - channels (list): Output dimensions for use, year, height and
          footprint.
        - pretrain_backbone (bool): Load pretrained backbone weights.
        - weights (dict): Component names mapped to checkpoint paths or
          None.
        """
        super(MUBEX, self).__init__()
        weights = (
            weights if pretrain_backbone and weights is not None else {}
        )
        for path in weights.values():
            if path is not None and not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Checkpoint file not found: {path}"
                )
        
        # set the backbone
        model_zoo = {
            "resnet": ["resnet50"] * 3 + ["resnet18"],
            "swin": ["swin_v2_b"] * 3 + ["resnet18"],
        }
        # feature extraction backbone
        self.backbone_ut = create_backbone(
            model_zoo[backbone][0], num_classes = channels[0],
            pretrained = pretrain_backbone and not weights.get("backbone_ut")
        )
        self.backbone_cy = create_backbone(
            model_zoo[backbone][1], num_classes = channels[1],
            pretrained = pretrain_backbone and not weights.get("backbone_cy")
        )
        self.backbone_ht = create_backbone(
            model_zoo[backbone][2], num_classes = channels[2],
            pretrained = pretrain_backbone and not weights.get("backbone_ht")
        )
        self.backbone_fp = create_backbone(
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
        # share reference profiles without adding them to checkpoints
        self.register_buffer("refer", None, persistent = False)

        # transfer learning
        for name, path in weights.items():
            if path is not None:
                m = getattr(self, name)
                m.load_state_dict(torch.load(
                    path, map_location = "cpu", weights_only = True
                )["model"], strict = False)

    def encode_buildings(self, x, known = None, min_height = None):
        """Compute attributes, routing and fusion features once per batch."""
        # satellite pipeline
        im_sat, im_shp = x["image"], x["shape"]
        
        # middle feature extraction
        v_ut = self.backbone_ut(im_sat)
        v_cy = self.backbone_cy(im_sat)
        v_ht = self.backbone_ht(im_sat)
        v_fp = self.backbone_fp(im_shp)

        # switch and fusion
        v_switch = self.switch_layer(v_ut, v_cy, known)
        if known is not None:
            v_ut = _apply_known(v_ut, known.get("ut"), True)
            v_cy = _apply_known(v_cy, known.get("cy"), True)
            v_ht = _apply_known(v_ht, known.get("ht"))
        if min_height is not None:
            if not math.isfinite(min_height) or min_height <= 0:
                raise ValueError("Minimum height must be finite and positive.")
            known_ht = None if known is None else known.get("ht")
            if known_ht is not None and torch.isinf(known_ht).any():
                raise ValueError("Known heights must be finite or NaN (unknown).")
            if not torch.isfinite(v_ht).all():
                raise ValueError("Inferred heights must be finite.")
            v_ht = v_ht.clamp_min(min_height)
        v_fusion = self.fusion_layer(v_ht, v_fp)

        return {"ut": v_ut, "cy": v_cy, "ht": v_ht}, v_switch, v_fusion

    def forward(self, x, known = None):
        """
        Predict attributes and energy profiles, optionally using known
        values.

        known contains category indices under ut/cy (batch,) and heights in
        metres under ht (batch, 1). None or NaN entries retain predictions.
        """
        attributes, v_switch, v_fusion = self.encode_buildings(x, known)

        # combine expert weights before reconstructing the profiles
        refer = x["refer"] if "refer" in x else self.refer
        n_expert = refer.shape[-3]
        v_expert = torch.stack([
            self.expert_layer[n](v_fusion) for n in range(n_expert)
        ], dim = 1)
        v_expert = v_expert * v_switch[:, :n_expert].unsqueeze(-1)
        if refer.ndim == 3:
            v_es = v_expert.flatten(1) @ refer.flatten(0, 1)
        else:
            v_es = (
                v_expert.flatten(1).unsqueeze(1) @ refer.flatten(1, 2)
            ).squeeze(1)

        # return
        return {**attributes, "es": v_es, "log_vars": self.log_vars}

    @torch.inference_mode()
    def infer_modes(self, x, references, known = None, min_height = None):
        """
        Predict multiple modes with shared features and selected experts.

        Requires eval mode. Each reference has shape (experts, weights,
        timesteps); the returned es dictionary maps modes to load profiles.
        wt has shape (batch, weights) and is shared across modes.
        Empty references skip profiles; expert contains routing indices.
        min_height optionally floors effective heights before fusion,
        including known heights. None preserves the trained model behavior.
        """
        if self.training:
            raise RuntimeError("Multi-mode inference requires model.eval().")

        attributes, v_switch, v_fusion = self.encode_buildings(
            x, known, min_height = min_height
        )
        # Transfer routing indices once instead of synchronizing per expert.
        selected = v_switch.argmax(dim = -1)
        groups = {}
        for i, expert in enumerate(selected.cpu().tolist()):
            groups.setdefault(expert, []).append(i)

        # initialize empty tensors for the outputs
        es = {}
        wt = v_fusion.new_empty(
            (v_fusion.shape[0], self.expert_layer[0].output_dim)
        )
        # compute the energy-use (es) and weights (wt) for each expert group
        for expert, rows in groups.items():
            indices = torch.as_tensor(
                rows, dtype = torch.long, device = v_fusion.device
            )
            weights = self.expert_layer[expert](
                v_fusion.index_select(0, indices)
            )
            wt.index_copy_(0, indices, weights)
            for mode, reference in references.items():
                demand = weights @ reference[expert]
                if mode not in es:
                    es[mode] = demand.new_empty(
                        (v_fusion.shape[0], demand.shape[-1])
                    )
                es[mode].index_copy_(0, indices, demand)

        return {
            **attributes, "es": es, "wt": wt, "expert": selected,
            "log_vars": self.log_vars
        }


# ----------------------------------------------------------------------- #
# MUBEX model for ResNet backbone
def mubex_resnet(cfg):
    """
    MUBEX model for ResNet backbone.
    Args:
    - cfg (dict): Configuration dictionary containing model parameters.
    Returns:
    - model (MUBEX): MUBEX model instance.
    """
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    weights = cfg["network"]["pretrained_weights"]["mubex_resnet"]
    # create the model
    model = MUBEX(
        backbone = "resnet", num_classes = num_classes, 
        pretrain_backbone = pretrain_backbone,
        weights = weights
    )
    return model


# ----------------------------------------------------------------------- #
# MUBEX model for Swin backbone
def mubex_swin(cfg):
    """
    MUBEX model for Swin backbone.
    Args:
    - cfg (dict): Configuration dictionary containing model parameters.
    Returns:
    - model (MUBEX): MUBEX model instance.
    """
    # set the basic configurations
    num_classes = cfg["basic"]["num_classes"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    weights = cfg["network"]["pretrained_weights"]["mubex_swin"]
    # create the model
    model = MUBEX(
        backbone = "swin", num_classes = num_classes,
        pretrain_backbone = pretrain_backbone,
        weights = weights
    )
    return model
