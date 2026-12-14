# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the Variational Autoencoder (VAE) models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions

from deepvision.backbone import create_backbone


# ----------------------------------------------------------------------- #
# Variational Encoder
class VariationalEncoder(nn.Module):
    """Sample latent vectors and store the KL penalty in kl."""

    def __init__(self, latent_dims):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        """
        super(VariationalEncoder, self).__init__()
        self.linear0 = nn.Linear(64 * 64, 512)
        self.linear1 = nn.Linear(512, 128)
        self.linear2 = nn.Linear(128, latent_dims)
        self.linear3 = nn.Linear(128, latent_dims)
        self.kl = 0

    def forward(self, x):
        """Sample latent vectors and store the KL penalty in kl."""
        x = torch.flatten(x, start_dim = 1)
        x = F.relu(self.linear0(x))
        x = F.relu(self.linear1(x))
        mu = self.linear2(x)
        sigma = torch.exp(self.linear3(x))
        # create distribution on the same device as input
        N = torch.distributions.Normal(
            torch.zeros_like(mu),
            torch.ones_like(sigma)
        )
        z = mu + sigma * N.sample()
        self.kl = sigma ** 2 + mu ** 2 - torch.log(sigma) - 1 / 2
        return z


# ----------------------------------------------------------------------- #
# Vanilla Decoder
class VanillaDecoder(nn.Module):
    """Decode a latent vector into a 64 x 64 grayscale image."""

    def __init__(self, latent_dims):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        """
        super(VanillaDecoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 512)
        self.linear2 = nn.Linear(512, 64 * 64)

    def forward(self, z):
        """Decode a latent vector into a 64 x 64 grayscale image."""
        z = F.relu(self.linear1(z))
        z = torch.sigmoid(self.linear2(z))
        return z.reshape((-1, 1, 64, 64))


# ----------------------------------------------------------------------- #
# Variational Autoencoder (VAE)
class VariationalAutoencoder(nn.Module):
    """Reconstruct grayscale images with a variational encoder."""

    def __init__(self, latent_dims):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        """
        super(VariationalAutoencoder, self).__init__()
        self.image_size = 64
        self.encoder = VariationalEncoder(latent_dims)
        self.decoder = VanillaDecoder(latent_dims)

    def forward(self, x):
        """Reconstruct grayscale images with a variational encoder."""
        x = self.encoder(x)
        x = self.decoder(x)
        return {"decode": x, "aux": self.encoder.kl}


# ----------------------------------------------------------------------- #
# ResNet Variational Encoder
class ResNetVariationalEncoder(nn.Module):
    """Encode images with ResNet-18 and store the KL penalty in kl."""

    def __init__(self, latent_dims, pretrain_backbone = False):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        - pretrain_backbone (bool): Whether to load pretrained ResNet weights.
        """
        super(ResNetVariationalEncoder, self).__init__()
        self.backbone = create_backbone(
            "resnet18", in_chans = 1, pretrained = pretrain_backbone
        )
        self.linear1 = nn.Linear(self.backbone.num_features, latent_dims)
        self.linear2 = nn.Linear(self.backbone.num_features, latent_dims)
        self.kl = 0

    def forward(self, x):
        """Sample during training and return the latent mean during evaluation."""
        x = self.backbone(x)
        mu = self.linear1(x)
        log_var = self.linear2(x)
        self.kl = (mu ** 2 + torch.exp(log_var) - log_var - 1) / 2
        if self.training:
            return mu + torch.exp(log_var / 2) * torch.randn_like(mu)
        return mu


# ----------------------------------------------------------------------- #
# ResNet Decoder
class ResNetDecoder(nn.Module):
    """Decode a latent vector into a 64 x 64 grayscale image."""

    def __init__(self, latent_dims):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        """
        super(ResNetDecoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 256 * 4 * 4)
        self.conv1 = nn.ConvTranspose2d(
            256, 128, kernel_size = 4, stride = 2, padding = 1
        )
        self.conv2 = nn.ConvTranspose2d(
            128, 64, kernel_size = 4, stride = 2, padding = 1
        )
        self.conv3 = nn.ConvTranspose2d(
            64, 32, kernel_size = 4, stride = 2, padding = 1
        )
        self.conv4 = nn.ConvTranspose2d(
            32, 1, kernel_size = 4, stride = 2, padding = 1
        )

    def forward(self, z):
        """Decode a latent vector into a 64 x 64 grayscale image."""
        z = F.relu(self.linear1(z))
        z = z.reshape((-1, 256, 4, 4))
        z = F.relu(self.conv1(z))
        z = F.relu(self.conv2(z))
        z = F.relu(self.conv3(z))
        return torch.sigmoid(self.conv4(z))


# ----------------------------------------------------------------------- #
# ResNet Variational Autoencoder (VAE)
class ResNetVariationalAutoencoder(nn.Module):
    """Reconstruct 64 x 64 grayscale images with a ResNet variational encoder."""

    def __init__(self, latent_dims, pretrain_backbone = False):
        """
        Initialize the latent representation layers.
        Args:
        - latent_dims (int): Number of latent features.
        - pretrain_backbone (bool): Whether to load pretrained ResNet weights.
        """
        super(ResNetVariationalAutoencoder, self).__init__()
        self.image_size = 64
        self.encoder = ResNetVariationalEncoder(latent_dims, pretrain_backbone)
        self.decoder = ResNetDecoder(latent_dims)

    def forward(self, x):
        """Reconstruct grayscale images with a variational encoder."""
        x = self.encoder(x)
        x = self.decoder(x)
        return {"decode": x, "aux": self.encoder.kl}


# ----------------------------------------------------------------------- #
# create the vanilla VAE model
def vanilla_vae(cfg):
    """
    Create the variational autoencoder from task settings.
    Args:
    - cfg (dict): Task configuration containing basic.latent_dims.
    Returns:
    - VariationalAutoencoder: Configured reconstruction model.
    """
    # set the basic configurations
    latent_dims = cfg["basic"]["latent_dims"]
    # create the variational autoencoder
    model = VariationalAutoencoder(latent_dims = latent_dims)
    return model


# ----------------------------------------------------------------------- #
# create the ResNet VAE model
def resnet_vae(cfg):
    """
    Create the ResNet variational autoencoder from task settings.
    Args:
    - cfg (dict): Latent dimension and backbone pretraining settings.
    Returns:
    - ResNetVariationalAutoencoder: Configured reconstruction model.
    """
    # set the basic configurations
    latent_dims = cfg["basic"]["latent_dims"]
    pretrain_backbone = cfg["basic"]["pretrain_backbone"]
    # create the variational autoencoder
    model = ResNetVariationalAutoencoder(
        latent_dims = latent_dims, pretrain_backbone = pretrain_backbone
    )
    return model
