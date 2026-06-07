# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the Variational Autoencoder (VAE) model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions


# ----------------------------------------------------------------------- #
# Encoder
class Encoder(nn.Module):
    """
    This encoder takes an input tensor of shape (batch_size, 1, 28, 28)
    and outputs a latent vector of shape (batch_size, latent_dims).
    """
    def __init__(self, latent_dims):
        super(Encoder, self).__init__()
        self.linear1 = nn.Linear(784, 512)
        self.linear2 = nn.Linear(512, latent_dims)
    
    def forward(self, x):
        x = torch.flatten(x, start_dim = 1)
        x = F.relu(self.linear1(x))
        return self.linear2(x)


# ----------------------------------------------------------------------- #
# Decoder
class Decoder(nn.Module):
    """
    This decoder takes a latent vector z and reconstructs the original 
    input. It outputs a tensor of shape (batch_size, 1, 28, 28)
    which is suitable for MNIST-like datasets.
    """
    def __init__(self, latent_dims):
        super(Decoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 512)
        self.linear2 = nn.Linear(512, 784)
        
    def forward(self, z):
        z = F.relu(self.linear1(z))
        z = torch.sigmoid(self.linear2(z))
        return z.reshape((-1, 1, 28, 28))


# ----------------------------------------------------------------------- #
# Autoencoder
class Autoencoder(nn.Module):
    """
    This is a simple autoencoder model that consists of an encoder and a 
    decoder. The encoder compresses the input into a latent space,
    and the decoder reconstructs the input from the latent space.
    """
    def __init__(self, latent_dims):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(latent_dims)
        self.decoder = Decoder(latent_dims)
    
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


# ----------------------------------------------------------------------- #
# Variational Encoder
class VariationalEncoder(nn.Module):
    """
    This encoder outputs two vectors: mu and sigma, which are used to 
    sample the latent variable z. The KL divergence is also computed and 
    stored.
    """
    def __init__(self, latent_dims):
        super(VariationalEncoder, self).__init__()
        self.linear0 = nn.Linear(784, 512)
        self.linear1 = nn.Linear(512, 128)
        self.linear2 = nn.Linear(128, latent_dims)
        self.linear3 = nn.Linear(128, latent_dims)
        self.kl = 0

    def forward(self, x):
        x = torch.flatten(x, start_dim = 1)
        x = F.relu(self.linear0(x))
        x = F.relu(self.linear1(x))
        mu =  self.linear2(x)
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
# Variational Autoencoder (VAE)
class VariationalAutoencoder(nn.Module):
    """
    This is a Variational Autoencoder (VAE) model that consists of a 
    variational encoder and a decoder. The encoder outputs a latent
    vector z and computes the KL divergence, while the decoder reconstructs
    the input from the latent vector.
    """
    def __init__(self, latent_dims):
        super(VariationalAutoencoder, self).__init__()
        self.encoder = VariationalEncoder(latent_dims)
        self.decoder = Decoder(latent_dims)
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return {"decode": x, "aux": self.encoder.kl}


# ----------------------------------------------------------------------- #
# create the vanilla VAE model
def vanilla_vae(cfg):
    """
    This function creates a vanilla VAE model using the configurations
    provided in the cfg dictionary. It initializes the model with the
    specified latent dimensions.
    """
    # set the basic configurations
    latent_dims = cfg["basic"]["latent_dims"]
    # create the model using timm
    model = VariationalAutoencoder(latent_dims = latent_dims)
    return model