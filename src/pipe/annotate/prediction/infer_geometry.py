# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script infers the latent geometry features of each building based on 
well-trained machine learning models.
"""

import os
import torch
import yaml
import json
import cv2 as cv
import pandas as pd

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms as T


# ----------------------------------------------------------------------- #
# dataset for inference
class building_dataset(Dataset):

    def __init__(self, uid_collection, fp_fpt, image_size = 64):
        super(building_dataset, self).__init__()
        self.uid_collection = uid_collection
        self.fp_fpt = fp_fpt
        self.transform = T.Compose([
            T.ToTensor(), T.Resize((image_size, image_size))
        ])

    def __len__(self):
        return len(self.uid_collection)
    
    def __getitem__(self, idx):
        uid = self.uid_collection[idx]
        fp_img = os.path.join(self.fp_fpt, uid + ".png")
        im_raw = cv.imread(fp_img, cv.IMREAD_GRAYSCALE)
        im_tns = self.transform(im_raw)
        return uid, im_tns


# ----------------------------------------------------------------------- #
# infer latent feature
def infer_footprint_feature(config, args, network, uid_collection, mps):

    # get the arguments
    city = args.city  # city
    name = args.models["fp"]["network"]
    # set the attribute
    attr = "footprint"  # attribute
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"{name}-{city.lower()}-fp", mps, "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_fpt = os.path.join(fp_pre, "imagery", "footprint", mps)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{attr}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {attr} already exists")
        return
    
    # load the model and set the batch size
    device = determine_device()
    model = load_model(network, fp_ckp, device)
    batch_size = determine_batch_size(device, args.models["fp"])

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_fpt, model.image_size)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # infer the construction year of the buildings
    data = []
    with torch.inference_mode():
         for uid, im_tns in tqdm(dataloader):
            im_tns = im_tns.to(device)
            pred = model.encoder(im_tns)
            pred = pred.cpu().numpy()
            for i in range(pred.shape[0]):
                data.append({
                    "uid": uid[i], 
                    "feature": pred[i].tolist()
                })
    
    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# load the model
def load_model(network, fp_ckp, device):

    # set the path
    fp_cfg = os.path.join(fp_ckp, "local_configs.yaml")
    fp_pth = os.path.join(fp_ckp, "model_best.pth")

    # load the configuration file
    with open(fp_cfg, "r") as f:
        cfg = yaml.load(f, Loader = yaml.FullLoader)
    # restore trained weights without loading pretrained weights again
    cfg["basic"]["pretrain_backbone"] = False
    cfg["basic"]["pretrain_model"] = False
    # load the model
    ckpt = torch.load(fp_pth, map_location = "cpu", weights_only = True)
    # load the model
    model = network(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    # return the model
    return model


# ----------------------------------------------------------------------- #
# determine the device for inference
def determine_device():
    # determine the GPU with the largest available memory
    available_device_memory = []
    for i in range(torch.cuda.device_count()):
        try:
            free_memory, _ = torch.cuda.mem_get_info(i)
            free_memory = round(free_memory / (1024 ** 3))  # convert to GB
            available_device_memory.append(free_memory)
        except:
            available_device_memory.append(0)
    max_value = max(available_device_memory)
    max_index = available_device_memory.index(max_value)
    if max_value == 0:
        raise RuntimeError("No GPU available.")
    # set the device
    device = "cuda:{}".format(max_index)
    # return
    return device


# ----------------------------------------------------------------------- #
# determine batch size from model settings and available GPU memory
def determine_batch_size(device, model) -> int:
    """Estimate an inference batch size while reserving 20% of total GPU memory."""

    # resolve the default backbone
    network = model["network"]
    backbone = model.get("backbone")
    if backbone is None:
        backbone = "resnet_vae"
    # extra fixed and per-sample memory in GiB; model weights are already loaded
    # FP32 encoder inference, grayscale 64 x 64, tested on RTX 4060
    memory_table = {
        ("vae", "resnet_vae"): (0.25, 0.001),
        ("vae", "vanilla_vae"): (0.25, 0.0001)
    }
    key = (network, backbone)
    if key not in memory_table:
        raise ValueError(f"Unknown model: {network} - {backbone}")
    # reserve 20% of total GPU memory
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    available_memory = (free_memory - total_memory * 0.2) / (1024 ** 3)
    fixed_memory, sample_memory = memory_table[key]
    batch_size = min(256, int((available_memory - fixed_memory) / sample_memory))
    if batch_size < 1:
        raise RuntimeError(
            f"Insufficient GPU memory for {network} - {backbone} on {device}."
        )
    return 2 ** (batch_size.bit_length() - 1)
