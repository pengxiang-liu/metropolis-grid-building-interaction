# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script infers the architecture parameters of each building based on
well-trained machine learning models.
"""

import os
import torch
import yaml
import json
import cv2 as cv
import numpy as np
import pandas as pd

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms as T


# ----------------------------------------------------------------------- #
# dataset for inference
class building_dataset(Dataset):

    def __init__(self, uid_collection, fp_sat, fp_ckp):
        self.uid_collection = list(uid_collection)
        self.fp_sat = fp_sat
        # load the normalization settings used for validation
        fp_cfg = os.path.join(fp_ckp, "local_configs.yaml")
        with open(fp_cfg, "r") as f:
            cfg = yaml.load(f, Loader = yaml.FullLoader)
        cfg_local = next(iter(cfg["dataset"].values()))
        transforms = [T.ToTensor(), T.Resize((256, 256))]
        para = cfg_local["transforms_valid"]["normalize"]
        if isinstance(para, dict):
            transforms.append(T.Normalize(**para))
        self.transform = T.Compose(transforms)

    def __len__(self):
        return len(self.uid_collection)

    def __getitem__(self, idx):
        uid = self.uid_collection[idx]
        fp_img = os.path.join(self.fp_sat, uid + ".png")
        assert os.path.exists(fp_img), f"Image file not found: {fp_img}"
        im_raw = cv.imread(fp_img, cv.IMREAD_COLOR)
        im_cvt = cv.cvtColor(im_raw, cv.COLOR_BGR2RGB)
        im_tns = self.transform(im_cvt)
        return uid, im_tns


# ----------------------------------------------------------------------- #
# infer the use type of the buildings by machine learning
def infer_use_type(config, args, network, uid_collection, mps):

    # get the arguments
    city = args.city  # city
    name = args.models["ut"]["network"]
    # set the attribute
    attr = "use_type"  # attribute
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"{name}-{city.lower()}-ut", mps, "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", mps)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{attr}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {attr} already exists")
        return
    for name in ["local_configs.yaml", "model_best.pth"]:
        fp = os.path.join(fp_ckp, name)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Checkpoint file not found: {fp}")
    
    # get the category names
    with open(fp_cat, "r") as f:
        category_names = list(json.load(f)[attr].keys())

    # load the model and set the batch size
    device = determine_device()
    model = load_model(network, fp_ckp, device)
    batch_size = determine_batch_size(device, args.models["ut"])

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat, fp_ckp)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # infer the use type of the buildings
    data, func = [], torch.nn.Softmax(dim = 1)
    with torch.inference_mode():
        for uid, im_tns in tqdm(dataloader):
            im_tns = im_tns.to(device)
            pred = func(model(im_tns))
            i = torch.argmax(pred, dim = 1).cpu().numpy()
            for j in range(len(uid)):
                data.append({
                    "uid": uid[j],
                    "use_type": category_names[i[j]],
                    "confidence": pred[j].cpu().numpy()[i[j]]
                })
    
    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# infer the construction year of the buildings by machine learning
def infer_construction_year(config, args, network, uid_collection, mps):

    # get the arguments
    city = args.city  # city
    name = args.models["cy"]["network"]
    # set the attribute
    attr = "construction_year"  # attribute
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"{name}-{city.lower()}-cy", mps, "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", mps)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{attr}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {attr} already exists")
        return
    for name in ["local_configs.yaml", "model_best.pth"]:
        fp = os.path.join(fp_ckp, name)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Checkpoint file not found: {fp}")
    
    # get the category names
    with open(fp_cat, "r") as f:
        category_names = list(json.load(f)[attr].keys())
    
    # load the model and set the batch size
    device = determine_device()
    model = load_model(network, fp_ckp, device)
    batch_size = determine_batch_size(device, args.models["cy"])

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat, fp_ckp)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # infer the construction year of the buildings
    data, func = [], torch.nn.Softmax(dim = 1)
    with torch.inference_mode():
        for uid, im_tns in tqdm(dataloader):
            im_tns = im_tns.to(device)
            pred = func(model(im_tns))
            i = torch.argmax(pred, dim = 1).cpu().numpy()
            for j in range(len(uid)):
                data.append({
                    "uid": uid[j],
                    "construction_year": category_names[i[j]],
                    "confidence": pred[j].cpu().numpy()[i[j]]
                })
    
    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# infer the height of the buildings by machine learning
def infer_height(config, args, network, uid_collection, mps):

    # get the arguments
    city = args.city  # city
    name = args.models["ht"]["network"]
    # set the attribute
    attr = "height"  # attribute
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"{name}-{city.lower()}-ht", mps, "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", mps)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{attr}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {attr} already exists")
        return
    for name in ["local_configs.yaml", "model_best.pth"]:
        fp = os.path.join(fp_ckp, name)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Checkpoint file not found: {fp}")
    
    # load the model and set the batch size
    device = determine_device()
    model = load_model(network, fp_ckp, device)
    batch_size = determine_batch_size(device, args.models["ht"])

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat, fp_ckp)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # infer the height of the buildings
    data = []
    with torch.inference_mode():
        for uid, im_tns in tqdm(dataloader):
            im_tns = im_tns.to(device)
            pred = model(im_tns)
            pred = pred.cpu().numpy().flatten()
            for j in range(len(uid)):
                data.append({
                    "uid": uid[j],
                    "height": np.round(pred[j], 2)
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
        backbone = {"swin": "swin_v2_b", "resnet": "resnet50"}.get(network)
    # extra fixed and per-sample memory in GiB; model weights are already loaded
    # FP32 inference, RGB 256 x 256, estimated from RTX 4060 measurements
    memory_table = {
        ("swin", "swin_v2_b"): (0.5, 0.05),
        ("resnet", "resnet18"): (0.5, 0.015),
        ("resnet", "resnet34"): (0.5, 0.015),
        ("resnet", "resnet50"): (0.5, 0.02),
        ("resnet", "resnet101"): (0.5, 0.02),
        ("resnet", "resnet152"): (0.5, 0.02)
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
