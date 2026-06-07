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

    def __init__(self, uid_collection, fp_sat):
        self.uid_collection = list(uid_collection)
        self.fp_sat = fp_sat
        self.transform = T.Compose([
            T.ToTensor(), T.Resize(224), 
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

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
def infer_use_type(config, args, network, uid_collection):
    
    # get the arguments
    city = args.city  # city
    map_service = args.map_service  # map service provider
    # set the task name
    task = "use_type"  # task name
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"resnet-metropolis_{city.lower()}_ut", "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", map_service)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{task}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {task} already exists")
        return
    
    # get the category names
    with open(fp_cat, "r") as f:
        category_names = list(json.load(f)[task].keys())

    # set the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device)

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # load the model
    model = load_model(network, fp_ckp, device)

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
def infer_construction_year(config, args, network, uid_collection):
    
    # get the arguments
    city = args.city  # city
    map_service = args.map_service  # map service provider
    # set the task name
    task = "construction_year"  # task name
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"resnet-metropolis_{city.lower()}_cy", "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", map_service)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{task}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {task} already exists")
        return
    
    # get the category names
    with open(fp_cat, "r") as f:
        category_names = list(json.load(f)[task].keys())
    
    # set the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device)

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # load the model
    model = load_model(network, fp_ckp, device)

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
def infer_height(config, args, network, uid_collection):
    
    # get the arguments
    city = args.city  # city
    map_service = args.map_service  # map service provider
    # set the task name
    task = "height"  # task name
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"resnet-metropolis_{city.lower()}_ht", "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite", map_service)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{task}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {task} already exists")
        return
    
    # set the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device)

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_sat)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # load the model
    model = load_model(network, fp_ckp, device)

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
# determine batch size based on the available GPU memory
def determine_batch_size(device):
    free_memory, _ = torch.cuda.mem_get_info(device)
    free_memory = round(free_memory / (1024 ** 3))  # convert to GB
    match free_memory:
        case _ if free_memory <= 8:
            batch_size = 32
        case _ if free_memory <= 16:
            batch_size = 64
        case _ if free_memory <= 24:
            batch_size = 128
        case _:
            batch_size = 256
    return batch_size