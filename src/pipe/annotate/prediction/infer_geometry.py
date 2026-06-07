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
import cv2 as cv
import pandas as pd

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms as T


# ----------------------------------------------------------------------- #
# dataset for inference
class building_dataset(Dataset):

    def __init__(self, uid_collection, fp_fpt):
        super(building_dataset, self).__init__()
        self.uid_collection = uid_collection
        self.fp_fpt = fp_fpt
        self.transform = T.Compose([
            T.ToTensor(), T.Resize(28)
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
def infer_footprint_feature(config, args, network, uid_collection):

    # get the arguments
    city = args.city  # city
    map_feature = args.map_feature  # map feature provider
    # set the task name
    task = "footprint"  # task name
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "annotation", "checkpoints",
                          f"vae-metropolis_{city.lower()}_fp", "latest")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_fpt = os.path.join(fp_pre, "imagery", "footprint", map_feature)
    fp_dmp = os.path.join(fp_dir, "annotation", "prediction")
    fp_out = os.path.join(fp_dmp, f"{task}.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Inference for {task} already exists")
        return
    
    # set the device
    device = determine_device()
    batch_size = determine_batch_size(device)

    # create the dataset and dataloader
    dataset = building_dataset(uid_collection, fp_fpt)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )
    
    # load the model
    model = load_model(network, fp_ckp, device)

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