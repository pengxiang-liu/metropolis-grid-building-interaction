# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script infers the MUBEX model for demand flexibility estimation.
"""

import os
import torch
import json
import yaml
import cv2 as cv
import numpy as np
import pandas as pd

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms as T
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# dataset for inference
class building_dataset(Dataset):

    def __init__(self, uid_collection, preferences, fp_dir, cfg):

        local_cfg = cfg["dataset"]["metropolis_es"]["structure"]["target"]
        self.uid_collection = list(uid_collection)
        self.image_dir = local_cfg["image_dir"].replace("TBD", fp_dir)
        self.shape_dir = local_cfg["shape_dir"].replace("TBD", fp_dir)
        self.refer_dir = local_cfg["refer_dir"].replace("TBD", fp_dir)
        self.transform = T.Compose([
            T.ToTensor(), T.Resize(224), 
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.refer = self.load_reference(preferences)
    
    def __len__(self):
        return len(self.uid_collection)
    
    def __getitem__(self, idx):

        uid = self.uid_collection[idx]
        fp_img = os.path.join(self.image_dir, uid + ".png")
        fp_shp = os.path.join(self.shape_dir, uid + ".png")

        image = cv.imread(fp_img, cv.IMREAD_COLOR)
        assert image is not None, f"Image file not found: {fp_img}"
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = self.transform(image)

        shape = cv.imread(fp_shp, cv.IMREAD_COLOR)
        assert shape is not None, f"Shape file not found: {fp_shp}"
        shape = cv.cvtColor(shape, cv.COLOR_BGR2RGB)
        shape = self.transform(shape)

        return uid, image, shape
    
    def load_reference(self, preferences):

        with open(os.path.join(self.refer_dir, "reference.json"), "r") as f:
            info = json.load(f)
        
        refer = {mode: [] for mode in preferences}
        for i, item in info.items():
            fp = os.path.join(self.refer_dir, f"expert_{item['ind']}.npz")
            result = np.load(fp, allow_pickle = True)
            for mode in preferences:
                vector = result[mode].item()
                refer[mode].append(np.hstack((vector["grid"], vector["fuel"])))
        
        for mode in preferences:
            refer[mode] = torch.as_tensor(
                np.array(refer[mode]), dtype = torch.float32
            )
        
        return refer
    

# ----------------------------------------------------------------------- #
# estimate the load curve
def infer_mubex_model(config, args, network, overwrite = False):

    # get augments
    city = args.city
    preferences = args.preferences
    num_workers = args.num_workers
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "estimation", "prediction", "checkpoints", 
                          f"mubex-metropolis_{city.lower()}_es", "latest")
    fp_imp = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_cfg = os.path.join(fp_ckp, "local_configs.yaml")
    fp_dmp = os.path.join(fp_dir, "estimation", "prediction", "inference")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # load the configuration file
    with open(fp_cfg, "r") as f:
        cfg = yaml.load(f, Loader = yaml.FullLoader)
    # load the image properties
    with open(fp_imp, "r") as f:
        image_properties = json.load(f)
    
    # set the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device)

    # read the building data
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    uid_collection = df_bld["uid"].tolist()
    # remove the uids that have been processed
    uid_completion = []
    uid_processing = []
    for uid in tqdm(uid_collection):
        fp = os.path.join(fp_dmp, f"{uid}.npz")
        if os.path.exists(fp):
            uid_completion.append(uid)
    if overwrite:
        uid_processing = uid_collection
    else:
        uid_completion = set(uid_completion)
        uid_processing = [
            uid for uid in uid_collection if uid not in uid_completion
        ]
        if len(uid_processing) == 0:
            print("All the buildings have been processed.")
            print("If you want to overwrite, please set the 'overwrite' to True.")
            return
    # create the dataset and dataloader
    dataset = building_dataset(uid_processing, preferences, fp_dir, cfg)
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False, 
        num_workers = 4, pin_memory = False
    )

    # load the model
    model = load_model(network, fp_ckp, device)
    refer = {
        mode: value.to(device, non_blocking = True)
        for mode, value in dataset.refer.items()
    }
    with torch.inference_mode():
        for batch, image, shape in tqdm(dataloader, desc = "Inference", unit = "batch"):
            x = {
                "image": image.to(device, non_blocking = True),
                "shape": shape.to(device, non_blocking = True)
            }
            res = {uid: {mode: {} for mode in preferences} for uid in batch}
            for mode in preferences:
                x["refer"] = refer[mode].unsqueeze(0).expand(
                    len(batch), -1, -1, -1
                )
                y = model(x)
                # re-structure the results
                for k in ["ut", "cy", "ht", "es"]:
                    pred = y[k].cpu().numpy().astype(np.float32)
                    for i, uid in enumerate(batch):
                        res[uid][mode][k] = pred[i]
                for uid in batch:
                    fov_shape = image_properties[uid]["fov_shape"]
                    factor = np.prod(fov_shape.split("x"), dtype = float) / 5e3
                    es = res[uid][mode]["es"]
                    ht = res[uid][mode]["ht"]
                    res[uid][mode]["ld"] = es * ht * factor
            # save the results
            if max_workers == 1:
                for uid in batch:
                    fp_out = os.path.join(fp_dmp, f"{uid}.npz")
                    np.savez_compressed(fp_out, **res[uid])
            else:
                with ThreadPoolExecutor(max_workers = max_workers) as e:
                    futures = []
                    for uid in batch:
                        fp_out = os.path.join(fp_dmp, f"{uid}.npz")
                        futures.append(e.submit(
                            np.savez_compressed, fp_out, **res[uid]
                        ))
                    for future in as_completed(futures):
                        future.result()  # wait for all the tasks to complete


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
