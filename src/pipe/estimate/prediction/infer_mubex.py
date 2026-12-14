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
import sqlite3
import yaml
import cv2 as cv
import numpy as np
import pandas as pd

from tqdm import tqdm
from contextlib import closing
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms as T
from .geometry import (
    GEOMETRY_CORRECTION_SETTINGS, restore_load_scale,
    load_geometry_correction, correct_geometry_weights
)

# ----------------------------------------------------------------------- #
# dataset for inference
class building_dataset(Dataset):

    def __init__(self, uid_collection, fp_dir, cfg):

        local_cfg = cfg["dataset"]["metropolis_es"]["structure"]["target"]
        self.uid_collection = list(uid_collection)
        self.image_dir = local_cfg["image_dir"].replace("TBD", fp_dir)
        self.shape_dir = local_cfg["shape_dir"].replace("TBD", fp_dir)
        self.refer_dir = local_cfg["refer_dir"].replace("TBD", fp_dir)
        # load the normalization settings used for validation
        transforms = [T.ToTensor(), T.Resize((256, 256))]
        para = cfg["dataset"]["metropolis_es"]["transforms_valid"]["normalize"]
        if isinstance(para, dict):
            transforms.append(T.Normalize(**para))
        self.transform = T.Compose(transforms)
        self.refer = self.load_reference()
        self.known = self.load_known(fp_dir, cfg)
    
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

        known = {
            "ut": torch.as_tensor(self.known[idx, 0]),
            "cy": torch.as_tensor(self.known[idx, 1]),
            "ht": torch.as_tensor(self.known[idx, 2:3])
        }
        return uid, image, shape, known

    def load_known(self, fp_dir, cfg):

        # use the same category order as the training dataset
        source = cfg["dataset"]["metropolis_es"]["structure"]["source"]
        profile, defaults = {}, {}
        for k in ["ut", "cy"]:
            df = pd.read_csv(source["profile_" + k], dtype = str)
            profile[k] = sorted(list(set(df[source["city"]].values)))
            if "unknown" in profile[k]:
                profile[k].remove("unknown")
            defaults[k] = dict(zip(df["original"], df["default"]))
        self.profile = profile

        fp = os.path.join(
            fp_dir, "preparation", "category", "categorized_building.json"
        )
        with open(fp, "r") as f:
            data = json.load(f)
        known = np.full(
            (len(self.uid_collection), 3), np.nan, dtype = np.float32
        )
        for i, uid in enumerate(self.uid_collection):
            attr = data.get(uid, {})
            for j, (k, task, key) in enumerate([
                ("ut", "use_type", "standard"),
                ("cy", "construction_year", "standard"),
                ("ht", "height", "original")
            ]):
                item = attr.get(task) or {}
                value = item.get(key)
                if k in defaults and value == "unknown":
                    original = item.get("original")
                    if (original not in (None, "", "unknown") and
                        not pd.isna(original)):
                        value = defaults[k].get(original, "unknown")
                if value in (None, "", "unknown") or pd.isna(value):
                    continue
                if k in profile:
                    if value not in profile[k]:
                        raise ValueError(
                            f"Invalid {task} category for {uid}: {value}"
                        )
                    known[i, j] = profile[k].index(value)
                else:
                    known[i, j] = float(value)
        return known
    
    def load_reference(self):

        with open(os.path.join(self.refer_dir, "reference.json"), "r") as f:
            info = json.load(f)
        
        return [item["ind"] for item in info.values()]
    

# ----------------------------------------------------------------------- #
# estimate the load curve
def infer_mubex_model(config, args, network, overwrite = False):

    # get the arguments
    city = args.city
    preferences = list(args.preferences)
    load_scale = args.load_scale
    if not np.isfinite(load_scale) or load_scale <= 0:
        raise ValueError("Load scale must be finite and positive.")
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ckp = os.path.join(fp_dir, "estimation", "prediction", "checkpoints", 
                          f"mubex-{city.lower()}-es", "latest")
    fp_imp = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_cfg = os.path.join(fp_ckp, "local_configs.yaml")
    fp_dmp = os.path.join(fp_dir, "estimation", "prediction", "inference")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # load the configuration file
    with open(fp_cfg, "r") as f:
        cfg = yaml.load(f, Loader = yaml.FullLoader)
    # load the image properties
    with open(fp_imp, "r") as f:
        image_properties = json.load(f)
    
    # record the inference settings and relative expert reference path
    structure = cfg["dataset"]["metropolis_es"]["structure"]
    fp_ref = structure["target"]["refer_dir"].replace("TBD", fp_dir)
    fp = os.path.join(fp_ref, "reference.json")
    with open(fp, "r") as f:
        reference = json.load(f)
    groups = [item["ind"] for item in reference.values()]
    if len(set(groups)) != len(groups):
        raise ValueError("Expert group IDs must be unique.")
    settings = {
        "version": 2, "city": city, "preferences": preferences,
        "min_height": 3.0,
        "load_scale": load_scale, "expert_groups": groups,
        "reference_dir": os.path.relpath(fp_ref, fp_dmp).replace(os.sep, "/"),
        "geometry_correction": dict(GEOMETRY_CORRECTION_SETTINGS)
    }

    # initialize the inference database
    fp = os.path.join(fp_dmp, "inference.db")
    with closing(sqlite3.connect(fp)) as connection:
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS building "
                "(uid TEXT PRIMARY KEY, ut TEXT NOT NULL, cy TEXT NOT NULL, "
                "ht REAL NOT NULL, expert_group INTEGER NOT NULL, "
                "wt BLOB NOT NULL CHECK(length(wt) = 40), "
                "fov_scale REAL NOT NULL)"
            )
            if overwrite:
                connection.execute("DELETE FROM building")
                connection.execute("DELETE FROM metadata")
            stored = connection.execute(
                "SELECT value FROM metadata WHERE key = 'settings'"
            ).fetchone()
            if stored is None:
                connection.executemany(
                    "INSERT INTO metadata VALUES (?, ?)", [
                        ("settings", json.dumps(settings)), ("complete", "false")
                    ]
                )
            else:
                stored_settings = json.loads(stored[0])
                if stored_settings.get("version") != 2:
                    raise ValueError(
                        "Unsupported inference version. Regenerate inference "
                        "with overwrite set to True."
                    )
                # operating modes share the same inferred building parameters
                stored_settings["preferences"] = preferences
                if stored_settings != settings:
                    raise ValueError(
                        "Inference settings have changed. "
                        "Set overwrite to True before running again."
                    )

        # get the buildings to process
        uid_processing = get_uid_processing(fp_bld, connection, overwrite)
        with connection:
            connection.execute(
                "INSERT INTO metadata VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value "
                "WHERE metadata.value != excluded.value",
                ("complete", json.dumps(not uid_processing))
            )
        if not uid_processing:
            print("Inference complete.")
            return
        dataset = building_dataset(uid_processing, fp_dir, cfg)
        geometry, correction = load_geometry_correction(
            fp_bld, fp_ref, image_properties
        )

        # load the model
        device = determine_device()
        model = load_model(network, fp_ckp, device)
        # set the batch size and create the dataloader
        batch_size = determine_batch_size(device, cfg["basic"]["backbone"])
        dataloader = DataLoader(
            dataset, batch_size = batch_size, shuffle = False,
            num_workers = 4, pin_memory = False
        )
        # infer and save the building parameters
        with torch.inference_mode():
            for data in tqdm(dataloader, desc = "Inference", unit = "batch"):
                res = infer_batch(
                    model, data, dataset.refer, dataset.profile, device
                )
                restore_load_scale(res, image_properties, load_scale)
                correct_geometry_weights(res, geometry, correction)
                archive_full_result(res, connection)
        with connection:
            connection.execute(
                "UPDATE metadata SET value = ? WHERE key = 'complete'",
                (json.dumps(True),)
            )


# ----------------------------------------------------------------------- #
# get the buildings to process
def get_uid_processing(fp_bld, connection, overwrite):

    # read the building data
    df_bld = pd.read_csv(
        fp_bld, usecols = ["uid"], dtype = str, keep_default_na = False
    )
    if (df_bld["uid"] == "").any() or df_bld["uid"].duplicated().any():
        raise ValueError("Building UIDs must be non-empty and unique.")
    uid_collection = df_bld["uid"].tolist()
    # remove the uids that have been processed
    if overwrite:
        return uid_collection
    uid_completion = {
        row[0] for row in connection.execute("SELECT uid FROM building")
    }
    return [uid for uid in uid_collection if uid not in uid_completion]


# ----------------------------------------------------------------------- #
# infer a batch of buildings
def infer_batch(model, data, refer, profile, device):

    batch, image, shape, known = data
    x = {
        "image": image.to(device, non_blocking = True),
        "shape": shape.to(device, non_blocking = True)
    }
    known = {
        k: v.to(device, non_blocking = True) for k, v in known.items()
    }
    res = {}
    y = model.infer_modes(x, {}, known, min_height = 3.0)
    attributes = {
        k: y[k].cpu().numpy().astype(np.float32)
        for k in ["ut", "cy", "ht", "wt"]
    }
    selected = y["expert"].cpu().tolist()
    for i, uid in enumerate(batch):
        res[uid] = {
            k: profile[k][int(np.argmax(attributes[k][i]))]
            for k in ["ut", "cy"]
        }
        res[uid]["ht"] = float(attributes["ht"][i].item())
        res[uid]["wt"] = attributes["wt"][i]
        res[uid]["expert_group"] = int(refer[selected[i]])
    return res


# ----------------------------------------------------------------------- #
# save the inference results for a batch of buildings
def archive_full_result(res, connection):

    rows = []
    for uid, result in res.items():
        # store effective float32 weights; geometry correction may reduce their sum
        wt = np.asarray(result["wt"], dtype = "<f4").flatten()
        if (wt.shape != (10,) or not np.all(np.isfinite(wt)) or np.any(wt < 0) or
            not np.isfinite(result["ht"]) or result["ht"] < 3.0 or
            not np.isfinite(result["fov_scale"]) or result["fov_scale"] <= 0):
            raise ValueError(f"Invalid building parameters for {uid}.")
        rows.append((
            uid, result["ut"], result["cy"], result["ht"],
            result["expert_group"], wt.tobytes(), result["fov_scale"]
        ))
    with connection:
        connection.executemany(
            "INSERT INTO building VALUES (?, ?, ?, ?, ?, ?, ?)", rows
        )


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
    """determine the GPU with the largest available memory"""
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
# determine batch size from the backbone and available GPU memory
def determine_batch_size(device, backbone) -> int:
    """Estimate an inference batch size while reserving 20% of total GPU memory."""

    # extra fixed and per-sample memory in GiB; the model is loaded
    # Conservative FP32 estimate for 256 x 256 images.
    memory_table = {"swin": (0.5, 0.055), "resnet": (0.5, 0.02)}
    if backbone not in memory_table:
        raise ValueError(f"Unknown MUBEX backbone: {backbone}")
    # reserve 20% of total GPU memory
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    available_memory = (free_memory - total_memory * 0.2) / (1024 ** 3)
    fixed_memory, sample_memory = memory_table[backbone]
    batch_size = min(256, int((available_memory - fixed_memory) / sample_memory))
    if batch_size < 1:
        raise RuntimeError(
            f"Insufficient GPU memory for MUBEX ({backbone}) on {device}."
        )
    return 2 ** (batch_size.bit_length() - 1)
