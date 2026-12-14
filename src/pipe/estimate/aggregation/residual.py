# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script aggregates validation residuals for building energy demand.
"""

import os
import json
import torch
import yaml
import numpy as np
import pandas as pd

from tqdm import tqdm
from torch.utils.data import DataLoader
from prediction.infer_mubex import (
    building_dataset, load_model, determine_device, determine_batch_size,
    infer_batch
)
from prediction.geometry import (
    restore_load_scale, load_geometry_correction, correct_geometry_weights
)
from .timeline import load_expert_reference


# ----------------------------------------------------------------------- #
# aggregate the residual information
def aggregate_residual_info(config, args):
    """Save hourly (actual - predicted) / predicted residuals by UID.

    Both loads use typical-mode kWh. Zero actual and predicted loads give
    zero residual; nonzero actual loads with zero predictions give NaN.
    """
    from deepvision.network import create_model

    # set the path
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_est = os.path.join(fp_dir, "estimation")
    fp_ckp = os.path.join(fp_est, "prediction", "checkpoints",
                          f"mubex-{args.city.lower()}-es", "latest")
    fp_cfg = os.path.join(fp_ckp, "local_configs.yaml")
    fp_imm = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_dmp = os.path.join(fp_est, "aggregation", "residual")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)

    # load the validation UIDs and imagery metadata
    with open(fp_cfg, "r") as f:
        cfg = yaml.load(f, Loader = yaml.FullLoader)
    target = cfg["dataset"]["metropolis_es"]["structure"]["target"]
    fp_ann = target["annot_dir"].replace("TBD", fp_dir)
    fp_dmd = target["usage_dir"].replace("TBD", fp_dir)
    with open(os.path.join(fp_ann, "valid.json"), "r") as f:
        uid_collection = list(json.load(f))
    with open(fp_imm, "r") as f:
        image_properties = json.load(f)

    # reuse the full inference inputs, known attributes and expert curves
    dataset = building_dataset(uid_collection, fp_dir, cfg)
    reference = load_expert_reference(dataset.refer_dir, ["typical"])
    geometry, correction = load_geometry_correction(
        fp_bld, dataset.refer_dir, image_properties
    )
    device = determine_device()
    model = load_model(create_model, fp_ckp, device)
    batch_size = determine_batch_size(device, cfg["basic"]["backbone"])
    dataloader = DataLoader(
        dataset, batch_size = batch_size, shuffle = False,
        num_workers = args.num_workers, pin_memory = False
    )

    # reconstruct physical loads and compare with the original curves
    residual = {energy: {} for energy in ["GRID", "FUEL"]}
    with torch.inference_mode():
        for data in tqdm(dataloader, desc = "Residual", unit = "batch"):
            res = infer_batch(
                model, data, dataset.refer, dataset.profile, device
            )
            restore_load_scale(res, image_properties, args.load_scale)
            correct_geometry_weights(res, geometry, correction)
            for uid, result in res.items():
                cluster = reference[result["expert_group"]]
                predicted = result["wt"] @ cluster["load"]["typical"]
                predicted = predicted.astype(float).reshape(2, 8760).T
                predicted *= result["ht"] * result["fov_scale"]
                fp = os.path.join(fp_dmd, uid, "typical_actual.csv")
                actual = pd.read_csv(fp, index_col = 0)[["GRID", "FUEL"]]
                actual = actual.to_numpy(dtype = float)
                error = np.divide(
                    actual - predicted, predicted,
                    out = np.full_like(predicted, np.nan),
                    where = predicted != 0
                )
                error[(actual == 0) & (predicted == 0)] = 0
                for i, energy in enumerate(residual):
                    residual[energy][uid] = error[:, i]

    # save hourly residuals in validation order without an extra index column
    for energy, values in residual.items():
        fp = os.path.join(fp_dmp, f"residual_{energy}.csv")
        pd.DataFrame(values, columns = uid_collection).to_csv(
            fp, index = False, float_format = "%.4f"
        )
