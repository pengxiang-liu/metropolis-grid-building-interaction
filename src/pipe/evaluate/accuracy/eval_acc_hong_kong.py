# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script validates the ERA5-based MUBEX prediction against the HKUST meter.
"""

import os
import sys
import configparser
import argparse
import pandas as pd
import numpy as np

from util_download import tqdm_downloader
from util_rebuild import HKUST, rebuild_experts


# ----------------------------------------------------------------------- #
# evaluate the results in Hong Kong
def main(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_acc = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_res = os.path.join(fp_acc, "results")
    fp_wsp = os.path.join(fp_acc, "workspace")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    for f in [fp_res, fp_wsp]:
        os.makedirs(f, exist_ok = True)

    # get the demand
    load_real = get_referenced_data(fp_wsp)
    load_calc = get_calculated_data(config, args, fp_wsp)

    # write the hourly comparison to a CSV file
    df = pd.DataFrame({
        "time": pd.date_range(
            "2023-01-01", "2024-01-01", freq = "h", inclusive = "left"
        ),
        "real (kWh)": load_real,
        "calc (kWh)": load_calc
    })
    df.to_csv(fp_out, index = False)

    # Match the calendar heatmap's hourly percentages and give each day equal weight.
    real, calc = df["real (kWh)"], df["calc (kWh)"]
    scale = np.maximum(real, calc)
    rates = ((calc - real).abs() / scale.where(scale > 0) * 100).round(2)
    rates = rates.where(rates.between(0, 100))
    daily = rates.groupby(df["time"].dt.normalize()).mean()
    means = {"2023": daily.mean()}
    for quarter, error in daily.groupby(daily.index.quarter).mean().items():
        means[f"2023 Q{quarter}"] = error
    for period, error in means.items():
        value = f"{error:.2f}%" if pd.notna(error) else "N/A"
        print(f"{period}  mean daily relative error = {value}")


# ----------------------------------------------------------------------- #
# get the referenced data
def get_referenced_data(fp_wsp):

    # download raw data from the GitHub repository
    fp_mtr = os.path.join(fp_wsp, "Building_Consumption_Data.xlsx")
    repo = "LiMingchen159/HKUST_Meter_Brick"
    xlsx = "Step_By_Step_Tutorial/Building_Consumption_Data.xlsx"
    url = f"https://raw.githubusercontent.com/{repo}/master/{xlsx}"
    if not os.path.isfile(fp_mtr):
        tqdm_downloader(url, fp_mtr)

    # read the meter readings and validate the hourly data
    df_mtr = pd.read_excel(fp_mtr, parse_dates = ["time"]).set_index("time")
    meter = df_mtr["Building_Consumption_data"].sort_index()
    hours = pd.date_range("2023-01-01", "2024-01-01", freq = "h")
    if not np.isfinite(meter.reindex(hours).to_numpy()).all():
        raise ValueError(
            f"Missing hourly readings for 2023: {fp_mtr}"
        )

    # Label each difference by the start of its hourly interval.
    load = meter.shift(-1) - meter
    interval = meter.index.to_series().diff().shift(-1)
    valid = interval.eq(pd.Timedelta(hours = 1)) & load.between(0, 100_000)
    # Keep readings outside the year so boundary outliers can be interpolated.
    load = load.where(valid).interpolate(method = "time", limit_area = "inside")
    load = load.reindex(hours[:-1])
    if load.isna().any():
        raise ValueError(f"Expected valid hourly meter readings: {fp_mtr}")
    annual_kwh = load.sum()
    if annual_kwh <= 0:
        raise ValueError(f"Expected positive annual meter: {fp_mtr}")

    # Normalize to HKUST's reported campus electricity use in 2023-24.
    # https://sust.hkust.edu.hk/performances/energy
    # - total campus electricity consumption: 97,000,000 kWh
    # - main academic building (53.52%) + main chiller plant (18.08%)
    baseline = 5000
    adjusted = load.to_numpy() - baseline
    modified = adjusted * (97_000_000 * (0.5352 + 0.1808) / adjusted.sum())
    return modified


# ----------------------------------------------------------------------- #
# infer the hourly HKUST electricity demand in kWh
def get_calculated_data(config, args, fp_wsp):

    # infer the HKUST expert group and weights from the trained MUBEX model
    results = infer_hkust(config, args, HKUST)
    experts = rebuild_experts(config, args, fp_wsp, results)
    # combine the ERA5 experts and restore the hourly electricity in kWh
    weights = np.asarray(results["wt"], dtype = np.float32)
    return (weights @ experts) * results["ht"] * results["fov_scale"]


# ----------------------------------------------------------------------- #
# infer the HKUST expert group and weights from the trained MUBEX model
def infer_hkust(config, args, building):

    import torch
    from PIL import Image
    from torchvision.transforms import transforms as T
    from deepvision.configure import build_config
    from deepvision.network import create_model

    city = args.city
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pth = os.path.join(fp_dir, "estimation", "prediction", "checkpoints",
                          f"mubex-{city.lower()}-es", "latest", "model_best.pth")

    # use the same category order and image transforms as training
    df_ut = pd.read_csv(os.path.join(fp_std, "use_type.csv"), dtype = str)
    df_cy = pd.read_csv(os.path.join(fp_std, "construction_year.csv"), dtype = str)
    use_types = sorted(set(df_ut[city]) - {"unknown"})
    years = sorted(set(df_cy[city]) - {"unknown"})
    cy = df_cy.set_index("original").loc[str(building["year"]), city]
    known = {
        "ut": torch.tensor([use_types.index(building["ut"])]),
        "cy": torch.tensor([years.index(cy)]),
        "ht": torch.tensor([[float(building["ht"])]])
    }
    cfg = build_config(city, "es", map_service = "ESRI", map_feature = "building")
    target = cfg["dataset"]["metropolis_es"]["structure"]["target"]
    transform = T.Compose([T.ToTensor(), T.Resize((256, 256))])
    x = {}
    for key in ["image", "shape"]:
        fp = os.path.join(target[key + "_dir"], building["uid"] + ".png")
        with Image.open(fp) as img:
            x[key] = transform(img.convert("RGB")).unsqueeze(0)

    # the checkpoint includes all four backbones
    cfg["basic"]["pretrain_backbone"] = False
    cfg["basic"]["pretrain_model"] = False
    model = create_model(cfg)
    model.load_state_dict(torch.load(fp_pth, map_location = "cpu",
                                     weights_only = True)["model"])
    model.eval()
    y = model.infer_modes(x, {}, known, min_height = 3.0)
    return {
        **building, "cy": cy, "expert_group": y["expert"].item(),
        "wt": y["wt"][0].tolist()
    }


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        choices = ["Hong_Kong"], help = "city name")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # modify system path
    sys.path.append(config.get("path", "src"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))

    # main function
    main(config, args)
