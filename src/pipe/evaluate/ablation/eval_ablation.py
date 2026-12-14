# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Train and compare four MUBEX variants on the existing Hong Kong splits."""

import os
import sys
import json
import time
import random
import argparse
import configparser
import platform
from copy import deepcopy
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "module"))

from deepvision.backbone import create_backbone
from deepvision.configure import build_config
from deepvision.loss import create_loss_function
from deepvision.optimize import create_optimizer
from deepvision.schedule import create_scheduler
from deepvision.operation.fit import move_to_device, train_one_epoch
from deepvision.dataset.dataset_metropolis_es import metropolis_es_regression
from deepvision.network.model_mubex import (
    MUBEX, SwitchBlock, FusionBlock, ExpertBlock
)
from pipe.estimate.prediction.train_mubex import (
    determine_device, determine_batch_size
)

VARIANTS = ("baseline", "switch_fc", "fusion_fc", "library_fc")


# ----------------------------------------------------------------------- #
# concatenate two inputs before a linear projection
class ConcatRouter(nn.Module):
    """Project concatenated attributes, optionally normalizing expert weights."""

    def __init__(self, input_dim, output_dim, softmax = False):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.softmax = softmax

    def forward(self, x1, x2, known = None):
        x = self.fc(torch.cat((x1, x2), dim = -1))
        return x.softmax(dim = -1) if self.softmax else x


# ----------------------------------------------------------------------- #
# concatenate two inputs before a linear projection
class ConcatFusion(nn.Module):
    """Project concatenated attributes, optionally normalizing expert weights."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.ac = nn.Sigmoid()

    def forward(self, x1, x2, known = None):
        x = self.fc(torch.cat((x1, x2), dim = -1))
        return self.ac(x)


# ----------------------------------------------------------------------- #
# build only the trainable part of MUBEX
class MUBEXAblation(MUBEX):
    """Keep the original forward path except when replacing the library."""

    def __init__(self, variant = "baseline", pretrained = True):
        nn.Module.__init__(self)
        self.backbone_fp = create_backbone(
            "resnet18", num_classes = 7, pretrained = pretrained
        )
        self.log_vars = nn.Parameter(torch.zeros(4))
        self.switch_layer = SwitchBlock(10, 8, 80)
        self.fusion_layer = FusionBlock(1, 7, 8)
        self.expert_layer = nn.ModuleList([
            ExpertBlock(8, 10) for _ in range(80)
        ])
        self.register_buffer("refer", None, persistent = False)
        self.variant = variant
        if variant == "switch_fc":
            self.switch_layer = ConcatRouter(18, 80, softmax = True)
        if variant == "fusion_fc":
            self.fusion_layer = ConcatFusion(8, 8)
        if variant == "library_fc":
            self.decoder = nn.Linear(800, 17520)

    def encode_buildings(self, x, known = None, min_height = None):
        attributes = {k: x[k] for k in ("ut", "cy", "ht")}
        v_switch = self.switch_layer(x["ut"], x["cy"])
        v_fp = self.backbone_fp(x["shape"])
        v_fusion = self.fusion_layer(x["ht"], v_fp)
        return attributes, v_switch, v_fusion

    def forward(self, x):
        if self.variant != "library_fc":
            return super().forward(x)
        attributes, v_switch, v_fusion = self.encode_buildings(x)
        v_expert = torch.stack([
            expert(v_fusion) for expert in self.expert_layer
        ], dim = 1)
        weights = (v_expert * v_switch.unsqueeze(-1)).flatten(1)
        return {**attributes, "es": self.decoder(weights),
                "log_vars": self.log_vars}


# ----------------------------------------------------------------------- #
# retain the existing labels and transforms without rereading satellite images
class CachedBuildings(metropolis_es_regression):
    """Read footprint images and pair them with cached satellite attributes."""

    def __init__(self, cfg, stage):
        super().__init__(cfg, stage)
        self.uids = [os.path.splitext(os.path.basename(fp))[0]
                     for fp in self.input_data["image"]]
        self.attributes = {}
        self.labels = {}
        for key in ("ut", "cy"):
            self.labels[key] = torch.tensor([
                self.profile[key].index(v) for v in self.label_data[key]
            ], dtype = torch.long)
        self.labels["ht"] = torch.tensor(
            self.label_data["ht"], dtype = torch.float32
        ).unsqueeze(-1)
        self.labels["es"] = torch.from_numpy(
            np.asarray(self.label_data["es"], dtype = np.float32)
        )
        del self.label_data

    def read_image(self, idx, key):
        image = cv.imread(self.input_data[key][idx], cv.IMREAD_COLOR)
        return self.transforms(cv.cvtColor(image, cv.COLOR_BGR2RGB))

    def __getitem__(self, idx):
        inputs = {k: v[idx] for k, v in self.attributes.items()}
        inputs["shape"] = self.read_image(idx, "shape")
        labels = {k: v[idx] for k, v in self.labels.items()}
        return inputs, labels


# ----------------------------------------------------------------------- #
# read satellite images once for frozen feature extraction
class AttributeImages(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data.read_image(idx, "image")


# ----------------------------------------------------------------------- #
# seed initialization separately from the shared data loader order
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------- #
# identify the source files used by the attribute cache
def file_stamp(path):
    path = Path(path).resolve()
    info = path.stat()
    return [str(path), info.st_size, info.st_mtime_ns]


# ----------------------------------------------------------------------- #
# cache one attribute backbone at a time to limit GPU memory use
@torch.inference_mode()
def cache_attributes(cfg, datasets, folder):
    started = time.perf_counter()
    folder.mkdir(parents = True, exist_ok = True)
    device = cfg["basic"]["device"]
    local = cfg["dataset"]["metropolis_es"]
    weights = cfg["network"]["pretrained_weights"]["mubex_swin"]
    metadata = {
        stage: {"uids": data.uids,
                "images": [file_stamp(fp) for fp in data.input_data["image"]],
                "transforms": local[f"transforms_{stage}"]}
        for stage, data in datasets.items()
    }
    for key, channels in (("ut", 10), ("cy", 8), ("ht", 1)):
        fp = folder / f"{key}.pth"
        source = {"checkpoint": file_stamp(weights[f"backbone_{key}"]),
                  "datasets": metadata, "backbone": "swin_v2_b",
                  "dtype": "float32", "torch": str(torch.__version__)}
        cached = torch.load(fp, weights_only = True) if fp.is_file() else None
        if cached is None or cached["source"] != source:
            print(f"Caching satellite attribute: {key}", flush = True)
            model = create_backbone("swin_v2_b", num_classes = channels)
            model.load_state_dict(torch.load(
                weights[f"backbone_{key}"], map_location = "cpu",
                weights_only = True
            )["model"])
            model.requires_grad_(False).eval().to(device)
            cached = {"source": source, "values": {}}
            for stage, data in datasets.items():
                loader = DataLoader(
                    AttributeImages(data), batch_size = cfg["basic"]["batch_size"],
                    num_workers = cfg["basic"]["num_workers"], pin_memory = True
                )
                values = []
                for batch, images in enumerate(loader):
                    values.append(model(images.to(device)).cpu())
                    if (batch + 1) % 25 == 0 or batch + 1 == len(loader):
                        print(f"  {stage}: {batch + 1}/{len(loader)}", flush = True)
                cached["values"][stage] = torch.cat(values)
            torch.save(cached, fp)
            del model
            torch.cuda.empty_cache()
        else:
            print(f"Reusing satellite attribute: {key}", flush = True)
        for stage, data in datasets.items():
            data.attributes[key] = cached["values"][stage]
    return time.perf_counter() - started


# ----------------------------------------------------------------------- #
# accumulate pointwise errors before taking the square root
@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for inputs, labels in loader:
        outputs = model(move_to_device(inputs, device))
        error = (outputs["es"] - labels["es"].to(device)).double()
        error = error.reshape(-1, 2, 8760)
        # per-building and per-energy errors; every building has equal length
        rows.append(torch.stack((error.abs().mean(-1), error.square().mean(-1)),
                                dim = -1).cpu())
    errors = torch.cat(rows).numpy()
    metrics = {"mae": float(errors[:, :, 0].mean()),
               "rmse": float(np.sqrt(errors[:, :, 1].mean()))}
    buildings = {"uid": loader.dataset.uids}
    buildings["mae"] = errors[:, :, 0].mean(1)
    buildings["rmse"] = np.sqrt(errors[:, :, 1].mean(1))
    for i, energy in enumerate(("grid", "fuel")):
        metrics[f"{energy}_mae"] = float(errors[:, i, 0].mean())
        metrics[f"{energy}_rmse"] = float(np.sqrt(errors[:, i, 1].mean()))
        buildings[f"{energy}_mae"] = errors[:, i, 0]
        buildings[f"{energy}_rmse"] = np.sqrt(errors[:, i, 1])
    return metrics, pd.DataFrame(buildings)


# ----------------------------------------------------------------------- #
# compare each variant from the same shared initialization
def train_variant(cfg, datasets, reference, initial, variant, folder):
    folder.mkdir(parents = True, exist_ok = True)
    cfg = deepcopy(cfg)
    cfg["freeze"] = {}
    if variant == "switch_fc":
        cfg["network"]["callbacks"] = {}
    warm_up = cfg["scheduler"]["warm_up_epochs"]
    cfg["basic"]["epochs"] += warm_up
    device = cfg["basic"]["device"]
    seed = cfg["basic"]["seed"]
    set_seed(seed)
    model = MUBEXAblation(variant, pretrained = False)
    # replacement parameters keep their random initialization
    state = model.state_dict()
    state.update({k: v for k, v in initial.items() if k in state})
    model.load_state_dict(state)
    model.refer = reference.to(device) if variant != "library_fc" else None
    model.to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loaders = {}
    for stage, data in datasets.items():
        loaders[stage] = DataLoader(
            data, batch_size = cfg["basic"]["batch_size"],
            shuffle = stage == "train", num_workers = cfg["basic"]["num_workers"],
            persistent_workers = cfg["basic"]["num_workers"] > 0,
            pin_memory = True, generator = torch.Generator().manual_seed(seed)
        )
    optimizer = create_optimizer(model, cfg)
    scheduler = create_scheduler(optimizer, cfg, len(loaders["train"]))
    loss_func = create_loss_function(cfg)
    set_seed(seed)
    history, best = [], float("inf")
    started = time.perf_counter()
    for epoch in range(cfg["basic"]["epochs"]):
        loss, lr = train_one_epoch(
            cfg, model, optimizer, loaders["train"], epoch,
            lr_scheduler = scheduler, loss_func = loss_func
        )
        metrics, buildings = evaluate(model, loaders["valid"], device)
        if not np.isfinite([loss, *metrics.values()]).all():
            raise RuntimeError(f"Non-finite loss or metrics: {variant}, epoch {epoch}")
        history.append({"epoch": epoch, "warm_up": epoch < warm_up,
                        "loss": loss, "lr": lr, **metrics,
                        "elapsed_seconds": time.perf_counter() - started})
        pd.DataFrame(history).to_csv(folder / "history.csv", index = False)
        if epoch >= warm_up and metrics["mae"] < best:
            best = metrics["mae"]
            result = {"variant": variant, "best_epoch": epoch,
                      "trainable_parameters": params, **metrics}
            torch.save({"model": model.state_dict(), "variant": variant,
                        "epoch": epoch, "cfg": cfg}, folder / "model_best.pth")
            buildings.to_csv(folder / "buildings.csv", index = False)
        print(f"{variant} epoch {epoch}: MAE={metrics['mae']:.6f} "
              f"RMSE={metrics['rmse']:.6f}", flush = True)
    result["training_seconds"] = time.perf_counter() - started
    with (folder / "result.json").open("w") as f:
        json.dump(result, f, indent = 4)
    return result


# ----------------------------------------------------------------------- #
# preserve the existing split and document direct library overlap
def dataset_info(cfg, datasets):
    target = cfg["dataset"]["metropolis_es"]["structure"]["target"]
    with open(os.path.join(target["refer_dir"], "reference.json")) as f:
        library = json.load(f)
    selected = {uid for item in library.values() for uid in item["uid"]
                if uid != "PT2"}
    overlap = sorted(selected.intersection(datasets["valid"].uids))
    return {
        "train_samples": len(datasets["train"]),
        "valid_samples": len(datasets["valid"]),
        "library_valid_overlap": len(overlap), "overlap_uids": overlap,
        "notes": [
            "Existing splits and library retained; validation is not an independent test.",
            "Targets are typical simulated GRID/FUEL profiles, scaled by FOV and height.",
            "switch_fc changes both routing weights and hard-to-soft inference.",
            "fusion_fc concatenates height and footprint features and applies an 8-16-8 ReLU MLP.",
            "library_fc adds a randomly initialized 800-to-17520 linear decoder.",
            "Results reflect one training seed."
        ]
    }


# ----------------------------------------------------------------------- #
# resolve one device and batch size for every variant
def configure_runtime(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for ablation training.")
    device = args.device or determine_device()
    if device == "cuda":
        device = "cuda:0"
    if torch.device(device).type != "cuda":
        raise ValueError("Select a CUDA device, such as cuda:0.")
    torch.cuda.set_device(device)
    # reuse the conservative Swin memory budget, also covering cache extraction
    batch_size = args.batch_size or determine_batch_size(device, "swin")
    num_workers = args.num_workers
    if num_workers is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        num_workers = 0 if platform.system() == "Windows" else min(4, cpus or 1)
    if batch_size < 1 or num_workers < 0 or args.epochs < 1:
        raise ValueError("Invalid batch size, worker count or training epochs.")
    return {"device": device, "batch_size": batch_size,
            "num_workers": num_workers}


# ----------------------------------------------------------------------- #
# export compact tables while retaining training artifacts in the sandbox
def summarize_results(results, checkpoints, output):
    summary = pd.DataFrame(results)
    if "baseline" in summary["variant"].values:
        baseline = summary.loc[summary["variant"] == "baseline"].iloc[0]
        for metric in ("mae", "rmse", "grid_mae", "grid_rmse",
                       "fuel_mae", "fuel_rmse"):
            summary[f"{metric}_change_pct"] = (
                (summary[metric] / baseline[metric] - 1) * 100
                if baseline[metric] != 0 else np.nan
            )
    buildings = []
    for variant in summary["variant"]:
        frame = pd.read_csv(checkpoints / variant / "buildings.csv")
        frame.insert(0, "variant", variant)
        buildings.append(frame)
    summary.to_csv(output / "summary.csv", index = False)
    pd.concat(buildings, ignore_index = True).to_csv(
        output / "buildings.csv", index = False
    )
    return summary


# ----------------------------------------------------------------------- #
# run all selected variants without modifying existing prediction checkpoints
def evaluate_ablation(config, args):
    # keep final tables in data and reusable training artifacts in the sandbox
    base = Path(config.get("path", "data")) / args.city
    output = base / "evaluation" / "ablation"
    sandbox = (Path(config.get("path", ".tmp")) / "sandbox" /
               "evaluation" / "ablation" / args.city)
    if not args.overwrite and all((output / name).is_file() for name in (
        "summary.csv", "buildings.csv", "auxiliary.json"
    )):
        print(f"Results already exist: {output}. Use --overwrite to train again.")
        return
    output.mkdir(parents = True, exist_ok = True)
    runtime = configure_runtime(args)
    print(f"Runtime: {runtime}", flush = True)
    torch.set_num_threads(min(4, os.cpu_count()))
    cv.setNumThreads(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    with (base / "annotation" / "checkpoints" / "selection.json").open() as f:
        selection = json.load(f)
    cfg = build_config(args.city, "es", **selection)
    for key in ("epochs", "seed"):
        cfg["basic"][key] = getattr(args, key)
    cfg["basic"].update(runtime)
    cfg["basic"]["val_interval"] = 1
    cfg["log"]["print_freq"] = 25
    print(f"Results: {output}; checkpoints: {sandbox / 'checkpoints'}", flush = True)
    print("Loading the existing training and validation data ...", flush = True)
    datasets = {stage: CachedBuildings(cfg, stage) for stage in ("train", "valid")}
    reference = datasets["train"].extra_data["refer"]
    assert reference.shape == (80, 10, 17520), "Expected the Hong Kong UBEM library."
    info = dataset_info(cfg, datasets)
    info.update({"cfg": cfg, "variants": args.variants,
                 "device_name": torch.cuda.get_device_name(runtime["device"])})
    info["cache_seconds"] = cache_attributes(cfg, datasets, sandbox / "cache")
    set_seed(args.seed)
    initial = MUBEXAblation(pretrained = True).state_dict()
    results = []
    for variant in args.variants:
        print(f"Training {variant} ...", flush = True)
        results.append(train_variant(
            cfg, datasets, reference, initial, variant,
            sandbox / "checkpoints" / variant
        ))
        torch.cuda.empty_cache()
    summary = summarize_results(results, sandbox / "checkpoints", output)
    with (output / "auxiliary.json").open("w") as f:
        json.dump(info, f, indent = 4)
    print(summary.to_string(index = False), flush = True)
    print(f"Saved results to {output}", flush = True)


# ----------------------------------------------------------------------- #
# parse the experiment settings
def parse_option():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--city", default = "Hong_Kong")
    parser.add_argument("--variants", nargs = "+", choices = VARIANTS,
                        default = list(VARIANTS))
    parser.add_argument("--epochs", type = int, default = 30)
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--batch_size", type = int, default = 0,
                        help = "batch size shared by all variants (0: auto)")
    parser.add_argument("--device", default = None,
                        help = "CUDA device (default: GPU with most free memory)")
    parser.add_argument("--num_workers", type = int, default = None,
                        help = "data workers (default: 0 on Windows, up to 4 elsewhere)")
    parser.add_argument("--overwrite", action = "store_true",
                        help = "train again and replace existing ablation results")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# script entry point
if __name__ == "__main__":
    os.chdir(ROOT)
    config = configparser.ConfigParser()
    config.read("config.ini")
    evaluate_ablation(config, parse_option())
