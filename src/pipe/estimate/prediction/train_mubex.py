# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script trains the MUBEX model for demand flexibility estimation.
"""

import os
import subprocess
import platform
import json
import torch


# ----------------------------------------------------------------------- #
# train the MUBEX model
def train_mubex_model(config, args):

    # get the arguments
    city = args.city
    # set the configuration file
    cfg = f"mubex-{city.lower()}-es"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "estimation", "prediction", "checkpoints")
    fp_ckp = os.path.join(fp_dmp, cfg, "latest")
    if os.path.exists(fp_ckp):
        print(f"Checkpoint {fp_ckp} already exists.")
        return
    # run the pre-training
    print(f"Running model training for {cfg}...")
    cmd = construct_cmd(config, args, cfg)
    subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# construct command
def construct_cmd(config, args, cfg):
    from deepvision.configure import build_config

    # read the imagery selected during annotation
    fp_sel = os.path.join(config.get("path", "data"), args.city,
                          "annotation", "checkpoints", "selection.json")
    with open(fp_sel, "r") as f:
        selection = json.load(f)
    # read the model settings used by the trainer
    model = build_config(
        args.city, "es", map_service = selection["map_service"],
        map_feature = selection["map_feature"]
    )
    # set the source file path
    fp_src = os.path.join(config.get("path", "src"), "module", 
                          "deepvision", "train.py")
    # determine the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device, model["basic"]["backbone"])
    epochs = 100
    # create the command
    cmd = [
        config.get("exec", "venv"), fp_src,
        "--task", "es",
        "--city", args.city,
        "--map_service", selection["map_service"],
        "--map_feature", selection["map_feature"],
        "--device", device,
        "--batch_size", str(batch_size),
        "--epochs", str(epochs)
    ]
    if platform.system() != "Windows":
        cmd += ["--num_workers", "4"]
    return cmd


# ----------------------------------------------------------------------- #
# get the device with the largest available memory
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
# determine batch size from the backbone and available GPU memory
def determine_batch_size(device, backbone) -> int:
    """Estimate a training batch size while reserving 20% of total GPU memory."""

    # approximate fixed and per-sample memory in GiB, including runtime overhead
    # Conservative FP32/AdamW estimate for 256 x 256 images,
    # with 80 x 10 x 17520 reference values per sample.
    # attribute backbones frozen, as in the ES training configuration
    memory_table = {"swin": (2.25, 0.12), "resnet": (1.5, 0.12)}
    if backbone not in memory_table:
        raise ValueError(f"Unknown MUBEX backbone: {backbone}")
    # reserve 20% of total GPU memory
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    available_memory = (free_memory - total_memory * 0.2) / (1024 ** 3)
    fixed_memory, sample_memory = memory_table[backbone]
    batch_size = min(512, int((available_memory - fixed_memory) / sample_memory))
    if batch_size < 1:
        raise RuntimeError(
            f"Insufficient GPU memory for MUBEX ({backbone}) on {device}."
        )
    return 2 ** (batch_size.bit_length() - 1)
