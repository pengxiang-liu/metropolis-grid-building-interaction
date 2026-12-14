# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script pre-trains the model for building attribute annotation.
"""

import os
import platform
import subprocess
import torch


# ----------------------------------------------------------------------- #
# run pre-training on satellite imagery
def run_training_on_satellite(config, args, task, map_service):

    # get the arguments
    city = args.city
    network = args.models[task]["network"]
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_ckp = os.path.join(fp_dmp, f"{network}-{city.lower()}-{task}",
                          map_service, "latest")
    if os.path.exists(fp_ckp):
        print(f"Checkpoint {fp_ckp} already exists.")
        return
    # run the pre-training
    print(f"Running {task} pre-training for {city} ({map_service})...")
    cmd = construct_cmd(config, args, task, map_service)
    subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# run pre-training on building footprints
def run_training_on_footprint(config, args, task, map_feature):

    # get the arguments
    city = args.city
    network = args.models[task]["network"]
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_ckp = os.path.join(fp_dmp, f"{network}-{city.lower()}-{task}",
                          map_feature, "latest")
    if os.path.exists(fp_ckp):
        print(f"Checkpoint {fp_ckp} already exists.")
        return
    # run the pre-training
    print(f"Running {task} pre-training for {city} ({map_feature})...")
    cmd = construct_cmd(config, args, task, map_feature = map_feature)
    subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# construct command
def construct_cmd(config, args, task, map_service = None, map_feature = None):
    # get the model settings
    model = args.models[task]
    # set the source file path
    fp_src = os.path.join(config.get("path", "src"), "module", 
                          "deepvision", "train.py")
    # determine the device and batch size
    device = determine_device()
    batch_size = determine_batch_size(device, model)
    epochs = 100 if task == "fp" else 200
    # create the command
    cmd = [
        config.get("exec", "venv"), fp_src,
        "--task", task,
        "--network", model["network"],
        "--city", args.city,
        "--device", device,
        "--batch_size", str(batch_size),
        "--epochs", str(epochs)
    ]
    if model.get("backbone") is not None:
        cmd += ["--backbone", model["backbone"]]
    if map_service is not None:
        cmd += ["--map_service", map_service]
    if map_feature is not None:
        cmd += ["--map_feature", map_feature]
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
# determine batch size from model settings and available GPU memory
def determine_batch_size(device, model) -> int:
    """Estimate a training batch size while reserving 20% of total GPU memory."""

    # resolve the default backbone
    network = model["network"]
    backbone = model.get("backbone")
    if backbone is None:
        backbone = {
            "swin": "swin_v2_b", "resnet": "resnet50", "vae": "resnet_vae"
        }.get(network)
    # approximate fixed and per-sample memory in GiB, including runtime overhead
    # FP32/AdamW, RGB 256 x 256 or grayscale 64 x 64 (VAE), tested on RTX 4060
    memory_table = {
        ("swin", "swin_v2_b"): (2.5, 0.35),
        ("resnet", "resnet18"): (1.25, 0.05),
        ("resnet", "resnet34"): (1.5, 0.06),
        ("resnet", "resnet50"): (1.5, 0.12),
        ("resnet", "resnet101"): (1.75, 0.18),
        ("resnet", "resnet152"): (2.0, 0.24),
        ("vae", "resnet_vae"): (1.25, 0.004),
        ("vae", "vanilla_vae"): (1.0, 0.001)
    }
    key = (network, backbone)
    if key not in memory_table:
        raise ValueError(f"Unknown model: {network} - {backbone}")
    # reserve 20% of total GPU memory
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    available_memory = (free_memory - total_memory * 0.2) / (1024 ** 3)
    fixed_memory, sample_memory = memory_table[key]
    batch_size = min(512, int((available_memory - fixed_memory) / sample_memory))
    if batch_size < 1:
        raise RuntimeError(
            f"Insufficient GPU memory for {network} - {backbone} on {device}."
        )
    return 2 ** (batch_size.bit_length() - 1)
