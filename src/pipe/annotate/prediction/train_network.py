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
import torch


# ----------------------------------------------------------------------- #
# run pre-training script
def run_training_script(config, args, cfg):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_ckp = os.path.join(fp_dmp, cfg, "latest")
    if os.path.exists(fp_ckp):
        print(f"Checkpoint {fp_ckp} already exists.")
        return
    # run the pre-training
    print(f"Running pre-training for {cfg}...")
    cmd = construct_cmd(config, args, cfg)
    os.system(cmd)


# ----------------------------------------------------------------------- #
# construct command
def construct_cmd(config, args, cfg):
    # set the source file path
    fp_src = os.path.join(config.get("path", "src"), "module", 
                          "deepvision", "train.py")
    # calculate the batch size based on the GPU memory
    device = determine_device()
    free_memory, _ = torch.cuda.mem_get_info(device)
    free_memory = round(free_memory / (1024 ** 3))  # convert to GB
    if cfg.endswith("fp.yaml"):
        batch_size = 512
        epochs = 101
    else:
        match free_memory:
            case _ if free_memory <= 8:
                batch_size = 32
            case _ if free_memory <= 16:
                batch_size = 64
            case _ if free_memory <= 24:
                batch_size = 128
            case _:
                batch_size = 256
        epochs = 501
    # create the command
    cmd = "python"
    cmd += ' ' + fp_src
    cmd += ' --cfg "{}"'.format(cfg)
    cmd += ' --device "{}"'.format(device)
    cmd += ' --batch_size {}'.format(batch_size)
    cmd += ' --epochs {}'.format(epochs)
    cmd += ' --num_workers 4' if platform.system() != 'Windows' else ''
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