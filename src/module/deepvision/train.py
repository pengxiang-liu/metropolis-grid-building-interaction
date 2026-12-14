# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script trains the neural network model based on given parameters and 
dataset.
"""

import os
import sys
import argparse
import configparser
import shutil
import yaml
import datetime

from copy import deepcopy
from configure import build_config, resolve_task


# ----------------------------------------------------------------------- #
# train, validate and save the configured model
def train(config, args):
    """
    Train, validate and save the configured model.
    Args:
    - config (configparser.ConfigParser): Project configuration.
    - args (argparse.Namespace): Task name and command-line overrides.
    """

    import torch

    # refactor configuration
    config, changelog = merge_config(config, args)
    # convert local config as a structure
    cfg = config["cfg_local"]

    # check the selected attribute checkpoints before training MUBEX
    if ("metropolis_es" in cfg["dataset"] and cfg["basic"]["pretrain_backbone"]):
        name = cfg["network"]["model_zoo"][cfg["basic"]["backbone"]]
        for k, fp in cfg["network"]["pretrained_weights"][name].items():
            if fp is not None and not os.path.isfile(fp):
                raise FileNotFoundError(
                    f"Checkpoint file not found: {k} - {fp}"
                )

    # build the model and determine the batch size before recording settings
    model = create_model(deepcopy(cfg))
    model.to(cfg["basic"]["device"])
    if cfg["basic"]["batch_size"] == 0:
        cfg["basic"]["batch_size"] = determine_batch_size(
            cfg["basic"]["device"], model
        )
        changelog["batch_size"] = "auto -> {}".format(cfg["basic"]["batch_size"])

    # record the task information
    output_dir, logfile = record_task_info(cfg, changelog)

    # log the stdout and stderr
    # Mirror writes to the console and log files.
    class TeeLogger(object):
        """Mirror writes to the console and log files."""

        def __init__(self, *files):
            """
            Store the output streams.
            Args:
            - files: Writable streams receiving the same output.
            """
            self.files = files
        def write(self, data):
            """Write and flush text to every stream."""
            for f in self.files:
                f.write(data)
                f.flush()
        def flush(self):
            """Flush every output stream."""
            for f in self.files:
                f.flush()
    fp_std = os.path.join(output_dir, "stdout.txt")
    fp_err = os.path.join(output_dir, "stderr.txt")
    sys.stdout = TeeLogger(sys.stdout, open(fp_std, "w"))
    sys.stderr = TeeLogger(sys.stderr, open(fp_err, "w"))
    
    # create the dataset
    train_data_loader, valid_data_loader = create_dataloader(cfg)
    if "metropolis_es" in cfg["dataset"]:
        model.refer = train_data_loader.dataset.extra_data["refer"].to(
            cfg["basic"]["device"]
        )

    # include warm-up in the runtime schedule, keeping configured epochs unchanged
    cfg_train = deepcopy(cfg)
    if cfg_train["scheduler"]["warm_up"]:
        cfg_train["basic"]["epochs"] += cfg_train["scheduler"]["warm_up_epochs"]

    # create the optimizer and scheduler
    optimizer = create_optimizer(model, cfg)
    scheduler = create_scheduler(optimizer, cfg_train, len(train_data_loader))

    # create the loss function
    loss_func = create_loss_function(cfg)
    
    # gradient scaler
    if cfg["basic"]["amp"]:
        scaler = torch.amp.grad_scaler.GradScaler("cuda")
    else:
        scaler = None

    # resume from checkpoint
    start_epoch = 0
    if cfg["basic"]["resume"]:
        ckpt = torch.load(cfg["basic"]["resume"], map_location = "cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        if cfg["basic"]["amp"]:
            scaler.load_state_dict(ckpt["scaler"])
    
    # start training
    warm_up_epochs = cfg_train["basic"]["epochs"] - cfg["basic"]["epochs"]
    start_time = datetime.datetime.now()
    best = {}
    for epoch in range(start_epoch, cfg_train["basic"]["epochs"]):
        mean_loss, lr = train_one_epoch(
            cfg_train, model, optimizer, train_data_loader, epoch,
            lr_scheduler = scheduler, scaler = scaler, 
            loss_func = loss_func
        )
        save_file = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
        }
        if cfg["basic"]["amp"]:
            save_file["scaler"] = scaler.state_dict()

        if (epoch %  cfg["basic"]["val_interval"] == 0 or 
            epoch == cfg_train["basic"]["epochs"] - 1):
            # validate the model every interval epochs
            metric_group = validate(cfg, model, valid_data_loader)
            for name, item in metric_group.items():
                print(name + ": ")
                for text in str(item).split('\n'):
                    print("- " + text)
            # metrics for the log file
            temp = {}
            info = f"[epoch: {epoch}] loss: {mean_loss:.4f} lr: {lr:.6f} "
            for _, item in metric_group.items():
                for text in str(item).split('\n'):
                    key, val = text.split(": ")
                    if key in cfg["evaluation"]["min"]:
                        temp[key] = float(val) * -1
                    if key in cfg["evaluation"]["max"]:
                        temp[key] = float(val)
                    for i in ["min", "max", "log"]:
                        if key in cfg["evaluation"].get(i, []):
                            info += f"{text} "
            info += f"\n"
            # write into the log file
            with open(os.path.join(output_dir, logfile), "a") as f:
                f.write(info)
        
            # save the best after warm-up
            fp_mdl = os.path.join(output_dir, "model_best.pth")
            if (epoch >= warm_up_epochs and
                (len(best) == 0 or all([temp[i] >= best[i] for i in best]))):
                torch.save(save_file, fp_mdl)
                best = temp
        
        if epoch < warm_up_epochs:
            continue

        # only save latest 5 training epoch weights
        train_epoch = epoch - warm_up_epochs + 1
        if train_epoch > 5:
            fp_old = os.path.join(output_dir, f"model_{train_epoch - 5}.pth")
            if os.path.exists(fp_old):
                os.remove(fp_old)
        fp_new = os.path.join(output_dir, f"model_{train_epoch}.pth")
        torch.save(save_file, fp_new)

    # record the total training time before archiving
    total_time = datetime.datetime.now() - start_time
    time_info = "training time {}".format(str(total_time))
    print(time_info)
    with open(os.path.join(output_dir, logfile), "a") as f:
        f.write(time_info + "\n")

    # keep only the best checkpoint after successful training
    if os.path.isfile(os.path.join(output_dir, "model_best.pth")):
        for filename in os.listdir(output_dir):
            if filename.endswith(".pth") and filename != "model_best.pth":
                checkpoint_path = os.path.join(output_dir, filename)
                if os.path.isfile(checkpoint_path):
                    os.remove(checkpoint_path)

    # archive
    latest_dir = os.path.join(os.path.split(output_dir)[0], "latest")
    if os.path.exists(latest_dir):
        shutil.rmtree(latest_dir)
    shutil.copytree(output_dir, latest_dir)


# ----------------------------------------------------------------------- #
# determine batch size based on free GPU memory and model parameters
def determine_batch_size(device, model) -> int:
    """
    Estimate a training batch size for a model already on the device.
    Args:
    - device (str or torch.device): Device used for training.
    - model (torch.nn.Module): Loaded training model.
    Returns:
    - int: Power-of-two batch size between 1 and 512, or 32 for CPU.
    """
    import torch

    if torch.device(device).type != "cuda":
        return 32

    device_memory, _ = torch.cuda.mem_get_info(device)
    params_memory = sum(p.numel() * p.element_size()
                        for p in model.parameters())
    # Reserve gradients and two Adam states for trainable parameters.
    states_memory = sum(p.numel() * p.element_size() * 3
                        for p in model.parameters() if p.requires_grad)
    # Use parameter bytes as a per-sample estimate and keep 20% free.
    sample_memory = max(params_memory, 1)
    batch_size = max(1, min(512, int((device_memory - states_memory) * 0.8
                                    / sample_memory)))
    return 2 ** (batch_size.bit_length() - 1)


# ----------------------------------------------------------------------- #
# merge configs
def merge_config(config, args):
    """
    Load task settings and apply command-line overrides.
    Args:
    - config (configparser.ConfigParser): Project configuration.
    - args (argparse.Namespace): Task name and overrides.
    Returns:
    - tuple[dict, dict]: Merged configuration and change log.
    """
    cfg_local = build_config(
        args.city, args.task,
        map_service = getattr(args, "map_service", None),
        map_feature = getattr(args, "map_feature", None),
        network = getattr(args, "network", None),
        backbone = getattr(args, "backbone", None)
    )
    # override the configuration with the arguments
    changelog = {}
    if getattr(args, "map_service", None) is not None:
        changelog["map_service"] = args.map_service
    if getattr(args, "map_feature", None) is not None:
        changelog["map_feature"] = args.map_feature
    for (k, v) in vars(args).items():
        if k not in ("city", "task", "network") and v is not None:
            for i in cfg_local:
                if k in cfg_local[i]:
                    changelog[k] = "{} -> {}".format(cfg_local[i][k], v)
                    cfg_local[i][k] = v
    # convert the configuration to a dictionary
    config = {s:dict(config.items(s)) for s in config.sections()}
    # update the configuration
    config["cfg_local"] = cfg_local
    config["args"] = vars(args)
    # return
    return config, changelog


# ----------------------------------------------------------------------- #
# recording task information
def record_task_info(cfg, changelog):
    """
    Create a versioned output folder and training log.
    Args:
    - cfg (dict): Task configuration with output settings.
    - changelog (dict): Configuration overrides to record.
    Returns:
    - tuple[str, str]: Output directory and log file name.
    """

    # time stamp
    time_stamp = datetime.datetime.now().strftime("%Y-%m-%d")
    # create the output directory
    current_version = 1
    while True: 
        output_dir = os.path.join(
            cfg["output"]["checkpoint_dir"], cfg["output"]["folder"], 
            time_stamp + " version-" + str(current_version)
        )
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            break
        else:
            current_version += 1
    
    # write the configuration file
    with open(os.path.join(output_dir, "local_configs.yaml"), "w",
              encoding = "utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys = False)
    
    # write the changed arguments into the header of log file
    logfile = "log.txt"
    # part 1: title
    part_1 = "=" * 75 + "\n"
    part_1 += "Training log for " + cfg["output"]["folder"] + "\n"
    part_1 += os.path.split(output_dir)[1] + "\n"
    part_1 += "=" * 75 + "\n\n"
    # part 2: configuration
    part_2 = "Changed arguments:\n"
    if len(changelog) == 0:
        part_2 += "- No changes made.\n"
    else:
        for (k, v) in changelog.items():
            part_2 += f"- {k}: {v}\n"
    part_2 += "\n"
    # part 3: header
    part_3 = "Training log:\n"
    with open(os.path.join(output_dir, logfile), "w") as f:
        f.write(part_1 + part_2 + part_3)
    
    # return the output directory and log file name
    return output_dir, logfile


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(argv = None):
    """
    Parse the training command-line options.
    Returns:
    - argparse.Namespace: Task name and configuration overrides.
    """
    # create the essential parser
    parser = argparse.ArgumentParser()
    # easy config modification
    parser.add_argument("--task", default = "ut", type = str,
                        help = "prediction task")
    parser.add_argument("--city", default = "Hong_Kong", type = str,
                        help = "city name")
    parser.add_argument("--map_service", default = "ESRI", type = str,
                        help = "satellite map service")
    parser.add_argument("--map_feature", default = "building", type = str,
                        help = "footprint map feature")
    parser.add_argument("--network", help = "network family for the model",
                        default = None, type = str)
    parser.add_argument("--backbone", help = "backbone for the model", 
                        default = None, type = str)
    parser.add_argument("--device", help = "device for training", 
                        default = "cuda:0", type = str)
    parser.add_argument("--batch_size", help = "batch size for single GPU (0 for auto)",
                        default = None, type = int)
    parser.add_argument("--epochs", help = "number of training epochs excluding warm-up",
                        default = None, type = int)
    parser.add_argument("--num_workers", help = "workers for dataloader", 
                        default = None, type = int)
    parser.add_argument("--lr", help = "initial learning rate", 
                        default = None, type = float)
    parser.add_argument("--momentum", help = "momentum",
                        default = None, type = float)
    parser.add_argument("--weight_decay", help = "weight decay", 
                        default = None, type = float)
    parser.add_argument("--val_interval", help = "validation interval", 
                        default = None, type = int)
    parser.add_argument("--print_freq", help = "print frequency", 
                        default = None, type = int)
    parser.add_argument("--resume", help = "resume from checkpoint", 
                        default = None, type = str)
    parser.add_argument("--pretrain_model", help = "pretrain model",
                        default = None, type = str)
    parser.add_argument("--pretrain_backbone", help = "pretrain backbone",
                        default = None, type = str)
    # parse the arguments and return
    args = parser.parse_args(argv)
    try:
        args.city, args.task = resolve_task(args.city, args.task)
    except ValueError as error:
        parser.error(str(error))
    return args


# ----------------------------------------------------------------------- #
# script entry point
if __name__ == "__main__":

    # load the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the arguments
    args = parse_option()

    # modify system path
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import deepvision
    from deepvision.operation import train_one_epoch, validate
    from deepvision.dataset import create_dataloader
    from deepvision.network import create_model
    from deepvision.optimize import create_optimizer
    from deepvision.schedule import create_scheduler
    from deepvision.loss import create_loss_function

    # main function
    train(config, args)
