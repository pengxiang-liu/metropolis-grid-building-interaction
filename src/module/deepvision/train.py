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
import torch
import datetime


# ----------------------------------------------------------------------- #
# main function
def train(config, args):

    # refactor configuration
    config, changelog = merge_config(config, args)
    # convert local config as a structure
    cfg = config["cfg_local"]

    # record the task information
    output_dir, logfile = record_task_info(cfg, changelog)

    # log the stdout and stderr
    class TeeLogger(object):
        def __init__(self, *files):
            self.files = files
        def write(self, data):
            for f in self.files:
                f.write(data)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
    fp_std = os.path.join(output_dir, "stdout.txt")
    fp_err = os.path.join(output_dir, "stderr.txt")
    sys.stdout = TeeLogger(sys.stdout, open(fp_std, "w"))
    sys.stderr = TeeLogger(sys.stderr, open(fp_err, "w"))
    
    # create the dataset
    train_data_loader, valid_data_loader = create_dataloader(cfg)

    # build the model
    model = create_model(cfg)
    model.to(cfg["basic"]["device"])

    # create the optimizer and scheduler
    optimizer = create_optimizer(model, cfg)
    scheduler = create_scheduler(optimizer, cfg, len(train_data_loader))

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
    start_time = datetime.datetime.now()
    best = {}
    for epoch in range(start_epoch, cfg["basic"]["epochs"]):
        mean_loss, lr = train_one_epoch(
            cfg, model, optimizer, train_data_loader, epoch,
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
            epoch == cfg["basic"]["epochs"] - 1):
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
                        info += f"{text} "
                        temp[key] = float(val) * -1
                    if key in cfg["evaluation"]["max"]:
                        info += f"{text} "
                        temp[key] = float(val)
            info += f"\n"
            # write into the log file
            with open(os.path.join(output_dir, logfile), "a") as f:
                f.write(info)
        
            # save the best
            fp_mdl = os.path.join(output_dir, "model_best.pth")
            if len(best) == 0 or all([temp[i] >= best[i] for i in best]):
                torch.save(save_file, fp_mdl)
                best = temp
        
        # only save latest 5 epoch weights
        fp_old = os.path.join(output_dir, f"model_{epoch - 5}.pth")
        fp_new = os.path.join(output_dir, f"model_{epoch}.pth")
        if os.path.exists(fp_old):
            os.remove(fp_old)
        torch.save(save_file, fp_new)

    # archive
    latest_dir = os.path.join(os.path.split(output_dir)[0], "latest")
    if os.path.exists(latest_dir):
        shutil.rmtree(latest_dir)
    shutil.copytree(output_dir, latest_dir)

    # calculate the total time
    total_time = datetime.datetime.now() - start_time
    print("training time {}".format(str(total_time)))


# ----------------------------------------------------------------------- #
# merge configs
def merge_config(config, args):
    # set the path
    fp_dir = os.path.join(os.path.dirname(__file__), "yaml", "task")
    fp_cfg = os.path.join(fp_dir, args.cfg + ".yaml")
    # get the local configuration for training task
    cfg_local = yaml.safe_load(open(fp_cfg, "r"))
    # load the meta configuration
    for i in cfg_local["meta"]:
        cfg_local[i] = {}
        if isinstance(cfg_local["meta"][i], dict):
            for j in cfg_local["meta"][i]:
                cfg_local[i][j] = {}
                fp = os.path.join(fp_dir, cfg_local["meta"][i][j])
                meta = yaml.safe_load(open(fp, "r"))
                for (k, v) in meta.items():
                    cfg_local[i][j][k] = v
        if isinstance(cfg_local["meta"][i], str):
            fp = os.path.join(fp_dir, cfg_local["meta"][i])
            meta = yaml.safe_load(open(fp, "r"))
            for (k, v) in meta.items():
                cfg_local[i][k] = v
    cfg_local.pop("meta")
    # override the configuration with the arguments
    changelog = {}
    for (k, v) in vars(args).items():
        if k != "cfg" and v is not None:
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
    with open(os.path.join(output_dir, "local_configs.yaml"), "w") as f:
        yaml.dump(cfg, f)
    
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
def parse_option():
    # create the essential parser
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", help = "path to config file", 
                        default = "mubex-metropolis_hong_kong_es",
                        type = str)
    # easy config modification
    parser.add_argument("--backbone", help = "backbone for the model", 
                        default = None, type = str)
    parser.add_argument("--device", help = "device for training", 
                        default = "cuda:0", type = str)
    parser.add_argument("--batch_size", help = "batch size for single GPU", 
                        default = None, type = int)
    parser.add_argument("--epochs", help = "number of training epochs",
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
    parser.add_argument("--seed", help = "random seed",
                        default = None, type = int)
    parser.add_argument("--resume", help = "resume from checkpoint", 
                        default = None, type = str)
    parser.add_argument("--pretrain_model", help = "pretrain model",
                        default = None, type = str)
    parser.add_argument("--pretrain_backbone", help = "pretrain backbone",
                        default = None, type = str)
    # parse the arguments and return
    args = parser.parse_args()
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