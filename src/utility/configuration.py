# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script generates a YAML file with the specified structure.
"""

import os
import configparser
import argparse
import yaml

def generate_yaml_dataset(config, args, tag):

    # get the arguments
    city = args.city
    # set the path
    fp_out = os.path.join(
        config.get("path", "src"), "module", "deepvision", "yaml", 
        "dataset", f"metropolis_{city.lower()}_{tag}.yaml"
    )
    
    # define the data structure
    if tag in ["cy", "ut", "ht"]:
        name = {
            "cy": "construction_year",
            "ut": "use_type",
            "ht": "height"
        }[tag]
        data = {
            "structure": {
                "source": {
                    "map_service": "ESRI"
                },
                "target": {
                    "image_dir": f"data/{city}/preparation/dataset/labeled/{name}/image_folder",
                    "label_dir": f"data/{city}/preparation/dataset/labeled/{name}"
                }
            },
            "transforms_train": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "random_resize": {
                    "size": 224,
                    "scale": [1.0, 1.5],
                    "interpolation": "bilinear"
                },
                "random_crop": {
                    "size": 224
                },
                "random_horizontal_flip": {
                    "p": 0.5
                },
                "normalize": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                }
            },
            "transforms_valid": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "resize": {
                    "size": 240,
                    "interpolation": "bilinear"
                },
                "center_crop": {
                    "size": 224
                },
                "normalize": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                }
            }
        }
    
    if tag in ["fp"]:
        data = {
            "structure": {
                "source": {
                    "map_feature": "building"
                },
                "target": {
                    "image_dir": f"data/{city}/preparation/imagery/footprint",
                    "label_dir": f"data/{city}/preparation/dataset/sampled"
                }
            },
            "transforms_train": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "resize": {
                    "size": 28,
                    "interpolation": "bilinear"
                }
            },
            "transforms_valid": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "resize": {
                    "size": 28,
                    "interpolation": "bilinear"
                }
            }
        }
    
    if tag in ["es"]:
        data = {
            "structure": {
                "source": {
                    "city": city,
                    "profile_ut": "misc/standardization/use_type.csv",
                    "profile_cy": "misc/standardization/construction_year.csv"
                },
                "target": {
                    "annot_dir": f"data/{city}/estimation/prediction/expertise/dataset",
                    "usage_dir": f"data/{city}/estimation/prediction/expertise/demand",
                    "refer_dir": f"data/{city}/estimation/prediction/expertise/expert",
                    "image_dir": f"data/{city}/preparation/imagery/satellite/ESRI",
                    "shape_dir": f"data/{city}/preparation/imagery/footprint/building"
                }
            },
            "transforms_train": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "resize": {
                    "size": 224,
                    "interpolation": "bilinear"
                },
                "normalize": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                }
            },
            "transforms_valid": {
                "cvt_to_tensor": {
                    "method": "to_tensor"
                },
                "resize": {
                    "size": 224,
                    "interpolation": "bilinear"
                },
                "normalize": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                }
            }
        }

    # write the data to a YAML file
    with open(fp_out, "w", encoding = "utf-8") as f:
        yaml.dump(data, f, sort_keys = False)


# ----------------------------------------------------------------------- #
# generate the YAML file for task-specific settings
def generate_yaml_task(config, args, net, tag):

    # get the arguments
    city = args.city
    # set the path
    fp_out = os.path.join(
        config.get("path", "src"), "module", "deepvision", "yaml", 
        "task", f"{net}-metropolis_{city.lower()}_{tag}.yaml"
    )

    # define the data structure
    if net == "resnet" and tag in ["cy", "ut"]:
        data = {
            "meta": {
                "network": f"../network/{net}.yaml",
                "dataset": {
                    f"metropolis_{tag}": f"../dataset/metropolis_{city.lower()}_{tag}.yaml"
                }
            },
            "basic": {
                "task": "classification",
                "backbone": "resnet50",
                "device": "cuda",
                "num_classes": 8 if tag == "cy" else 10,
                "batch_size": 32,
                "epochs": 101,
                "num_workers": 0,
                "val_interval": 5,
                "seed": 0,
                "amp": False,
                "use_auxiliary": False,
                "resume": False,
                "pretrain_backbone": True,
                "pretrain_model": False
            },
            "optimizer": {
                "name": "AdamW",
                "lr": 0.005,
                "momentum": 0.9,
                "weight_decay": 0.0001
            },
            "scheduler": {
                "name": "cosine_annealing",
                "warm_up": True,
                "warm_up_epochs": 1,
                "warm_up_factor": 0.001
            },
            "loss": {
                "criterion": ["cross_entropy_loss"]
            },
            "metric": {
                "top_k_accuracy": {
                    "num_classes": 8 if tag == "cy" else 10,
                    "k": 1
                }
            },
            "log": {
                "print_freq": 1
            },
            "evaluation": {
                "min": [],
                "max": ["top-1 accuracy"]
            },
            "output": {
                "checkpoint_dir": f"data/{city}/annotation/checkpoints",
                "folder": f"{net}-metropolis_{city.lower()}_{tag}"
            }
        }
    
    if net == "resnet" and tag in ["ht"]:
        data = {
            "meta": {
                "network": f"../network/{net}.yaml",
                "dataset": {
                    "metropolis_ht": f"../dataset/metropolis_{city.lower()}_ht.yaml"
                }
            },
            "basic": {
                "task": "regression",
                "backbone": "resnet50",
                "device": "cuda",
                "num_classes": 1,
                "batch_size": 32,
                "epochs": 101,
                "num_workers": 0,
                "val_interval": 5,
                "seed": 0,
                "amp": False,
                "use_auxiliary": False,
                "resume": False,
                "pretrain_backbone": True,
                "pretrain_model": False
            },
            "optimizer": {
                "name": "AdamW",
                "lr": 0.005,
                "momentum": 0.9,
                "weight_decay": 0.0001
            },
            "scheduler": {
                "name": "cosine_annealing",
                "warm_up": True,
                "warm_up_epochs": 1,
                "warm_up_factor": 0.001
            },
            "loss": {
                "criterion": ["mse_loss"]
            },
            "metric": {
                "mean_absolute_error": {
                    "mode": "regression"
                }
            },
            "log": {
                "print_freq": 1
            },
            "evaluation": {
                "min": ["MAE"],
                "max": []
            },
            "output": {
                "checkpoint_dir": f"data/{city}/annotation/checkpoints",
                "folder": f"{net}-metropolis_{city.lower()}_{tag}"
            }
        }
    
    if net == "vae" and tag in ["fp"]:
        data = {
            "meta": {
                "network": f"../network/{net}.yaml",
                "dataset": {
                    f"metropolis_{tag}": f"../dataset/metropolis_{city.lower()}_{tag}.yaml"
                }
            },
            "basic": {
                "task": "regression",
                "backbone": "vanilla_vae",
                "device": "cuda",
                "latent_dims": 5,
                "batch_size": 512,
                "epochs": 101,
                "num_workers": 0,
                "val_interval": 5,
                "seed": 0,
                "amp": False,
                "use_auxiliary": False,
                "resume": False,
                "pretrain_backbone": False,
                "pretrain_model": False
            },
            "optimizer": {
                "name": "AdamW",
                "lr": 0.005,
                "momentum": 0.9,
                "weight_decay": 0.0001
            },
            "scheduler": {
                "name": "cosine_annealing",
                "warm_up": True,
                "warm_up_epochs": 1,
                "warm_up_factor": 0.001
            },
            "loss": {
                "criterion": ["recon_loss"]
            },
            "metric": {
                "mean_squared_error": {
                    "mode": "regression"
                }
            },
            "log": {
                "print_freq": 1
            },
            "evaluation": {
                "min": ["MSE"],
                "max": []
            },
            "output": {
                "checkpoint_dir": f"data/{city}/annotation/checkpoints",
                "folder": f"{net}-metropolis_{city.lower()}_{tag}"
            }
        }
    
    if net == "mubex" and tag in ["es"]:
        data = {
            "meta": {
                "network": f"../network/{net}.yaml",
                "dataset": {
                    f"metropolis_{tag}": f"../dataset/metropolis_{city.lower()}_{tag}.yaml"
                }
            },
            "basic": {
                "task": "regression",
                "backbone": "resnet",
                "device": "cuda",
                "num_classes": 10,
                "batch_size": 32,
                "epochs": 101,
                "num_workers": 0,
                "val_interval": 5,
                "seed": 0,
                "amp": False,
                "use_auxiliary": False,
                "resume": False,
                "pretrain_backbone": True,
                "pretrain_model": False
            },
            "freeze": {
                "backbone_ut": True,
                "backbone_cy": True,
                "backbone_ht": True
            },
            "optimizer": {
                "name": "AdamW",
                "lr": 0.001,
                "momentum": 0.9,
                "weight_decay": 0.0001
            },
            "scheduler": {
                "name": "cosine_annealing",
                "warm_up": True,
                "warm_up_epochs": 1,
                "warm_up_factor": 0.001
            },
            "loss": {
                "criterion": ["mubex_loss"]
            },
            "metric": {
                "combo_metric": {
                    "ut": {
                        "top_k_accuracy": {
                            "num_classes": 10
                        }
                    },
                    "cy": {
                        "top_k_accuracy": {
                            "num_classes": 8
                        }
                    },
                    "ht": {
                        "mean_absolute_error": {
                            "mode": "regression"
                        }
                    },
                    "es": {
                        "mean_absolute_error": {
                            "mode": "regression"
                        }
                    }
                }
            },
            "log": {
                "print_freq": 1
            },
            "evaluation": {
                "min": ["[ht] MAE", "[es] MAE"],
                "max": ["[ut] top-1 accuracy", "[cy] top-1 accuracy"]
            },
            "output": {
                "checkpoint_dir": f"data/{city}/estimation/prediction/checkpoints",
                "folder": f"{net}-metropolis_{city.lower()}_{tag}"
            }
        }
    
    # write the data to a YAML file
    with open(fp_out, "w", encoding = "utf-8") as f:
        yaml.dump(data, f, sort_keys = False)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    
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
    args = parse_option(config)

    # generate dataset-specific YAML files
    generate_yaml_dataset(config, args, "cy")
    generate_yaml_dataset(config, args, "ut")
    generate_yaml_dataset(config, args, "ht")
    generate_yaml_dataset(config, args, "fp")
    generate_yaml_dataset(config, args, "es")

    # generate task-specific YAML files
    generate_yaml_task(config, args, "resnet", "cy")
    generate_yaml_task(config, args, "resnet", "ut")
    generate_yaml_task(config, args, "resnet", "ht")
    generate_yaml_task(config, args, "vae", "fp")
    generate_yaml_task(config, args, "mubex", "es")