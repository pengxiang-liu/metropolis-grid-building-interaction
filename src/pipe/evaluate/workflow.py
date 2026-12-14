# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script validates the accuracy for the project.
"""

import os
import configparser
import argparse
import subprocess


# ----------------------------------------------------------------------- #
# main function
def evaluate_performance(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "evaluation")
    # check if the evaluation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Evaluation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # run the evaluation pipeline
    evaluate_accuracy(config, args)
    evaluate_attribute(config, args)
    evaluate_envelope(config, args)
    evaluate_comfort(config, args)
    evaluate_ablation(config, args)


# ----------------------------------------------------------------------- #
# evaluate the accuracy
def evaluate_accuracy(config, args, out = "accuracy"):
    print("=" * 80, f"\nEvaluating {out} ...")
    city = args.city
    if city in ["Beijing", "Paris", "Shanghai", "Tokyo", "Toronto"]:
        print(f"{city} is not supported for evaluation yet.")
        return
    script = f"eval_acc_{city.lower()}"
    interp = "venv" if city == "Hong_Kong" else "qgis"
    print(f"Step [1/1]: {script} ...")
    run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# evaluate the attribute
def evaluate_attribute(config, args, out = "attribute"):
    print("=" * 80, f"\nEvaluating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "eval_attribute": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/attribute/{script}.py", interp,
            prototype = args.prototype)


# ----------------------------------------------------------------------- #
# evaluate the envelope
def evaluate_envelope(config, args, out = "envelope"):
    print("=" * 80, f"\nEvaluating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "eval_envelope": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/envelope/{script}.py", interp,
            prototype = args.prototype)


# ----------------------------------------------------------------------- #
# evaluate comfort-related HVAC configurations and efficiencies
def evaluate_comfort(config, args, out = "comfort"):
    print("=" * 80, f"\nEvaluating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "eval_comfort": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/comfort/{script}.py", interp,
            prototype = args.prototype)


# ----------------------------------------------------------------------- #
# evaluate ablation study
def evaluate_ablation(config, args, out = "ablation"):
    print("=" * 80, f"\nEvaluating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "eval_ablation": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/ablation/{script}.py", interp)


# ----------------------------------------------------------------------- #
# run script with the specified interpreter and arguments
def run(config, args, script, interp, **kwargs):
    # get the path of the current script
    fp = os.path.dirname(os.path.abspath(__file__))
    # match the interpreter
    assert interp in config.options("exec"), f"'{interp}' not found!"
    interpreter = config.get("exec", interp)
    # construct the command
    cmd =  [interpreter, os.path.join(fp, *script.split('/'))]
    cmd += ['--city', args.city]
    for key, value in kwargs.items():
        if isinstance(value, str):
            cmd += ['--{}'.format(key), value]
        elif isinstance(value, bool):
            cmd += ['--{}'.format(key)] if value else []
        elif isinstance(value, (int, float)):
            cmd += ['--{}'.format(key), str(value)]
        else:
            raise ValueError("Invalid value: {}".format(value))
    # run the command
    subprocess.run(cmd)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")
    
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # main function
    evaluate_performance(config, args)
