# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Create workflow YAML files and execute them through the external CEA4 CLI.
"""

import os
import math
import subprocess
import yaml

from .check import get_command, get_environment, get_python_command, check_executable


# ----------------------------------------------------------------------- #
# run a workflow
def run_workflow(
    executable, fp_yml, env = None, correct_losses = True, max_loss_ratio = 0.2,
    export_thermal = False
):
    """Run a CEA4 workflow and return the successful CompletedProcess.
    Overwrite stdout.txt and stderr.txt beside the YAML; failures raise
    RuntimeError with the stderr log path.

    Args:
    - executable (str, os.PathLike or list): CEA4 executable path/name or
      command-prefix list.
    - fp_yml (str or os.PathLike): Existing workflow YAML file.
    - env (dict or None): Subprocess environment; None copies os.environ.
    - correct_losses (bool): Apply the runtime heating/cooling loss hook;
      defaults to True.
    - max_loss_ratio (float): Finite positive emission/control loss/load limit;
      defaults to 0.2. Does not limit distribution losses.
    - export_thermal (bool): Export RC parameters and hourly heat balances;
      defaults to False. Demand must run with multiprocessing disabled.
    """
    fp_yml = os.path.abspath(fp_yml)
    if not os.path.isfile(fp_yml):
        raise FileNotFoundError(fp_yml)
    if not math.isfinite(max_loss_ratio) or max_loss_ratio <= 0:
        raise ValueError("max_loss_ratio must be finite and positive.")
    cmd = get_command(executable)
    env = get_environment(env)
    check_executable(cmd, env = env)
    if correct_losses or export_thermal:
        cmd = get_python_command(cmd, env = env)
        cmd.append(os.path.join(os.path.dirname(__file__), "runner.py"))
        env["CEAFORGE_CORRECT_LOSSES"] = "1" if correct_losses else "0"
        env["CEAFORGE_EXPORT_THERMAL"] = "1" if export_thermal else "0"
        env["CEAFORGE_MAX_LOSS_RATIO"] = str(max_loss_ratio)
    cmd.extend(["workflow", "--workflow", fp_yml])
    fp_out = os.path.join(os.path.dirname(fp_yml), "stdout.txt")
    fp_err = os.path.join(os.path.dirname(fp_yml), "stderr.txt")
    with (
        open(fp_out, "w", encoding = "utf-8") as stdout,
        open(fp_err, "w", encoding = "utf-8") as stderr
    ):
        result = subprocess.run(
            cmd, stdout = stdout, stderr = stderr, env = env
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"CEA workflow failed (exit code {result.returncode}): "
            f"{fp_yml}; see {fp_err}"
        )
    return result


# ----------------------------------------------------------------------- #
# set a workflow
def set_workflow(workflow, fp_yml):
    """Write ordered workflow steps to YAML and return its absolute path.
    Create parent directories and overwrite an existing file.

    Args:
    - workflow (list[dict]): Ordered CEA configuration and script steps.
    - fp_yml (str or os.PathLike): Destination workflow YAML path.
    """
    fp_yml = os.path.abspath(fp_yml)
    os.makedirs(os.path.dirname(fp_yml), exist_ok = True)
    with open(fp_yml, "w", encoding = "utf-8") as f:
        # ASCII escapes also work with CEA's legacy text encodings.
        yaml.safe_dump(workflow, f, sort_keys = False, width = 1000)
    return fp_yml
