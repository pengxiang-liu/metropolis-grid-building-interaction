# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script optimizes the grid operation with a seven-day rolling horizon.
"""

import os
import sys
import configparser
import argparse
import zlib
import multiprocessing as mp
import numpy as np

from tqdm import tqdm
from copy import deepcopy
from collections import Counter
from itertools import product
from zipfile import BadZipFile, ZipFile
from contextlib import contextmanager, suppress
from pickle import UnpicklingError
from datetime import datetime, timedelta
from parameter.supply import para_supply_side
from parameter.demand import para_demand_side
from parameter.uncertainty import define_uncertainty, read_uncertainty
from program.uc_baseline import create_uc_baseline_complex
from program.uc_flexible import create_uc_flexible_complex
from solution.pyomo_solver import solve_pyomo_model
from concurrent.futures import ProcessPoolExecutor, as_completed

# optimization lock directory
OPTIMIZATION_LOCK_DIR = ".optimization-locks"


# ----------------------------------------------------------------------- #
# retain the final progress display until the row is reused
class scenario_progress(tqdm):

    def close(self):
        if self.disable:
            return
        with self.get_lock():
            self.leave = False
            super().close()
            self.display()


# ----------------------------------------------------------------------- #
# optimize grid operation
def optimize_grid_operation(config, args):
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    with lock_optimization_output(fp_dir, "city", remove_on_exit = True):
        try:
            run_grid_optimization(config, args)
        finally:
            remove_scenario_locks(fp_dir)


# ----------------------------------------------------------------------- #
# schedule the rolling optimizations for one city
def run_grid_optimization(config, args):
    # get the arguments
    num_workers = args.num_workers
    sce_total = args.sce_total
    opr_bench = args.opr_bench
    vre_scale = args.vre_scale

    # define the uncertainty scenarios
    define_uncertainty(config, args)
    uncertain = {name: read_uncertainty(config, args, name)
                 for name in ["load", "wt", "pv"]}
    if not uncertain["wt"].columns.equals(uncertain["pv"].columns):
        raise ValueError("Wind and photovoltaic scenarios must match.")

    # run optimization
    # Rolling days depend on the previous snapshot; parallelize combinations.
    scenarios = [(1, 1)] if args.smoke else product(
        range(1, sce_total + 1), repeat = 2)
    combination = list(dict.fromkeys(product(scenarios, opr_bench, vre_scale)))
    if not combination:
        return

    fp_dir = os.path.join(config.get("path", "data"), args.city)
    remaining = Counter(scenario for scenario, _, _ in combination)

    def finish_combination(scenario):
        remaining[scenario] -= 1
        if remaining[scenario] == 0:
            remove_scenario_locks(fp_dir, scenario)

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = os.cpu_count() or 1
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(num_cpus - 1, 1), num_workers)
    max_workers = min(max_workers, len(combination), 8)
    
    # set up the multiprocessing context and lock for tqdm
    context = mp.get_context()
    lock = context.RLock()
    previous_lock = tqdm.get_lock()
    tqdm.set_lock(lock)
    rows = min(max_workers, len(combination))
    try:
        # Reserve a progress row for each active optimization combination.
        sys.stderr.write("\n" * rows + "\033[A" * rows)
        sys.stderr.flush()
        # Complete all typical combinations before the other scenarios.
        for typical in [True, False]:
            stage = [c for c in combination if (c[0] == (1, 1)) == typical]
            if not stage:
                continue
            if max_workers == 1:
                run_sequence_optimization(
                    config, args, stage, on_complete = finish_combination
                )
            else:
                run_parallel_optimization(
                    config, args, stage, max_workers, context, lock,
                    on_complete = finish_combination
                )
    finally:
        with lock:
            sys.stderr.write("\n" * rows)
            sys.stderr.flush()
        tqdm.set_lock(previous_lock)


# ----------------------------------------------------------------------- #
# run optimization combinations serially
def run_sequence_optimization(config, args, combination, *, on_complete = None):
    for scenario, bench, scale in combination:
        run_rolling_optimization(config, args, scenario, bench, scale)
        if on_complete is not None:
            on_complete(scenario)


# ----------------------------------------------------------------------- #
# run optimization combinations in parallel and reuse available rows
def run_parallel_optimization(config, args, combination, max_workers, 
                              context, lock, *, on_complete = None):
    rows = min(max_workers, len(combination))
    with ProcessPoolExecutor(
        max_workers = max_workers, mp_context = context,
        initializer = tqdm.set_lock, initargs = (lock,)
    ) as e:
        pending = iter(combination[rows:])
        f = {
            e.submit(run_rolling_optimization, config, args,
                     scenario, bench, scale, position): (scenario, position)
            for position, (scenario, bench, scale)
            in enumerate(combination[:rows])
        }
        while f:
            future = next(as_completed(f))
            scenario, position = f.pop(future)
            future.result()
            if on_complete is not None:
                on_complete(scenario)
            combination_next = next(pending, None)
            if combination_next is not None:
                scenario, bench, scale = combination_next
                f[e.submit(run_rolling_optimization, config, args,
                           scenario, bench, scale, position)] = (scenario, position)


# ----------------------------------------------------------------------- #
# run the rolling optimization for a given scenario, benchmark and VRE scale
def run_rolling_optimization(config, args, scenario, bench, scale, position = 0):

    # get the arguments
    city = args.city
    i, j = scenario
    if not (1 <= i <= args.sce_total and 1 <= j <= args.sce_total):
        raise ValueError("Scenario indices must be between 1 and sce_total.")
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "optimization", f"SCE_L{i}G{j}",
                          f"{bench}_vre{scale:02d}x")
    os.makedirs(fp_dmp, exist_ok = True)
    desc = f"{city} SCE_L{i}G{j} {bench}_vre{scale:02d}x"
    with lock_optimization_output(fp_dir, f"SCE_L{i}G{j}_{bench}_vre{scale:02d}x"):
        solve_rolling_days(config, args, scenario, bench, scale, fp_dmp, desc, position)


# ----------------------------------------------------------------------- #
# remove released lock files for one scenario or the whole city
def remove_scenario_locks(fp_dir, scenario = None):
    prefix = "SCE_L"
    if scenario is not None:
        i, j = scenario
        prefix = f"SCE_L{i}G{j}_"
    with os.scandir(os.path.join(fp_dir, OPTIMIZATION_LOCK_DIR)) as entries:
        names = [entry.name for entry in entries
                 if entry.name.startswith(prefix) and entry.name.endswith(".lock")
                 and entry.is_file(follow_symlinks = False)]
    for name in names:
        with suppress(TimeoutError), lock_optimization_output(
            fp_dir, name.removesuffix(".lock"), remove_on_exit = True
        ):
            pass


# ----------------------------------------------------------------------- #
# protect shared inputs and prevent two workers writing the same combination
@contextmanager
def lock_optimization_output(fp_dir, name, *, remove_on_exit = False):
    fp_lock = os.path.join(fp_dir, OPTIMIZATION_LOCK_DIR, name + ".lock")
    os.makedirs(os.path.dirname(fp_lock), exist_ok = True)
    windows = os.name == "nt"
    flags = os.O_RDWR | os.O_CREAT
    if windows and remove_on_exit:
        # Windows deletes the file once its last handle closes.
        flags |= os.O_TEMPORARY
    message = f"Optimization output is in use: {fp_lock}"

    while True:
        try:
            fd = os.open(fp_lock, flags, 0o666)
        except PermissionError as error:
            if not windows:
                raise
            raise TimeoutError(message) from error
        try:
            try:
                if windows:
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, PermissionError) as error:
                raise TimeoutError(message) from error

            if not windows:
                # Another process may have unlinked the file before we acquired it.
                try:
                    current = os.stat(fp_lock)
                except FileNotFoundError:
                    continue
                if not os.path.samestat(os.fstat(fd), current):
                    continue

            try:
                yield
            finally:
                if remove_on_exit and not windows:
                    with suppress(FileNotFoundError):
                        os.remove(fp_lock)
            return
        finally:
            os.close(fd)


# ----------------------------------------------------------------------- #
# restore the last snapshot in the continuous prefix of valid daily results
def read_rolling_prefix(fp_dmp):
    previous = 0
    snap = None
    fields = {"para.npy", "snap.npy", "opt.npy", "obj.npy", "var.npy", 
              "obj_window.npy"}
    for day in range(365):
        fp = os.path.join(fp_dmp, f"day_{day:03d}.npz")
        try:
            modified = os.stat(fp).st_mtime_ns
            if modified < previous:
                break
            with ZipFile(fp) as archive:
                if not fields.issubset(archive.namelist()):
                    raise BadZipFile("Incomplete daily result")
                bad = archive.testzip()
                if bad is not None:
                    raise BadZipFile(f"Bad checksum in {bad}")
                with archive.open("snap.npy") as f:
                    snap = np.lib.format.read_array(f, allow_pickle = True).item()
        except FileNotFoundError:
            break
        except (BadZipFile, EOFError, UnpicklingError, ValueError, zlib.error) as error:
            tqdm.write(f"Recomputing from {fp}: {error}", file = sys.stderr)
            break
        previous = modified
    else:
        day = 365
    if snap is not None and "s_vb" in snap:
        # restore the daily reset when resuming older snapshots
        snap["s_vb"] = np.zeros_like(snap["s_vb"])
    return day, snap


# ----------------------------------------------------------------------- #
# publish a daily archive after the compressed file is closed
def save_rolling_result(fp, res):
    fp_tmp = fp + ".tmp"
    try:
        with open(fp_tmp, "wb") as f:
            np.savez_compressed(f, **res)
        os.replace(fp_tmp, fp)
    finally:
        if os.path.exists(fp_tmp):
            os.remove(fp_tmp)


# ----------------------------------------------------------------------- #
# solve from the first unfinished day and carry its snapshot forward
def solve_rolling_days(config, args, scenario, bench, scale, fp_dmp, desc, position):
    start, snap = read_rolling_prefix(fp_dmp)
    days = range(start, 365)
    with scenario_progress(
            total = len(days), desc = desc, unit = "day",
            position = position, nrows = position + 2) as progress:
        if not days:
            progress.set_postfix_str("complete")
            return
        try:
            # Prepare annual data before localizing the rolling windows.
            parameter = {
                "demand": para_demand_side(config, args, scenario, bench, scale),
                "supply": para_supply_side(config, args, scenario, bench, scale),
            }
            models = {
                "baseline": create_uc_baseline_complex,
                "flexible": create_uc_flexible_complex,
            }
            for day in days:
                params = localize_parameter(parameter, day)
                if day == start:
                    cpx = models[bench](params, snap)
                cpx.update(params, snap)
                res = solve_pyomo_model(
                    config, args, cpx, log_dir = fp_dmp)
                res = execute_first_day(res)
                fp = os.path.join(fp_dmp, f"day_{day:03d}.npz")
                save_rolling_result(fp, res)
                snap = res["snap"]
                progress.update(1)
        except BaseException:
            progress.set_postfix_str("failed")
            raise
        else:
            progress.set_postfix_str("complete")


# ----------------------------------------------------------------------- #
# localize the parameter for a given day
def localize_parameter(parameter, day):
    if not 0 <= day < 365:
        raise ValueError("Rolling day must be between 0 and 364.")
    para = deepcopy(parameter)
    start = day * 24
    indices = (np.arange(168) + start) % 8760
    timing = [datetime(2025, 1, 1) + timedelta(hours = start)]
    timing.append(timing[0] + timedelta(hours = 168))
    for p in para.values():
        p.timing = timing.copy()
        p.n_hour = 168
        p.n_year_hour = min(168, 8760 - start)
        for key in list(p.__dict__):
            if key.startswith("timetable_"):
                df = getattr(p, key).iloc[indices].copy()
                df.index = [timing[0] + timedelta(hours = h)
                            for h in range(168)]
                setattr(p, key, df)
    return para


# ----------------------------------------------------------------------- #
# retain the executed day and update the operating snapshot
def execute_first_day(result):
    para = result["para"]
    n_hour = min(24, para["n_hour"])
    var = {k: v[:, :n_hour].copy() for k, v in result["var"].items()}
    snap = deepcopy(result["snap"])
    for h in range(n_hour):
        snap["duration_tg"] = np.where(
            var["x_tg"][:, h] == snap["x_tg"], snap["duration_tg"] + 1, 1
        )
        snap["x_tg"] = var["x_tg"][:, h].astype(int)
    snap["p_tg"] = var["p_tg"][:, -1].copy()
    snap["s_es"] = var["s_es"][:, -1].copy()
    if "s_vb" in var:
        # remove solver residuals at the executed day's reset boundary
        snap["s_vb"] = np.zeros_like(var["s_vb"][:, -1])
    snap["starts_tg"] += var["y_tg"].sum(axis = 1).round().astype(int)

    # calculate the executed objective in the same units as the model
    obj = 0
    for key, equipment, column in [
        ("p_tg", "tg", "cost_gen ($/MWh)"),
        ("y_tg", "tg", "cost_su ($)"),
        ("z_tg", "tg", "cost_sd ($)"),
    ]:
        cost = para[equipment][column].to_numpy(dtype = float)
        obj += np.sum(var[key] * cost[:, None])
    cost_import = para["ug"]["cost_import ($/MWh)"].to_numpy(dtype = float)
    cost_export = para["ug"]["cost_export ($/MWh)"].to_numpy(dtype = float)
    obj += np.sum(var["p_im"] * cost_import[:, None] -
                  var["p_ex"] * cost_export[:, None])
    # charge emissions from local generation and grid imports
    for key, equipment in [("p_tg", "tg"), ("p_im", "ug")]:
        ci = para[equipment]["carbon_intensity (tCO2/MWh)"].to_numpy(
            dtype = float
        )
        obj += para["carbon_price"] * np.sum(var[key] * ci[:, None])
    if "p_dr" in var:
        cost = para["ld"]["cost_dsm ($/MWh)"].to_numpy(dtype = float)
        obj += np.sum(var["p_dr"] * cost[:, None])
    obj -= var["p_wt"].sum() + var["p_pv"].sum()
    result["obj_window"] = result["obj"]
    result["obj"] = obj * 1e-6
    result["snap"], result["var"] = snap, var

    # saved parameters describe the executed first day of the rolling window
    execution_start = para["timing"][0]
    execution_end = execution_start + timedelta(hours = n_hour)
    para["n_hour"] = n_hour
    para["n_year_hour"] = min(n_hour, para["n_year_hour"])
    para["timing"] = [execution_start, execution_end]
    for key in list(para):
        if key.startswith("timetable_"):
            para[key] = para[key].iloc[:n_hour].copy()
    return result


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of parallel optimization combinations")
    parser.add_argument("--solver", type = str, default = "gurobi",
                        help = "AMPL solver name")
    parser.add_argument("--mip_gap", type = float, default = 0.005,
                        help = "relative MIP optimality gap")
    parser.add_argument("--time_limit", type = float, default = 600,
                        help = "solver time limit per window (seconds)")
    parser.add_argument("--tee", action = argparse.BooleanOptionalAction,
                        default = False, help = "print solver output")
    parser.add_argument("--smoke", action = argparse.BooleanOptionalAction,
                        default = False, help = "run only the L1G1 scenario")
    parser.add_argument("--sce_total", type = int, default = 4,
                        help = "scenarios per uncertainty source")
    parser.add_argument("--pen_basis", type = float, default = 0.2,
                        help = "VRE penetration level")
    parser.add_argument("--opr_bench", type = str, nargs = "+",
                        default = ["baseline", "flexible"],
                        help = "operation benchmarks")
    parser.add_argument("--vre_scale", type = int, nargs = "+",
                        default = [1, 2, 3, 4, 5, 6],
                        help = "WT/PV capacity multipliers")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "operating modes")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # main function
    optimize_grid_operation(config, args)
