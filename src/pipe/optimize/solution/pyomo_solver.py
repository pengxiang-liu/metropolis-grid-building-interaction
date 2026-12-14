# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script solves Pyomo mathematical programs and retrieves their results.
"""

import sys
import time
import shutil
import logging
import subprocess
import traceback
import numpy as np
import pyomo.environ as pyo

from amplpy import modules
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from pyomo.common.log import LoggingIntercept
from pyomo.opt import SolutionStatus
from pyomo.solvers.plugins.solvers.ASL import ASL
from .pyomo_wrapper import create_pyomo_model, update_pyomo_model


# ----------------------------------------------------------------------- #
# ASL reads solutions from .sol; preserve the two process output streams
class _SplitASL(ASL):

    def _execute_command(self, command):
        start = time.perf_counter()
        result = subprocess.run(
            command.cmd, env = command.env, cwd = command.get("cwd"),
            input = command.get("script"), text = True,
            stdout = sys.stdout, stderr = sys.stderr,
            timeout = self._timelimit,
        )
        self._last_solve_time = time.perf_counter() - start
        return result.returncode, ""


# ----------------------------------------------------------------------- #
# create an AMPL-compatible NL optimizer
def set_optimizer(args):
    """Create and configure an AMPL-compatible NL optimizer."""

    solver = args.solver
    if not np.isfinite(args.time_limit) or args.time_limit <= 0:
        raise ValueError("Time limit must be finite and positive.")
    try:
        executable = modules.find(solver)
    except FileNotFoundError:
        executable = shutil.which(solver)
    if executable is None:
        raise RuntimeError(
            f"AMPL driver '{solver}' is unavailable. "
            f"Install it with: python -m amplpy.modules install {solver}"
        )
    optimizer = (pyo.SolverFactory("asl", executable = executable)
                 if args.tee else _SplitASL(executable = executable))
    optimizer.options.update(
        {
            "solver": solver,
            "mipgap": args.mip_gap,
            "timelimit": args.time_limit,
            "threads": 8,  # SCIP may not respect this option
            "return_mipgap": 1,
            "bestbound": 1,
            "outlev": 1,
        }
    )
    if not optimizer.available(exception_flag = False):
        raise RuntimeError(
            f"AMPL-compatible solver '{solver}' is unavailable."
        )
    return optimizer


# ----------------------------------------------------------------------- #
# obtain the relative gap from solver suffixes or the best available bound
def get_optimality_gap(model, diag):
    """Return the relative optimality gap, or NaN if unavailable."""

    relmipgap = getattr(model, "relmipgap", None)
    if relmipgap is not None:
        for component in [model.obj, model]:
            try:
                gap = float(relmipgap.get(component))
            except (TypeError, ValueError):
                continue
            if np.isfinite(gap) and gap >= 0:
                return gap

    obj = pyo.value(model.obj, exception = False)
    if obj is None or not np.isfinite(obj):
        return np.nan
    bestbound = getattr(model, "bestbound", None)
    problem = getattr(diag, "problem", None)
    bounds = []
    if bestbound is not None:
        bounds.extend([bestbound.get(model.obj), bestbound.get(model)])
    bounds.extend(
        [
            getattr(problem, "lower_bound", None),
            getattr(diag.solver, "dual_bound", None),
        ]
    )
    for value in bounds:
        try:
            bound = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(bound):
            return max(0, obj - bound) / max(abs(obj), 1e-10)
    return np.nan


# ----------------------------------------------------------------------- #
# solve pyomo model
def solve_pyomo_model(config, args, cpx, log_dir):
    """Append stdout and stderr separately when tee is disabled."""

    if args.tee:
        return _solve_pyomo_model(args, cpx)

    start = cpx.para.timing[0]
    day = start.timetuple().tm_yday - 1
    i, j = cpx.para.scenario
    label = (f"{args.city} SCE_L{i}G{j} "
             f"{cpx.para.bench}_vre{cpx.para.scale:02d}x "
             f"day_{day:03d} ({start:%Y-%m-%d})")
    log_dir = Path(log_dir)
    with (
        (log_dir / "stdout.txt").open(
            "a", encoding = "utf-8", buffering = 1) as out,
        (log_dir / "stderr.txt").open(
            "a", encoding = "utf-8", buffering = 1) as err,
    ):
        print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] START {label}",
              file = out)
        formatter = logging.Formatter("%(levelname)s: %(message)s")
        with (redirect_stdout(out), redirect_stderr(err),
              LoggingIntercept(err, "pyomo", level = None,
                               formatter = formatter)):
            try:
                result = _solve_pyomo_model(args, cpx)
            except BaseException:
                print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] "
                      f"FAILED {label}", file = err)
                traceback.print_exc(file = err)
                raise
            else:
                print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] "
                      f"COMPLETE {label}", file = out)
                return result


# ----------------------------------------------------------------------- #
# solve and retrieve a model with its output destination already selected
def _solve_pyomo_model(args, cpx):

    if not hasattr(cpx, "_optimizer"):
        cpx._optimizer = set_optimizer(args)
    model = (update_pyomo_model(cpx._model, cpx)
             if hasattr(cpx, "_model") else create_pyomo_model(cpx))
    cpx._model = model
    for key in ["relmipgap", "bestbound"]:
        if not hasattr(model, key):
            setattr(model, key, pyo.Suffix(direction = pyo.Suffix.IMPORT))
        else:
            getattr(model, key).clear()
    optimizer = cpx._optimizer
    solver = args.solver

    # solve model
    diag = optimizer.solve(model, tee = args.tee, load_solutions = False)
    term = diag.solver.termination_condition
    code = getattr(diag.solver, "id", None)
    # ASL also creates a solution entry for "limit, no solution" codes
    invalid = (
        isinstance(code, (int, np.integer))
        and (100 <= code < 400 or code >= 450)
    )
    if len(diag.solution) == 0 or invalid:
        raise RuntimeError(
            f"{solver} returned no feasible solution: {term}"
        )
    if diag.solution[0].status in [
        SolutionStatus.error,
        SolutionStatus.infeasible,
        SolutionStatus.unbounded,
    ]:
        raise RuntimeError(
            f"{solver} returned no feasible solution: {term}"
        )
    try:
        model.solutions.load_from(diag)
    except Exception as error:
        raise RuntimeError(
            f"{solver} could not load a feasible solution: {term}"
        ) from error
    var = cpx.var
    sol = np.array([pyo.value(model.x[n], exception = False) 
                    for n in range(var.n_vars)], dtype = float)
    obj = pyo.value(model.obj, exception = False)
    if not np.isfinite(sol).all() or obj is None or not np.isfinite(obj):
        raise RuntimeError(
            f"{solver} returned an incomplete solution: {term}"
        )
    gap = get_optimality_gap(model, diag)
    optimal = np.isfinite(gap) and gap <= args.mip_gap
    result = {
        "para": deepcopy(cpx.para.__dict__),
        "snap": deepcopy(cpx.snap.__dict__),
        "opt": "optimal" if optimal else "feasible",
        "obj": obj,
        "var": {},
    }
    for k in var.binvar:
        result["var"][k] = sol[getattr(var, k)].round()
    for k in var.sdpvar:
        result["var"][k] = sol[getattr(var, k)]
    return result
