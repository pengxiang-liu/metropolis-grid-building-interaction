# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Description:
    This script defines the unit commitment (UC) optimization model for the 
    evaluation of grid operation strategies.

Matrix Formulation:
    min   c * x + x' * d * x
    s.t.  A * x == e,
          B * x <= f,
          x' * Q * x + g * x <= h,
          lb <= x <= ub,
          x_i is binary, for all (i) in Int
"""

import numpy as np

from copy import deepcopy


# ----------------------------------------------------------------------- #
# create the baseline model for unit commitment
class create_uc_baseline_complex(object):

    def __init__(self, parameter, snap = None):

        self.para = define_parameter(parameter)
        self.snap = define_state_snapshot(self.para, snap)
        self.var  = define_variable_index(self.para, self.snap)
        self.mat  = define_coefficient_matrix(self.para, self.var, self.snap)

    def update(self, parameter, snap) -> None:
        """Update a rolling window with unchanged equipment and costs."""
        para = define_parameter(parameter)
        keys = ["n_hour", "n_tg", "n_wt", "n_pv", "n_ug", "n_es", "n_ld"]
        for key in keys:
            if getattr(para, key) != getattr(self.para, key):
                raise ValueError(
                    f"Cannot reuse the UC model when {key} changes."
                )
        snap = define_state_snapshot(para, snap)
        self.mat.initialize_rolling_update(self.para, self.var)
        self.var.update_rolling_bounds(para, snap)
        self.mat.update_rolling_coefficients(para, self.var, snap)
        self.para, self.snap = para, snap


# ----------------------------------------------------------------------- #
# define the parameters
class define_parameter(object):
    # initialization
    def __init__(self, parameter):
        # extract parameters
        for p in ["supply", "demand"]:
            for k, v in parameter[p].__dict__.items():
                setattr(self, k, v)


# ----------------------------------------------------------------------- #
# define the state snapshot at the start of a rolling window
class define_state_snapshot(object):

    def __init__(self, para, snap = None):
        if snap is not None:
            self.__dict__.update(deepcopy(snap))
            return
        self.x_tg = np.zeros(para.n_tg, dtype = int)
        self.p_tg = np.zeros(para.n_tg)
        self.duration_tg = para.tg["min_dt (h)"].to_numpy(dtype = int, copy = True)
        self.starts_tg = np.zeros(para.n_tg, dtype = int)
        self.s_es = (para.es["initial_soc (p.u.)"] *
                     para.es["capacity (MWh)"]).to_numpy(dtype = float)
        if hasattr(para, "n_vb"):
            self.s_vb = np.zeros(para.n_vb)


# ----------------------------------------------------------------------- #
# define the indices of variables
class define_variable_index(object):
    # initialization
    def __init__(self, para, snap):
        # create variable dictionary (shape)
        # 1) binary variables
        self.binvar = {
            "x_tg": [para.n_tg, para.n_hour],  # on/off status of generators
            "y_tg": [para.n_tg, para.n_hour],  # start-up of generators
            "z_tg": [para.n_tg, para.n_hour],  # shut-down of generators
            "x_ug": [int(para.n_ug > 0), para.n_hour],  # shared import direction
        }
        # 2) continuous variables
        self.sdpvar = {
            "p_tg": [para.n_tg, para.n_hour],  # power of thermal generators (MW)
            "p_wt": [para.n_wt, para.n_hour],  # power of wind turbine (MW)
            "p_pv": [para.n_pv, para.n_hour],  # power of photovoltaic (MW)
            "p_im": [para.n_ug, para.n_hour],  # utility grid imports (MW)
            "p_ex": [para.n_ug, para.n_hour],  # utility grid exports (MW)
            "p_es": [para.n_es, para.n_hour],  # power of energy storage (MW)
            "p_ld": [para.n_ld, para.n_hour],  # load demand (MW)
            "s_es": [para.n_es, para.n_hour],  # status of energy storage (MWh)
        }
        # set variable information
        self.set_var_indices()
        self.set_var_types()
        self.set_var_bounds(para, snap)
    
    # set variable indices
    def set_var_indices(self):
        variables = dict(self.binvar, **self.sdpvar)
        n_vars = 0
        for key, val in variables.items():
            indices = np.arange(np.prod(val)).reshape(val) + n_vars
            n_vars += np.prod(val)
            setattr(self, key, indices)
        self.n_vars = n_vars
    
    # set variable types
    def set_var_types(self):
        n_bin_var = sum([np.prod(i) for i in self.binvar.values()])
        n_sdp_var = sum([np.prod(i) for i in self.sdpvar.values()])
        self.type = ["B"] * n_bin_var + ["C"] * n_sdp_var
    
    # set variable bounds
    def set_var_bounds(self, para, snap):
        # initialize the bounds
        self.lb = np.ones(self.n_vars) * -para.big_M
        self.ub = np.ones(self.n_vars) *  para.big_M
        # update the bounds
        for h in range(para.n_hour):
            self.update_time_dependent_bounds(para, h)
        self.update_storage_bounds(para)
        self.update_time_invariant_bounds(para, snap)

    # update only bounds that change between rolling windows
    def update_rolling_bounds(self, para, snap):
        # release the previous window's minimum up/down time locks
        self.lb[self.x_tg], self.ub[self.x_tg] = 0, 1
        demand = para.timetable_ld["typical"].to_numpy(dtype = float).T
        self.lb[self.p_ld] = demand
        self.ub[self.p_ld] = demand
        self.update_storage_bounds(para)
        self.update_time_invariant_bounds(para, snap)

    # release old terminal locks before restoring 50% SOC at current boundaries
    def update_storage_bounds(self, para):
        capacity = para.es["capacity (MWh)"].to_numpy(dtype = float)[:, None]
        self.lb[self.s_es] = 0
        self.ub[self.s_es] = capacity
        hours = [para.n_hour - 1]
        if 0 < para.n_year_hour <= para.n_hour:
            hours.append(para.n_year_hour - 1)
        indices = self.s_es[:, hours]
        self.lb[indices] = 0.5 * capacity
        self.ub[indices] = 0.5 * capacity
    
    # update the bounds for time-invariant variables
    def update_time_invariant_bounds(self, para, snap):
        # finish the minimum up/down time inherited from the previous day
        for n in range(para.n_tg):
            status = int(snap.x_tg[n])
            column = "min_ut (h)" if status else "min_dt (h)"
            remaining = max(0, int(para.tg.iloc[n][column]) -
                            int(snap.duration_tg[n]))
            indices = self.x_tg[n, :remaining]
            self.lb[indices], self.ub[indices] = status, status
    
    # update the bounds for time-dependent variables
    def update_time_dependent_bounds(self, para, h):
        for key in ["x_tg", "y_tg", "z_tg", "x_ug"]:
            indices = getattr(self, key)[:, h]
            self.lb[indices], self.ub[indices] = 0, 1
        for n in range(para.n_tg):
            df = para.tg.iloc[n]
            self.lb[self.p_tg[n, h]] = 0
            self.ub[self.p_tg[n, h]] = df["capacity (MW)"]
        for n in range(para.n_wt):
            df = para.wt.iloc[n]
            self.lb[self.p_wt[n, h]] = 0
            self.ub[self.p_wt[n, h]] = df["capacity (MW)"]
        for n in range(para.n_pv):
            df = para.pv.iloc[n]
            self.lb[self.p_pv[n, h]] = 0
            self.ub[self.p_pv[n, h]] = df["capacity (MW)"]
        for n in range(para.n_ug):
            df = para.ug.iloc[n]
            self.lb[self.p_im[n, h]] = 0
            self.ub[self.p_im[n, h]] = df["capacity (MW)"]
        for n in range(para.n_ug):
            df = para.ug.iloc[n]
            self.lb[self.p_ex[n, h]] = 0
            self.ub[self.p_ex[n, h]] = 0  # disable exports
        for n in range(para.n_es):
            df = para.es.iloc[n]
            self.lb[self.p_es[n, h]] = df["power (MW)"] * -1
            self.ub[self.p_es[n, h]] = df["power (MW)"] *  1
        for n in range(para.n_ld):
            df = para.timetable_ld
            self.lb[self.p_ld[n, h]] = df["typical"].iloc[h, n]
            self.ub[self.p_ld[n, h]] = df["typical"].iloc[h, n]


# ----------------------------------------------------------------------- #
# define the coefficients of the model
class define_coefficient_matrix(object):
    # initialization
    def __init__(self, para, var, snap):
        # initialize matrices
        names = "c, d, A, e, B, f, Q, g, h, lb, ub".split(", ")
        mat = {i: [] for i in names}
        mat["lb"], mat["ub"] = var.lb, var.ub
        # set model coefficients
        # 1) objective
        for h in range(para.n_hour):
            mat = self.add_objective(para, var, mat, h)
        # 2) constraints
        mat = self.add_on_off_frequency_constr(para, var, mat, snap)
        self._n_startup_rows = len(mat["B"])
        for h in range(para.n_hour):
            mat = self.add_power_balance_constr(para, var, mat, h)
            mat = self.add_utility_grid_constr(para, var, mat, h)
            mat = self.add_up_down_operation_constr(para, var, mat, h, snap)
            mat = self.add_up_down_time_constr(para, var, mat, h)
            mat = self.add_ramping_rate_constr(para, var, mat, h, snap)
            mat = self.add_installed_capacity_constr(para, var, mat, h)
            mat = self.add_renewable_energy_constr(para, var, mat, h)
            mat = self.add_energy_storage_constr(para, var, mat, h, snap)
        # formatting
        for i in names:
            setattr(self, i, mat[i])

    # locate dynamic rows once, without changing the original model construction
    def initialize_rolling_update(self, para, var):
        if hasattr(self, "_rolling_rows"):
            return
        equalities = {tuple(row["ind"]): n for n, row in enumerate(self.A)}
        # inequality positions stay relative to the variable-sized startup prefix
        singletons = {
            (row["ind"][0], row["val"][0]): n - self._n_startup_rows
            for n, row in enumerate(self.B) if len(row["ind"]) == 1
        }
        renewables = np.concatenate([var.p_wt, var.p_pv], axis = 0).T
        self._rolling_rows = {
            "initial_x": (
                "e",
                [equalities[(var.x_tg[n, 0], var.y_tg[n, 0], var.z_tg[n, 0])]
                 for n in range(para.n_tg)],
            ),
            "initial_storage": (
                "e",
                [equalities[(var.s_es[n, 0], var.p_es[n, 0])]
                 for n in range(para.n_es)],
            ),
            "initial_ramp": (
                "f",
                [singletons[(var.p_tg[n, 0], sign)]
                 for n in range(para.n_tg) for sign in [1, -1]],
            ),
            "renewable": (
                "f",
                [singletons[(n, 1)] 
                 for n in renewables.ravel()],
            ),
        }

    # update only coefficients that change between rolling windows
    def update_rolling_coefficients(self, para, var, snap):
        self.update_startup_budget(para, var, snap)
        self.update_initial_conditions(para, snap)
        self.update_renewable_limits(para)

    # apply a named group of right-hand sides using the cached row positions
    def set_rolling_rhs(self, name, values):
        key, rows = self._rolling_rows[name]
        rhs = getattr(self, key)
        offset = self._n_startup_rows if key == "f" else 0
        for row, value in zip(rows, np.asarray(values).ravel().tolist()):
            rhs[offset + row] = value

    # update daily budgets while retaining the cached supply-side rows
    def update_startup_budget(self, para, var, snap):
        startup = self.add_on_off_frequency_constr(
            para, var, {"B": [], "f": []}, snap
        )
        self.B[:self._n_startup_rows] = startup["B"]
        self.f[:self._n_startup_rows] = startup["f"]
        self._n_startup_rows = len(startup["B"])

    # update the first-hour boundary conditions inherited from the previous day
    def update_initial_conditions(self, para, snap):
        self.set_rolling_rhs("initial_x", np.asarray(snap.x_tg, dtype = int))
        self.set_rolling_rhs("initial_storage", snap.s_es)
        ramp = para.tg[["max_ru (p.u./min)", "max_rd (p.u./min)"]].to_numpy(
            dtype = float
        ) * para.tg["capacity (MW)"].to_numpy(dtype = float)[:, None] * 60
        ramp += np.asarray(snap.p_tg)[:, None] * np.array([1, -1])
        self.set_rolling_rhs("initial_ramp", ramp)

    # update renewable availability while retaining its constant coefficients
    def update_renewable_limits(self, para):
        limits = []
        for key in ["wt", "pv"]:
            capacity = getattr(para, key)["capacity (MW)"].to_numpy(dtype = float)
            output = getattr(para, f"timetable_{key}")["output (p.u.)"]
            limits.append(output.to_numpy(dtype = float)[:, None] * capacity)
        self.set_rolling_rhs("renewable", np.concatenate(limits, axis = 1))
    
    # add optimize objective
    def add_objective(self, para, var, mat, h):

        # initialize empty matrices
        c, d = {}, {}

        # create cost coefficient
        for n in range(para.n_tg):
            df = para.tg.iloc[n]
            cost = df["cost_gen ($/MWh)"]
            cost += para.carbon_price * df["carbon_intensity (tCO2/MWh)"]
            c[var.p_tg[n, h]] = cost * 1e-6
            c[var.y_tg[n, h]] = df["cost_su ($)"] * 1e-6
            c[var.z_tg[n, h]] = df["cost_sd ($)"] * 1e-6
        for n in range(para.n_ug):
            df = para.ug.iloc[n]
            cost = df["cost_import ($/MWh)"]
            cost += para.carbon_price * df["carbon_intensity (tCO2/MWh)"]
            c[var.p_im[n, h]] = cost * 1e-6
            c[var.p_ex[n, h]] = -df["cost_export ($/MWh)"] * 1e-6
        for n in range(para.n_wt):
            c[var.p_wt[n, h]] = -1e-6
        for n in range(para.n_pv):
            c[var.p_pv[n, h]] = -1e-6

        # update format and return
        mat = self.update_coef(mat, sp = {"c": c, "d": d})
        return mat
    
    # add on/off frequency constraint
    def add_on_off_frequency_constr(self, para, var, mat, snap):

        # add inequality constraints (B * x <= f)
        # release the annual budget daily; unused starts carry forward
        day = para.timing[0].timetuple().tm_yday - 1
        for n in range(para.n_tg):
            limit = int(para.tg.iloc[n]["annual_on_off"])
            periods = [(0, para.n_year_hour, snap.starts_tg[n], day),
                       (para.n_year_hour, para.n_hour, 0, 0)]
            for start, end, used, elapsed in periods:
                for stop in range(start + 24, end + 24, 24):
                    stop = min(stop, end)
                    days = elapsed + (stop - start + 23) // 24
                    budget = min(limit, limit * days // 365 +
                                 para.startup_advance)
                    B = {var.y_tg[n, h]: 1 for h in range(start, stop)}
                    f = budget - int(used)
                    mat = self.update_coef(mat, sp = {"B": B},
                                           ap = {"f": f})
        
        # return
        return mat

    # add power balance constraint
    def add_power_balance_constr(self, para, var, mat, h):

        # add equality constraints (A * x == e)
        for n in range(1):
            # initialize empty matrices
            A = {}
            # update element
            for i in range(para.n_tg):  # output of thermal generators
                A[var.p_tg[i, h]] =  1
            for i in range(para.n_wt):  # output of wind turbines
                A[var.p_wt[i, h]] =  1
            for i in range(para.n_pv):  # output of photovoltaic
                A[var.p_pv[i, h]] =  1
            for i in range(para.n_ug):  # net imports from utility grid
                A[var.p_im[i, h]] =  1
                A[var.p_ex[i, h]] = -1
            for i in range(para.n_es):  # output of energy storage
                A[var.p_es[i, h]] =  1
            for i in range(para.n_ld):  # load demand
                A[var.p_ld[i, h]] = -1
            e = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
        
        # return
        return mat

    # use one direction for all grid connections to prevent cross-grid arbitrage
    def add_utility_grid_constr(self, para, var, mat, h):
        for n in range(para.n_ug):
            capacity = para.ug.iloc[n]["capacity (MW)"]
            # imports are enabled only when x_ug == 1
            B = {var.p_im[n, h]: 1, var.x_ug[0, h]: -capacity}
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": 0})
            # exports are enabled only when x_ug == 0
            B = {var.p_ex[n, h]: 1, var.x_ug[0, h]: capacity}
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": capacity})
        return mat

    # add up/down operation constraint
    def add_up_down_operation_constr(self, para, var, mat, h, snap):

        # state transition: x[h] - x[h - 1] == y[h] - z[h]
        for n in range(para.n_tg):
            A = {var.x_tg[n, h]: 1, var.y_tg[n, h]: -1,
                 var.z_tg[n, h]: 1}
            e = 0
            if h == 0:
                e = int(snap.x_tg[n])
            else:
                A[var.x_tg[n, h - 1]] = -1
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
            # start-up and shut-down cannot occur in the same hour
            B = {var.y_tg[n, h]: 1, var.z_tg[n, h]: 1}
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": 1})
        
        # return
        return mat
    
    # add up/down time constraint
    def add_up_down_time_constr(self, para, var, mat, h):

        # add inequality constraints (B * x <= f)
        # 1) up-time constraint
        #    x_tg[n, t] >= y_tg[n, h]
        for n in range(para.n_tg):
            # set the maximum hour
            df = para.tg.iloc[n]
            h_max = min(para.n_hour, h + int(df["min_ut (h)"]))
            # iterate over the time horizon
            for t in range(h + 1, h_max):
                # initialize empty matrices
                B = {}
                # update element
                B[var.y_tg[n, h]] = 1
                B[var.x_tg[n, t]] = -1
                f = 0
                # update coefficient
                mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # 2) down-time constraint
        #    x_tg[n, t] <= 1 - z_tg[n, h]
        for n in range(para.n_tg):
            # set the maximum hour
            df = para.tg.iloc[n]
            h_max = min(para.n_hour, h + int(df["min_dt (h)"]))
            # iterate over the time horizon
            for t in range(h + 1, h_max):
                # initialize empty matrices
                B = {}
                # update element
                B[var.z_tg[n, h]] = 1
                B[var.x_tg[n, t]] = 1
                f = 1
                # update coefficient
                mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat

    # add ramping rate constraint
    def add_ramping_rate_constr(self, para, var, mat, h, snap):

        # add inequality constraints (B * x <= f)
        for n in range(para.n_tg):
            df = para.tg.iloc[n]
            for sign, column in [(1, "max_ru (p.u./min)"),
                                 (-1, "max_rd (p.u./min)")]:
                B = {var.p_tg[n, h]: sign}
                f = df[column] * df["capacity (MW)"] * 60
                if h == 0:
                    f += sign * snap.p_tg[n]
                else:
                    B[var.p_tg[n, h - 1]] = -sign
                mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add installed capacity constraint
    def add_installed_capacity_constr(self, para, var, mat, h):

        # add inequality constraints (B * x <= f)
        # 1) capacity of thermal generators
        #    p_tg >= x_tg * capacity * p_min
        for n in range(para.n_tg):
            # get the parameter dataframe
            df = para.tg.iloc[n]
            # initialize empty matrices
            B = {}
            # update element
            B[var.x_tg[n, h]] = df["capacity (MW)"] * df["p_min (p.u.)"]
            B[var.p_tg[n, h]] = -1
            f = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        # 2) capacity of thermal generators
        #    p_tg <= x_tg * capacity * p_max
        for n in range(para.n_tg):
            # get the parameter dataframe
            df = para.tg.iloc[n]
            # initialize empty matrices
            B = {}
            # update element
            B[var.x_tg[n, h]] = -df["capacity (MW)"] * df["p_max (p.u.)"]
            B[var.p_tg[n, h]] = 1
            f = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add renewable energy constraint
    def add_renewable_energy_constr(self, para, var, mat, h):

        # add inequality constraints (B * x <= f)
        # 1) wind turbines
        for n in range(para.n_wt):
            # get the parameter dataframe
            df_1 = para.wt.iloc[n]
            df_2 = para.timetable_wt.iloc[h]
            # initialize empty matrices
            B = {}
            # update element
            B[var.p_wt[n, h]] = 1
            f = df_1["capacity (MW)"] * df_2["output (p.u.)"]
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        # 2) photovoltaic
        for n in range(para.n_pv):
            # get the parameter dataframe
            df_1 = para.pv.iloc[n]
            df_2 = para.timetable_pv.iloc[h]
            # initialize empty matrices
            B = {}
            # update element
            B[var.p_pv[n, h]] = 1
            f = df_1["capacity (MW)"] * df_2["output (p.u.)"]
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add energy storage constraint
    def add_energy_storage_constr(self, para, var, mat, h, snap):

        # add equality constraints (A * x == e)
        # positive power denotes discharge; s_es is end-of-hour energy
        for n in range(para.n_es):
            A = {var.s_es[n, h]: 1, var.p_es[n, h]: 1}
            e = 0
            if h == 0:
                e = snap.s_es[n]
            else:
                A[var.s_es[n, h - 1]] = -1
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
        
        # return
        return mat

    # update coefficient format
    def update_coef(self, mat, sp = {}, ap = {}):
    
        # 1. update coefficient
        # 1.1) sparse
        for n in sp:
            ind, val = list(sp[n].keys()), list(sp[n].values())
            mat[n].append({"ind": ind, "val": val})
        # 1.2) append
        for n in ap:
            mat[n].append(ap[n])
        
        # 2. return
        return mat
