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
    economic dispatching of the urban energy system.

Matrix Formulation:
    min   c * x + x' * d * x
    s.t.  A * x == e,
          B * x <= f,
          x' * Q * x + g * x <= h,
          lb <= x <= ub,
          x_i is binary, for all (i) in Int
"""

import numpy as np


# ----------------------------------------------------------------------- #
# create the flexible model for unit commitment
class create_uc_flexible_model(object):

    def __init__(self, parameter):

        self.para = define_parameters(parameter)
        self.var  = define_variable_indices(self.para)
        self.mat  = define_coefficient_matrices(self.para, self.var)


# ----------------------------------------------------------------------- #
# define the parameters
class define_parameters(object):
    # initialization
    def __init__(self, parameter):
        # extract parameters
        for p in ["supply", "demand"]:
            for k, v in parameter[p].__dict__.items():
                setattr(self, k, v)


# ----------------------------------------------------------------------- #
# define the indices of variables
class define_variable_indices(object):
    # initialization
    def __init__(self, para):
        # create variable dictionary (shape)
        # 1) binary variables
        self.binvar = {
            "x_tg": [para.n_tg, para.n_hour],  # on/off status of generators
            "y_tg": [para.n_tg, para.n_hour],  # on/off operation of generators
        }
        # 2) continuous variables
        self.sdpvar = {
            "p_tg": [para.n_tg, para.n_hour],  # power of thermal generators (MW)
            "p_wt": [para.n_wt, para.n_hour],  # power of wind turbine (MW)
            "p_pv": [para.n_pv, para.n_hour],  # power of photovoltaic (MW)
            "p_ug": [para.n_ug, para.n_hour],  # power of utility grid (MW)
            "p_es": [para.n_es, para.n_hour],  # power of energy storage (MW)
            "p_ld": [para.n_ld, para.n_hour],  # load demand (MW)
            "s_es": [para.n_es, para.n_hour],  # status of energy storage (MWh)
        }
        # set variable information
        self.set_var_indices()
        self.set_var_types()
        self.set_var_bounds(para)
    
    # set variable indices
    def set_var_indices(self):
        variables = dict(self.binvar, **self.sdpvar)
        n_vars = 0
        for key, val in variables.items():
            indices = np.arange(np.prod(val)).reshape(val) + n_vars
            n_vars += np.prod(val)
            setattr(self, f"n_{key}", indices)
        self.n_vars = n_vars
    
    # set variable types
    def set_var_types(self):
        n_bin_var = sum([np.prod(i) for i in self.binvar.values()])
        n_sdp_var = sum([np.prod(i) for i in self.sdpvar.values()])
        self.type = ["B"] * n_bin_var + ["C"] * n_sdp_var
    
    # set variable bounds
    def set_var_bounds(self, para):
        # initialize the bounds
        self.lb = np.ones(self.n_vars) * -para.big_M
        self.ub = np.ones(self.n_vars) *  para.big_M
        # update the bounds
        self.update_time_invariant_bounds(para)
        for h in range(para.n_hour):
            self.update_time_dependent_bounds(para, h)
    
    # update the bounds for time-invariant variables
    def update_time_invariant_bounds(self, para):
        pass
    
    # update the bounds for time-dependent variables
    def update_time_dependent_bounds(self, para, h):
        for n in range(para.n_tg):
            self.lb[self.n_x_tg[n, h]] = 0
            self.ub[self.n_x_tg[n, h]] = 1
        for n in range(para.n_tg):
            self.lb[self.n_y_tg[n, h]] = 0
            self.ub[self.n_y_tg[n, h]] = 1
        for n in range(para.n_tg):
            df = para.tg.iloc[n]
            self.lb[self.n_p_tg[n, h]] = 0
            self.ub[self.n_p_tg[n, h]] = df["capacity (MW)"]
        for n in range(para.n_wt):
            df = para.wt.iloc[n]
            self.lb[self.n_p_wt[n, h]] = 0
            self.ub[self.n_p_wt[n, h]] = df["capacity (MW)"]
        for n in range(para.n_pv):
            df = para.pv.iloc[n]
            self.lb[self.n_p_pv[n, h]] = 0
            self.ub[self.n_p_pv[n, h]] = df["capacity (MW)"]
        for n in range(para.n_ug):
            df = para.ug.iloc[n]
            self.lb[self.n_p_ug[n, h]] = 0
            self.ub[self.n_p_ug[n, h]] = df["capacity (MW)"] * 1e2
        for n in range(para.n_es):
            df = para.es.iloc[n]
            self.lb[self.n_p_es[n, h]] = df["power (MW)"] * -1
            self.ub[self.n_p_es[n, h]] = df["power (MW)"] *  1
        for n in range(para.n_ld):
            df = para.timetable_ld.iloc[h]
            self.lb[self.n_p_ld[n, h]] = df["efficient (MWh)"]
            self.ub[self.n_p_ld[n, h]] = df["wasteful (MWh)"]
            # self.lb[self.n_p_ld[n, h]] = df["baseline (MWh)"]
            # self.ub[self.n_p_ld[n, h]] = df["baseline (MWh)"]
        for n in range(para.n_es):
            df = para.es.iloc[n]
            self.lb[self.n_s_es[n, h]] = 0
            self.ub[self.n_s_es[n, h]] = df["capacity (MWh)"]


# ----------------------------------------------------------------------- #
# define the coefficients of the model
class define_coefficient_matrices(object):
    # initialization
    def __init__(self, para, var):
        # initialize matrices
        names = "c, d, A, e, B, f, Q, g, h, lb, ub".split(", ")
        mat = {i: [] for i in names}
        mat["lb"], mat["ub"] = var.lb, var.ub
        # set model coefficients
        # 1) objective
        for h in range(para.n_hour):
            mat = self.add_objective(para, var, mat, h)
        # 2) constraints
        mat = self.add_on_off_frequency_constr(para, var, mat)
        mat = self.add_demand_flexibility_constr(para, var, mat)
        for h in range(para.n_hour):
            mat = self.add_power_balance_constr(para, var, mat, h)
            mat = self.add_up_down_operation_constr(para, var, mat, h)
            mat = self.add_up_down_time_constr(para, var, mat, h)
            mat = self.add_ramping_rate_constr(para, var, mat, h)
            mat = self.add_installed_capacity_constr(para, var, mat, h)
            mat = self.add_renewable_energy_constr(para, var, mat, h)
            mat = self.add_energy_storage_constr(para, var, mat, h)
        # formatting
        for i in names:
            setattr(self, i, mat[i])
    
    # add optimize objective
    def add_objective(self, para, var, mat, h):

        # initialize empty matrices
        c, d = {}, {}

        # create cost coefficient
        for n in range(para.n_tg):
            df = para.tg.iloc[n]
            c[var.n_p_tg[n, h]] = df["cost ($/MWh)"] * 1e-6
        for n in range(para.n_ug):
            df = para.ug.iloc[n]
            c[var.n_p_ug[n, h]] = df["cost ($/MWh)"] * 1e-6
        for n in range(para.n_wt):
            c[var.n_p_wt[n, h]] = -1e-6
        for n in range(para.n_pv):
            c[var.n_p_pv[n, h]] = -1e-6

        # update format and return
        mat = self.update_coef(mat, sp = {"c": c, "d": d})
        return mat
    
    # add on/off frequency constraint
    def add_on_off_frequency_constr(self, para, var, mat):

        # add inequality constraints (B * x <= f)
        # maximum on/off frequency
        for n in range(para.n_tg):
            # initialize empty matrices
            B = {}
            # update element
            for h in range(para.n_hour):
                B[var.n_y_tg[n, h]] = 1
            f = int(para.tg.iloc[n]["annual_on_off"] * para.n_hour / 8760)
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add demand flexibility constraint
    def add_demand_flexibility_constr(self, para, var, mat):

        # add equality constraints (A * x == e)
        for n in range(para.n_ld):
            # get the parameter dataframe
            df = para.timetable_ld.iloc[n]
            # initialize empty matrices
            A = {}
            # update element
            for h in range(para.n_hour):
                A[var.n_p_ld[n, h]] = 1
            e = para.timetable_ld["baseline (MWh)"].values.sum()
            # update coefficient
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
        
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
                A[var.n_p_tg[i, h]] = 1
            for i in range(para.n_wt):  # output of wind turbines
                A[var.n_p_wt[i, h]] = 1
            for i in range(para.n_pv):  # output of photovoltaic
                A[var.n_p_pv[i, h]] = 1
            for i in range(para.n_ug):  # output of utility grid
                A[var.n_p_ug[i, h]] = 1
            for i in range(para.n_es):  # output of energy storage
                A[var.n_p_es[i, h]] = 1
            for i in range(para.n_ld):  # load demand
                A[var.n_p_ld[i, h]] = -1
            e = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
        
        # return
        return mat

    # add up/down operation constraint
    def add_up_down_operation_constr(self, para, var, mat, h):

        # add equality constraints (A * x == e)
        # 1) y_tg[n, 0] == 0
        for n in range(para.n_tg):
            # for the first hour
            if h != 0:
                continue
            # initialize empty matrices
            A = {}
            # update element
            A[var.n_y_tg[n, h]] = 1
            e = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})

        # add inequality constraints (B * x <= f)
        # 1) y_tg[n, h] <= x_tg[n, h] + x_tg[n, h - 1]
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_x_tg[n, h]] = -1
            B[var.n_x_tg[n, h - 1]] = -1
            B[var.n_y_tg[n, h]] = 1
            f = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        # 2) y_tg[n, h] >= x_tg[n, h] - x_tg[n, h - 1]
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_x_tg[n, h]] = 1
            B[var.n_x_tg[n, h - 1]] = -1
            B[var.n_y_tg[n, h]] = -1
            f = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        # 3) y_tg[n, h] >= x_tg[n, h - 1] - x_tg[n, h]
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_x_tg[n, h]] = -1
            B[var.n_x_tg[n, h - 1]] = 1
            B[var.n_y_tg[n, h]] = -1
            f = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        # 4) y_tg[n, h] <= 2 - x_tg[n, h] - x_tg[n, h - 1]
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_x_tg[n, h]] = 1
            B[var.n_x_tg[n, h - 1]] = 1
            B[var.n_y_tg[n, h]] = 1
            f = 2
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add up/down time constraint
    def add_up_down_time_constr(self, para, var, mat, h):

        # add inequality constraints (B * x <= f)
        # 1) up-time constraint
        #    x_tg[n, t] >= x_tg[n, h] - x_tg[n, h - 1]
        #    where t = h + 1, h + 2, ..., h + min_ut
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # set the maximum hour
            df = para.tg.iloc[n]
            h_max = min(para.n_hour, h + int(df["min_ut (h)"]))
            # iterate over the time horizon
            for t in range(h + 1, h_max):
                # initialize empty matrices
                B = {}
                # update element
                B[var.n_x_tg[n, h]] = 1  # current hour
                B[var.n_x_tg[n, h - 1]] = -1  # previous hour
                B[var.n_x_tg[n, t]] = -1
                f = 0
                # update coefficient
                mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # 2) down-time constraint
        #    x_tg[n, t] <= 1 - (x_tg[n, h - 1] - x_tg[n, h])
        #    where t = h + 1, h + 2, ..., h + min_dt
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # set the maximum hour
            df = para.tg.iloc[n]
            h_max = min(para.n_hour, h + int(df["min_dt (h)"]))
            # iterate over the time horizon
            for t in range(h + 1, h_max):
                # initialize empty matrices
                B = {}
                # update element
                B[var.n_x_tg[n, h]] = -1
                B[var.n_x_tg[n, h - 1]] = 1
                B[var.n_x_tg[n, t]] = 1
                f = 1
                # update coefficient
                mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat

    # add ramping rate constraint
    def add_ramping_rate_constr(self, para, var, mat, h):

        # add inequality constraints (B * x <= f)
        # 1) maximum ramping-up rate constraint
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # get the parameter dataframe
            df = para.tg.iloc[n]
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_p_tg[n, h]] = 1
            B[var.n_p_tg[n, h - 1]] = -1
            f = df["max_ru (p.u./min)"] * df["capacity (MW)"] * 60
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # 2) maximum ramping-down rate constraint
        for n in range(para.n_tg):
            # skip the first hour
            if h == 0:
                continue
            # get the parameter dataframe
            df = para.tg.iloc[n]
            # initialize empty matrices
            B = {}
            # update element
            B[var.n_p_tg[n, h]] = -1
            B[var.n_p_tg[n, h - 1]] = 1
            f = df["max_rd (p.u./min)"] * df["capacity (MW)"] * 60
            # update coefficient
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
            B[var.n_x_tg[n, h]] = df["capacity (MW)"] * df["p_min (p.u.)"]
            B[var.n_p_tg[n, h]] = -1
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
            B[var.n_x_tg[n, h]] = -df["capacity (MW)"] * df["p_max (p.u.)"]
            B[var.n_p_tg[n, h]] = 1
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
            B[var.n_p_wt[n, h]] = 1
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
            B[var.n_p_pv[n, h]] = 1
            f = df_1["capacity (MW)"] * df_2["output (p.u.)"]
            # update coefficient
            mat = self.update_coef(mat, sp = {"B": B}, ap = {"f": f})
        
        # return
        return mat
    
    # add energy storage constraint
    def add_energy_storage_constr(self, para, var, mat, h):

        # add equality constraints (A * x == e)
        # 1) charging/discharging constraint
        for n in range(para.n_es):
            # initialize empty matrices
            A = {}
            # update element
            A[var.n_s_es[n, h]] = -1
            A[var.n_s_es[n, h - 1]] = 1
            A[var.n_p_es[n, h]] = -1
            e = 0
            # update coefficient
            mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
        # 2) state-of-charge constraint (first hour)
        for n in range(para.n_es):
            # for the first hour
            if h != 0:
                continue
            # get the parameter dataframe
            df = para.es.iloc[n]
            # initialize empty matrices
            A = {}
            # update element
            A[var.n_s_es[n, h]] = 1
            e = df["initial_soc (p.u.)"] * df["capacity (MWh)"]
            # update coefficient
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