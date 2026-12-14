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
    This script defines the unit commitment (UC) optimization model
    for the evaluation of grid operation strategies.

Matrix Formulation:
    min   c * x + x' * d * x
    s.t.  A * x == e,
          B * x <= f,
          x' * Q * x + g * x <= h,
          lb <= x <= ub,
          x_i is binary, for all (i) in Int
"""

import numpy as np

from . import uc_baseline as baseline


# ----------------------------------------------------------------------- #
# create the flexible model for unit commitment
class create_uc_flexible_complex(baseline.create_uc_baseline_complex):

    def __init__(self, parameter, snap = None):

        self.para = baseline.define_parameter(parameter)
        self.snap = baseline.define_state_snapshot(self.para, snap)
        self.var  = define_variable_index(self.para, self.snap)
        self.mat  = define_coefficient_matrix(self.para, self.var, self.snap)


# ----------------------------------------------------------------------- #
# define the indices of variables
class define_variable_index(baseline.define_variable_index):

    def __init__(self, para, snap):
        self.para = para
        super().__init__(para, snap)

    def set_var_indices(self):
        para = self.para
        self.sdpvar.update({
            "p_vb": [para.n_vb, para.n_hour],  # HVAC power deviation (MW)
            "s_vb": [para.n_vb, para.n_hour],  # thermal deviation (MWh)
            "p_dr": [para.n_ld, para.n_hour],  # absolute adjustment (MW)
        })
        super().set_var_indices()

    def set_var_bounds(self, para, snap):
        super().set_var_bounds(para, snap)
        self.update_flexible_bounds(para)

    def update_rolling_bounds(self, para, snap):
        super().update_rolling_bounds(para, snap)
        self.update_flexible_bounds(para)

    def update_flexible_bounds(self, para):
        self.lb[self.p_ld], self.ub[self.p_ld] = 0, para.big_M
        self.lb[self.p_dr], self.ub[self.p_dr] = 0, para.big_M
        if para.n_vb:
            df = para.timetable_vb
            self.lb[self.p_vb] = df["p_min"].to_numpy(dtype = float).T
            self.ub[self.p_vb] = df["p_max"].to_numpy(dtype = float).T
            self.lb[self.s_vb] = -para.big_M
            self.ub[self.s_vb] =  para.big_M
            active = df["active"].to_numpy(dtype = bool).T
            terminal = df["terminal"].to_numpy(dtype = bool).T
            # restore the baseline within numerical tolerance at each boundary
            reset = ~active | terminal
            reset[:, 23::24] = True
            reset[:, -1] = True
            indices = self.s_vb[reset]
            self.lb[indices] = -para.vb_state_tolerance
            self.ub[indices] =  para.vb_state_tolerance


# ----------------------------------------------------------------------- #
# define the coefficients of the model
class define_coefficient_matrix(baseline.define_coefficient_matrix):

    def __init__(self, para, var, snap):
        super().__init__(para, var, snap)
        self._n_flexible_rows = {}
        self.update_flexible_constraints(para, var, snap)

    def add_objective(self, para, var, mat, h):
        mat = super().add_objective(para, var, mat, h)
        c = {var.p_dr[n, h]: para.ld.iloc[n]["cost_dsm ($/MWh)"] * 1e-6
             for n in range(para.n_ld)}
        return self.update_coef(mat, sp = {"c": c})

    def update_rolling_coefficients(self, para, var, snap):
        super().update_rolling_coefficients(para, var, snap)
        self.update_flexible_constraints(para, var, snap)

    # replace only the flexible suffix; retain the cached supply-side rows
    def update_flexible_constraints(self, para, var, snap):
        mat = {key: [] for key in ["A", "e", "B", "f"]}
        demand = para.timetable_ld["typical"].to_numpy(dtype = float).T
        loads = [np.flatnonzero(para.vb["load"].to_numpy() == load)
                 for load in para.ld.index]
        columns = ["a_mass", "b_mass", "alpha_air", "d_air", "kappa"]
        data = {
            key: para.timetable_vb[key].to_numpy(dtype = float).T
            for key in columns
        } if para.n_vb else {}
        capacity = para.vb["C_mass"].to_numpy(dtype = float)
        sigma = np.where(para.vb["enduse"] == "heat", 1, -1)
        band = para.temperature_band

        for h in range(para.n_hour):
            for n in range(para.n_ld):
                # total GRID demand retains all fixed baseline services
                A = {var.p_ld[n, h]: 1}
                A.update({var.p_vb[i, h]: -1 for i in loads[n]})
                mat = self.update_coef(mat, sp = {"A": A},
                                       ap = {"e": demand[n, h]})
                # charge for both load reduction and rebound
                for sign in [1, -1]:
                    B = {var.p_ld[n, h]: sign, var.p_dr[n, h]: -1}
                    mat = self.update_coef(mat, sp = {"B": B},
                                           ap = {"f": sign * demand[n, h]})

            for n in range(para.n_vb):
                a = data["a_mass"][n, h]
                q = sigma[n] * data["kappa"][n, h]
                b = capacity[n] * data["b_mass"][n, h] * q
                c = data["alpha_air"][n, h] / capacity[n]
                d = data["d_air"][n, h] * q
                A = {var.s_vb[n, h]: 1,
                     var.p_vb[n, h]: -b}
                e = 0
                if h == 0:
                    e = a * snap.s_vb[n]
                else:
                    A[var.s_vb[n, h - 1]] = -a
                mat = self.update_coef(mat, sp = {"A": A}, ap = {"e": e})
                # air deviation from T_driven_model includes direct power
                for sign in [1, -1]:
                    B = {var.s_vb[n, h]: sign * c,
                         var.p_vb[n, h]: sign * d}
                    mat = self.update_coef(
                        mat, sp = {"B": B}, ap = {"f": band}
                    )

        for key, rows in mat.items():
            target = getattr(self, key)
            target[len(target) - self._n_flexible_rows.get(key, 0):] = rows
        self._n_flexible_rows = {
            key: len(rows) for key, rows in mat.items()
        }
