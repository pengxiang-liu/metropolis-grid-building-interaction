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
    This script create the pyomo models.

Matrix Formulation:
    min   c * x + x' * d * x
    s.t.  A * x == e,
          B * x <= f,
          x' * Q * x + g * x <= h,
          lb <= x <= ub,
          x_i is binary, for all (i) in Int
"""

import numpy as np
import pyomo.environ as pyo


# ----------------------------------------------------------------------- #
# create the pyomo instance
class pyomo_instance(object):

    def __init__(self, config, args, meta):

        self.config, self.args = config, args
        self.para, self.var, self.mat = meta.para, meta.var, meta.mat

    def create_pyomo_model(self):

        # initialize pyomo
        model = pyo.ConcreteModel()
        model.linear_constr = pyo.ConstraintList()
        model.quadra_constr = pyo.ConstraintList()
        
        # get the variable and matrix
        var, mat = self.var, self.mat

        # 2. add variables and objective
        # 2.1) binary and continuous variables
        x = pyo.Var(range(var.n_vars), domain = pyo.Reals)
        model.x = x
        for n, vtype in enumerate(var.type):
            x[n].domain = pyo.Binary if vtype == "B" else pyo.Reals
        # 2.2) set objective coefficient
        expr = 0
        for n, c in enumerate(mat.c):
            ind, val = c["ind"], c["val"]
            temp = [val[i] * x[ind[i]] for i in range(len(ind))]
            expr = expr + sum(temp)
        for n, d in enumerate(mat.d):
            ind, val = d["ind"], d["val"]
            temp = [val[i] * (x[ind[i]] ** 2) for i in range(len(ind))]
            expr = expr + sum(temp)
        model.obj = pyo.Objective(expr = expr)
        
        # 3. add constraints
        # 3.1) linear constraints
        for n in range(len(mat.A)):
            A, e = mat.A[n], mat.e[n]
            ind, val = A["ind"], A["val"]
            expr = np.sum([val[i] * x[ind[i]] for i in range(len(ind))])
            model.linear_constr.add(expr == e)
        for n in range(len(mat.B)):
            B, f = mat.B[n], mat.f[n]
            ind, val = B["ind"], B["val"]
            expr = sum([val[i] * x[ind[i]] for i in range(len(ind))])
            model.linear_constr.add(expr <= f)
        # 3.2) lower and upper bounds
        for n in range(var.n_vars):
            lb, ub = mat.lb, mat.ub
            model.linear_constr.add(x[n] >= lb[n])
            model.linear_constr.add(x[n] <= ub[n])
        # 3.3) quadratic constraints
        for n in range(len(mat.Q)):
            Q, g, h = mat.Q[n], mat.g[n], float(mat.h[n])
            expr = 0
            for i in range(len(Q["ind"])):
                expr = expr + Q["val"][i] * x[Q["ind"][i]] * x[Q["ind"][i]]
            for i in range(len(g["ind"])):
                expr = expr + g["val"][i] * x[g["ind"][i]]
            model.quadra_constr.add(expr <= h)

        # return model
        return model
    
    def solve(self):
        
        # create pyomo model
        model = self.create_pyomo_model()

        # specify solver options
        solver = self.args.solver
        match solver:
            case "gurobi":
                optimizer = pyo.SolverFactory("gurobi")
                optimizer.options["MIPGap"] = self.args.mip_gap
                optimizer.options["TimeLimit"] = self.args.time_limit
                assert optimizer.available(), f"{solver} is unavailable!"
            case "cplex":
                optimizer = pyo.SolverFactory("cplex")
                optimizer.options["mip tolerances mipgap"] = self.args.mip_gap
                optimizer.options["timelimit"] = self.args.time_limit
                assert optimizer.available(), f"{solver} is unavailable!"
            case "scip":
                optimizer = pyo.SolverFactory("scip")
                optimizer.options["limits/gap"] = self.args.mip_gap
                optimizer.options["limits/time"] = self.args.time_limit
                assert optimizer.available(), f"{solver} is unavailable!"
            case _:
                raise ValueError(f"Unknown solver: {solver}")

        # solve model
        diag = optimizer.solve(model, tee = True)
        state_0 = diag.solver.termination_condition == "optimal"
        state_1 = diag.solver.message == "gap limit reached"
        optimal = 1 if state_0 or state_1 else -1
        try:
            p = diag.problem
            x = [pyo.value(model.x[n]) for n in range(len(model.x))]
            v = np.array(x)
            result = {"para": self.para.__dict__, 
                      "gap": (p.upper_bound - p.lower_bound) / p.upper_bound,
                      "opt": optimal,
                      "obj": pyo.value(model.obj), 
                      "var": {}}
            for k in self.var.binvar.keys():
                result["var"][k] = v[getattr(self.var, f"n_{k}")].round()
            for k in self.var.sdpvar.keys():
                result["var"][k] = v[getattr(self.var, f"n_{k}")]
        except:
            result = -1
        # return solution
        return result