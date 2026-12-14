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
    This script creates and updates the Pyomo models.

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
# create pyomo model
def create_pyomo_model(cpx):
    """Create a model from the variable and matrix data in cpx."""

    # initialize pyomo
    model = pyo.ConcreteModel()
    model.linear_constr = pyo.ConstraintList()
    model.quadra_constr = pyo.ConstraintList()
    model.rhs = pyo.Param(pyo.Any, mutable = True)
    model.coef = pyo.Param(pyo.Any, mutable = True)

    # get the variable and matrix
    var, mat = cpx.var, cpx.mat

    # 2. add variables and objective
    # 2.1) binary and continuous variables
    x = pyo.Var(range(var.n_vars), domain = pyo.Reals)
    model.x = x
    for n, vtype in enumerate(var.type):
        x[n].domain = pyo.Binary if vtype == "B" else pyo.Reals
        x[n].setlb(float(mat.lb[n]))
        x[n].setub(float(mat.ub[n]))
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
        expr = sum([val[i] * x[ind[i]] for i in range(len(ind))])
        model.linear_constr.add(expr == e)
    for n in range(len(mat.B)):
        B, f = mat.B[n], mat.f[n]
        ind, val = B["ind"], B["val"]
        expr = sum([val[i] * x[ind[i]] for i in range(len(ind))])
        model.linear_constr.add(expr <= f)
    # 3.2) quadratic constraints
    for n in range(len(mat.Q)):
        Q, g, h = mat.Q[n], mat.g[n], float(mat.h[n])
        expr = 0
        for i in range(len(Q["ind"])):
            expr = expr + Q["val"][i] * x[Q["ind"][i]] * x[Q["ind"][i]]
        for i in range(len(g["ind"])):
            expr = expr + g["val"][i] * x[g["ind"][i]]
        model.quadra_constr.add(expr <= h)

    model._rows = {key: (list(getattr(mat, key)), list(getattr(mat, rhs)))
                   for key, rhs in [("A", "e"), ("B", "f")]}
    model._bounds = (mat.lb.copy(), mat.ub.copy())
    return model


# ----------------------------------------------------------------------- #
# retain expressions and update only rolling bounds and linear coefficients
def update_pyomo_model(model, cpx):
    """Reuse fixed equipment and costs; rebuild when row indices change."""

    mat = cpx.mat
    offset = 0
    for key, rhs in [("A", "e"), ("B", "f")]:
        rows, values = getattr(mat, key), getattr(mat, rhs)
        old_rows, old_values = model._rows[key]
        if len(rows) != len(old_rows):
            return create_pyomo_model(cpx)
        for n, row in enumerate(rows):
            old = old_rows[n]
            if row is not old and row["ind"] != old["ind"]:
                return create_pyomo_model(cpx)
            coefficients = row is not old and row["val"] != old["val"]
            if not coefficients and values[n] == old_values[n]:
                continue
            con = model.linear_constr[offset + n + 1]
            body, changed = con.body, False
            if coefficients:
                if (key, n, 0) not in model.coef:
                    for i, value in enumerate(row["val"]):
                        model.coef[key, n, i] = float(value)
                    body = pyo.quicksum(
                        model.coef[key, n, i] * model.x[index]
                        for i, index in enumerate(row["ind"])
                    )
                    changed = True
                else:
                    for i, value in enumerate(row["val"]):
                        if value != old["val"][i]:
                            model.coef[key, n, i] = float(value)
            if values[n] != old_values[n]:
                changed |= (key, n) not in model.rhs
                model.rhs[key, n] = float(values[n])
            if changed:
                bound = (model.rhs[key, n] if (key, n) in model.rhs
                         else float(values[n]))
                con.set_value((bound if key == "A" else None, body, bound))
        offset += len(rows)

    lb, ub = model._bounds
    for n in np.flatnonzero((mat.lb != lb) | (mat.ub != ub)):
        model.x[n].setlb(float(mat.lb[n]))
        model.x[n].setub(float(mat.ub[n]))
    model._rows = {key: (list(getattr(mat, key)), list(getattr(mat, rhs)))
                   for key, rhs in [("A", "e"), ("B", "f")]}
    model._bounds = (mat.lb.copy(), mat.ub.copy())
    return model
