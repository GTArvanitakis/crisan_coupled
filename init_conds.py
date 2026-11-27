from firedrake import *
import math
import time

# For the initial condition functions NEED TO MAKE SURE THAT THE FUNCTION DATA IS CHANGED AND NO NEW FUNCTION
# OBJECT IS CREATED. OTHERWISE, IT WILL NOT BE READ BY THE SOLVER!

def sharma_korn_init_conditions(model):
    PETSc.Sys.Print("Setting up initial conditions.")
    # define initial conditions
    y0 = 1 / 14
    y1 = 13 / 14
    alpha = 1.64

    ua_init_1 = conditional(
        Or(model.y <= y0, model.y >= y1),
        0.0,
        exp(alpha ** 2 / ((model.y - y0) * (model.y - y1))) * exp(4 * alpha ** 2 / (y1 - y0) ** 2)
    )
    ua_init_2 = 0.0

    model.ua_.project(as_vector([ua_init_1, ua_init_2]))  # initial atmosphere velocity (a jet)
    model.uo_.assign(0)  # initial ocean velocity (at rest)
    model.p_.assign(0)  # initial pressure

    # geostrophic balance equations
    g = project(as_vector([ua_init_2, -(model.C_a / model.Ro_a) * ua_init_1]), model.V1)
    f = Function(model.V0).interpolate(div(g))

    T_trial = TrialFunction(model.V2)
    chi = TestFunction(model.V2)

    a = -inner(grad(T_trial), grad(chi)) * dx
    L = f * chi * dx

    T0 = Function(model.V2)  # function to store the solution

    PETSc.Sys.Print(
        f"Calculating initial temperature from initial vel....., "
        f"local time: {time.strftime('%H:%M:%S', time.localtime())}"
    )
    solve(a == L, T0, nullspace=VectorSpaceBasis(constant=True, comm=COMM_WORLD))

    # ocean temperature perturbation
    T0_c = 1.0
    c0 = 0.01
    c1 = 4
    c2 = 81
    x_0 = 3.5
    y_2 = 0.5
    T0_p = Function(model.V2).interpolate(
        c0 * cos(math.pi * model.y / 2) * exp(-c1 * (model.x - x_0) ** 2) * exp(-c2 * (model.y - y_2) ** 2)
    )

    model.Ta_.interpolate(T0_c + T0)
    model.To_.interpolate(T0_c + T0 + T0_p)

    # Find ua_sol using model's HH solver
    model.div_u.assign(Function(model.V2).interpolate(div(model.ua_)))
    model.solver_q.solve()
    model.ua_sol_.assign(model.ua_ - Function(model.V1).interpolate(grad(model.q)))