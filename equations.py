from firedrake import *

perp = lambda arg: as_vector((-arg[1], arg[0]))

def atmo_momentum_equation(
        va,
        ua, ua_,
        Ta, Ta_,
        Ro_a, C_a, vis_a,
        Dt,
):
    return (
        inner(ua - ua_, va)
        + Dt*0.5*(inner(dot(ua, nabla_grad(ua)), va) + inner(dot(ua_, nabla_grad(ua_)), va))
        + Dt*0.5*(1/Ro_a)*inner(perp(ua) + perp(ua_), va)
        - Dt*0.5*(1/C_a)*(Ta + Ta_)* div(va)
        + Dt *0.5 *vis_a*inner((grad(ua) + grad(ua_)), grad(va))
    ) * dx

def atmo_temperature_equation(
        phi_a,
        ua, ua_,
        Ta, Ta_,
        To_,
        diff_a,
        gamma,
        Dt
):
    # Temperature equation
    return(
        (Ta -Ta_)*phi_a
        - Dt*0.5*inner(Ta_*ua_ + Ta*ua, grad(phi_a))
        + Dt*0.5*diff_a*inner((grad(Ta) + grad(Ta_)),grad(phi_a))
        - Dt*gamma*(0.5*(Ta +Ta_) - To_)* phi_a
    ) * dx

def oc_momentum_equation(
        vo,
        uo, uo_,
        ua_sol, ua_sol_,
        p,
        Ro_o, vis_o,
        sigma,
        Dt
):
    return (
        inner(uo - uo_, vo)
        + Dt * 0.5 * (inner(dot(uo, nabla_grad(uo)), vo) + inner(dot(uo_, nabla_grad(uo_)), vo))
        + Dt * 0.5 * (1 / Ro_o) * inner(perp(uo) + perp(uo_), vo)
        - Dt * (1 / Ro_o) * p * div(vo)
        + Dt * 0.5 * vis_o * inner((grad(uo) + grad(uo_)), grad(vo))
        - Dt * 0.5 * sigma * inner((uo - ua_sol + uo_ - ua_sol_), vo)
    ) * dx

def oc_incompressibility(
        eta, uo, Dt
):
    return (Dt * div(uo) * eta) * dx

def oc_temperature_equation(
        phi_o,
        uo, uo_,
        To, To_,
        diff_o,
        Dt
):
    return (
        (To - To_) * phi_o
        + Dt * 0.5 * (inner(uo_, grad(To_)) + inner(uo, grad(To))) * phi_o
        + Dt * 0.5 * diff_o * inner((grad(To) + grad(To_)), grad(phi_o))
    )* dx