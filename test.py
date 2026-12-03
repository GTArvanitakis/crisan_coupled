from deterministic import deterministic_model
import init_conds

test = deterministic_model(
    res=64,
    dt=0.02,
    file_name="hires_64",
    Lx=7, Ly=1,
    Ro=0.3,
    C_a=0.02,
    vis_a=1/(4*10**4),
    diff_a=1/(4*10**4),
    vis_o=1/(4*10**4),
    diff_o=1/(4*10**4),
    gamma=-10,
    sigma=-0.1,
    t_end=0,
    export_int=5,
    s_params={
        "snes_monitor": None,
        "ksp_monitor": None,
        "ksp_converged_reason": None,
        "snes_converged_reason": None,
    }
)

init_conds.sharma_korn_init_conditions(test)
test.run()