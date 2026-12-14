from deterministic import deterministic_model
import init_conds
import os

# First make sure that the folder for storing the results
results_dir = "gs_results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir, exist_ok=True)

# The combinations of sigmas and gammas to use:
gamma_sigmas = [
    [0,0],        # No coupling
    [-10, 0],     # Sigma only: (ATM->OC)
    [0, -0.1],    # Gamma only: (OC->ATM)

    [-2.5, -0.1],
    [-5, -0.1],
    [-7.5, -0.1],
    
    [-10, -0.1],  # Full coupling

    [-10, -0.05],
    [-10, -0.075],
    [-5, -0.05],
    
    [-10, -0.025]
]

hires_models = [
    deterministic_model(
        res=64,
        dt=0.02,
        file_name=f"{results_dir}/hires_64_{gamma}_{sigma}",
        Lx=7, Ly=1,
        Ro=0.3,
        C_a=0.02,
        vis_a=1/(4*10**4),
        diff_a=1/(4*10**4),
        vis_o=1/(4*10**4),
        diff_o=1/(4*10**4),
        gamma=gamma,
        sigma=sigma,
        t_end=95.01,
        export_int=5,
        s_params={
            "snes_monitor": None,
            "ksp_monitor": None,
            "ksp_converged_reason": None,
            "snes_converged_reason": None,
        }
    )
    for gamma, sigma in gamma_sigmas
]

for model in hires_models:
    init_conds.sharma_korn_init_conditions(model)
    model.run()
