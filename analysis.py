import matplotlib.pyplot as plt
import numpy as np

"""
Feel free to modify this file to perform your turbulence analysis 
(or anything else you might come up with!)

I have run the model, saving the data every 5 timesteps up to t=95.
That is because, I wasn't sure how long it would take to achieve 
statistical stationarity.

The following The combinations of sigmas and gammas to use

```
gamma_sigmas = [
    [0,0],        # No coupling
    [-10, -0.1],  # Full coupling (ATM <--> OC)
    [-10, 0],     # Gamma only:   (ATM -> OC)
    [0, -0.1],    # Sigma only:   (OC  -> ATM)
]
```

# The rest of the parameters used are as follows

```
hires_models = [
    deterministic_model(
        res=64,              # Resolution used: half way between coarse and fine model on the paper
        dt=0.02,             # Adjusted time-step (about 16 minutes).
        file_name=f"{results_dir}/hires_64_{gamma}_{sigma}",
        Lx=7, Ly=1,          # Lengths of Basin 
        Ro=0.3,              # Rossby Number (Same fot ocean and atmosphere)
        C_a=0.02,            # C^a (... another dimensionless constant for atmosphere)
        vis_a=1/(4*10**4),   # Eddy viscosity and diffusivity are the same
        diff_a=1/(4*10**4),  # but changed to reflect the change on time-step.
        vis_o=1/(4*10**4),
        diff_o=1/(4*10**4),
        gamma=gamma,
        sigma=sigma,
        t_end=95.01,         # Timestep to end (slightly more than 95.01 to ensure I actually run and sae t=95)
        export_int=5,        # "Export Interval", every how often to save data, and the model state
    )
    for gamma, sigma in gamma_sigmas
]
```

To export the data into a numpy format, I had to export it from Firedrake,
which means I had to perform Point Evaluation. This is because in FE we usually
don't store the solution at specific points like we do in Finite Differences 
(i.e. in the Numerics Module)

More into here: https://www.firedrakeproject.org/point-evaluation.html

Below you will find an example which loads the data of the coupled model
at timestep 3000 (that is t = 60), and plots the fields.

The zeroth timesteps always stores the initial conditions.
"""

# Some abstraction with regards to what to load...
results_dir = "./gs_results_npy"
experiment_name = "hires_64_-10_-0.1"
timestep = 3000

# Points where the data is evaluated in mesh_grid format
points_x = np.load(f"{results_dir}/{experiment_name}_evaluation_points_x.npy")
points_y = np.load(f"{results_dir}/{experiment_name}_evaluation_points_y.npy")

# Atmospheric velocity (the two components)
ua = np.load(f"{results_dir}/{experiment_name}_ua_{timestep}.npy")
ua_x = ua[:, 0].reshape(points_x.shape)
ua_y = ua[:, 1].reshape(points_x.shape)

# Divergence-free part of atmospheric velocity (the two components)
ua_sol = np.load(f"{results_dir}/{experiment_name}_ua_sol_{timestep}.npy")
ua_sol_x = ua_sol[:, 0].reshape(points_x.shape)
ua_sol_y = ua_sol[:, 1].reshape(points_x.shape)

# Atmosphere temperature
ta = np.load(f"{results_dir}/{experiment_name}_Ta_{timestep}.npy").reshape(points_x.shape)

# Ocean velocity (the two components)
uo = np.load(f"{results_dir}/{experiment_name}_uo_{timestep}.npy")
uo_x = uo[:, 0].reshape(points_x.shape)
uo_y = uo[:, 1].reshape(points_x.shape)

# Ocean temperature
to = np.load(f"{results_dir}/{experiment_name}_To_{timestep}.npy").reshape(points_x.shape)

# Ocean pressure
p = np.load(f"{results_dir}/{experiment_name}_p_{timestep}.npy").reshape(points_x.shape)


# Below is a visualisation of the fields
fig = plt.figure(figsize=(15, 10))
axs = fig.subplots(nrows=4, ncols=2)

axs[0, 0].contourf(points_x, points_y, ua_x, levels=50)
axs[0, 1].contourf(points_x, points_y, ua_y, levels=50)
axs[1, 0].contourf(points_x, points_y, uo_x, levels=50)
axs[1, 1].contourf(points_x, points_y, uo_y, levels=50)
axs[2, 0].contourf(points_x, points_y, ta, levels=50)
axs[2, 1].contourf(points_x, points_y, to, levels=50)
axs[3, 0].contourf(points_x, points_y, p, levels=50)
axs[3, 1].contourf(points_x, points_y, np.sqrt(ua_sol_x**2 + ua_sol_y**2), levels=50)

axs[0, 0].set_title("Zonal Velocity in Atmosphere")
axs[0, 1].set_title("Meridional Velocity in Atmosphere")
axs[1, 0].set_title("Zonal Velocity in Ocean")
axs[1, 1].set_title("Meridional Velocity in Ocean")
axs[2, 0].set_title("Temperature in Atmosphere")
axs[2, 1].set_title("Temperature in Ocean")
axs[3, 0].set_title("Pressure in Ocean")
axs[3, 1].set_title("Magnitude of divergence free component of velocity in Atmosphere")

fig.tight_layout()

plt.show()
