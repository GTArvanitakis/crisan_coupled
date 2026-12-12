import numpy as np
import matplotlib.pyplot as plt

def load_data(results_dir, experiment_name, timestep):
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
    
    return {
        "points_x" : points_x,
        "points_y" : points_y,
        "ua_x" : ua_x,
        "ua_y" : ua_y,
        "ua_sol_x" : ua_sol_x,
        "ua_sol_y" : ua_sol_y,
        "ta" : ta,
        "uo_x" : uo_x,
        "uo_y" : uo_y,
        "to" : to,
        "p" : p
    }

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in [
        "hires_64_-10_0",
        "hires_64_-10_-0.025", 
        "hires_64_-10_-0.05", 
        "hires_64_-10_-0.075", 
        "hires_64_-10_-0.1",
        "hires_64_-7.5_-0.1",
        "hires_64_-5_-0.1", 
        "hires_64_-2.5_-0.1", 
        "hires_64_0_-0.1"
    ]
]
suptitle_names = [
    r"$\gamma$ = -10, $\sigma$ = 0", 
    r"$\gamma$ = -10, $\sigma$ = -0.025", 
    r"$\gamma$ = -10, $\sigma$ = -0.05", 
    r"$\gamma$ = -10, $\sigma$ = -0.075",
    r"$\gamma$ = -10, $\sigma$ = -0.1",
    r"$\gamma$ = -7.5, $\sigma$ = -0.1",
    r"$\gamma$ = -5, $\sigma$ = -0.1",
    r"$\gamma$ = -2.5, $\sigma$ = -0.1",
    r"$\gamma$ = 0, $\sigma$ = -0.1",
]

fig_full = plt.figure(layout='constrained', figsize=(45, 24))
guide_fig, fig = fig_full.subfigures(nrows=1, ncols=2, width_ratios=[5, 40])
fig0, fig1, fig2, fig3 = fig.subfigures(nrows=1, ncols=4)

# Atmosphere Velocity
subfigs = fig0.subfigures(nrows=9, ncols=1)
fig0.suptitle("Atmosphere Velocity Magnitude", fontsize="26")
for i in range(9):
    print(f"Atmosphere Velocity {i}")
    ax = subfigs[i].subplots()
    cf = ax.contourf(
    data[i]["points_x"], data[i]["points_y"], np.sqrt(data[i]["ua_x"]**2 + data[i]["ua_y"]**2), 
    levels=50, vmin=-0.8, vmax=0.8, cmap="bwr"
)
    cf.set_edgecolor("face")
    subfigs[i].colorbar(cf)
    subfigs[i].suptitle(suptitle_names[i])


# Ocean Velocity
subfigs = fig2.subfigures(nrows=9, ncols=1)
fig2.suptitle("Ocean Velocity Magnitude", fontsize="26")
for i in range(9):
    print(f"Ocean Velocity {i}")
    ax = subfigs[i].subplots()
    cf = ax.contourf(
    data[i]["points_x"], data[i]["points_y"], np.sqrt(data[i]["uo_x"]**2 + data[i]["uo_y"]**2), 
    levels=50, vmin=-0.4, vmax=0.4, cmap="bwr_r"
)
    cf.set_edgecolor("face")
    subfigs[i].colorbar(cf)
    subfigs[i].suptitle(suptitle_names[i])


# Atmosphere Temperature
subfigs = fig1.subfigures(nrows=9, ncols=1)
fig1.suptitle("Atmosphere Temperature", fontsize="26")
for i in range(9):
    print(f"Atmosphere Temperature {i}")
    ax = subfigs[i].subplots()
    cf = ax.contourf(
    data[i]["points_x"], data[i]["points_y"], data[i]["ta"], 
    levels=50, vmin=0.99, vmax=1.01, cmap="bwr"
)
    cf.set_edgecolor("face")
    subfigs[i].colorbar(cf)
    subfigs[i].suptitle(suptitle_names[i])


# Ocean
subfigs = fig3.subfigures(nrows=9, ncols=1)
fig3.suptitle("Ocean Temperature", fontsize="26")
for i in range(9):
    print(f"Ocean Temperature {i}")
    ax = subfigs[i].subplots()
    cf = ax.contourf(
    data[i]["points_x"], data[i]["points_y"], data[i]["to"], 
    levels=50, vmin=0.99, vmax=1.01, cmap="bwr"
)
    cf.set_edgecolor("face")
    subfigs[i].colorbar(cf)
    subfigs[i].suptitle(suptitle_names[i])

# fig.suptitle(r"Varying The Coupling Parameters", fontsize='40')


guide_fig.text(
    0.5, 0.93, r"OCEAN $\rightarrow$ ATMOSPHERE ONLY", 
    fontsize="20", horizontalalignment='center', verticalalignment='center'
)
guide_fig.text(
    0.5, 0.48, "FULLY COUPLED MODEL",
    fontsize="20", horizontalalignment='center', verticalalignment='center'
)
guide_fig.text(
    0.5, 0.05, r"ATMOSPHERE $\rightarrow$ OCEAN ONLY", 
    fontsize="20", horizontalalignment='center', verticalalignment='center'
)

guide_fig.text(
    0.45, 0.265, r"Increasing OC to ATM coupling $\rightarrow$",
    fontsize="20", horizontalalignment='center', verticalalignment='center',
    rotation=90
)

guide_fig.text(
    0.45, 0.71, r"$\leftarrow$ Increasing ATM to OC coupling",
    fontsize="20", horizontalalignment='center', verticalalignment='center',
    rotation=90
)

import matplotlib.lines as lines
guide_fig.add_artist(lines.Line2D([0.5, 0.5], [0.10, 0.43], linewidth=3, color="black"))
guide_fig.add_artist(lines.Line2D([0.5, 0.5], [0.53, 0.88], linewidth=3, color="black"))

fig_full.savefig("poster_plot.pdf")
fig_full.savefig("poster_plot.png")
del fig