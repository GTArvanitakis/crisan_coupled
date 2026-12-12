#%%
import matplotlib.pyplot as plt
import matplotlib.animation as mpla
import matplotlib
matplotlib.rc('text', usetex=True)
matplotlib.rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
import numpy as np

# %%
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


def get_maxima(results_dir, experiment_name):
    print("Computing Maxima")
    
    maxima = {
        "ua_x" : (+np.inf, -np.inf),
        "ua_y" : (+np.inf, -np.inf),
        "ua_sol_x" : (+np.inf, -np.inf),
        "ua_sol_y" : (+np.inf, -np.inf),
        "ta" : (+np.inf, -np.inf),
        "uo_x" : (+np.inf, -np.inf),
        "uo_y" : (+np.inf, -np.inf),
        "to" : (+np.inf, -np.inf),
        "p" : (+np.inf, -np.inf)
    }

    for i in range(0, 4751, 5):
        print(f"[Maxima] Iteration {i}")
        data = load_data(results_dir, experiment_name, i)
        maxima["ua_x"] = (
            min(maxima["ua_x"][0], np.min(data["ua_x"])),
            max(maxima["ua_x"][1], np.max(data["ua_x"]))
        )
        maxima["ua_y"] = (
            min(maxima["ua_y"][0], np.min(data["ua_y"])),
            max(maxima["ua_y"][1], np.max(data["ua_y"]))
        )
        maxima["ua_sol_x"] = (
            min(maxima["ua_sol_x"][0], np.min(data["ua_sol_x"])),
            max(maxima["ua_sol_x"][1], np.max(data["ua_sol_x"]))
        )
        maxima["ua_sol_y"] = (
            min(maxima["ua_sol_y"][0], np.min(data["ua_sol_y"])),
            max(maxima["ua_sol_y"][1], np.max(data["ua_sol_y"]))
        )
        maxima["uo_x"] = (
            min(maxima["uo_x"][0], np.min(data["uo_x"])),
            max(maxima["uo_x"][1], np.max(data["uo_x"]))
        )
        maxima["uo_y"] = (
            min(maxima["uo_x"][0], np.min(data["uo_y"])),
            max(maxima["uo_x"][1], np.max(data["uo_y"]))
        )
        maxima["ta"] = (
            min(maxima["ta"][0], np.min(data["ta"])),
            max(maxima["ta"][1], np.max(data["ta"]))
        )
        maxima["to"] = (
            min(maxima["to"][0], np.min(data["to"])),
            max(maxima["to"][1], np.max(data["to"]))
        )
        maxima["p"] = (
            min(maxima["p"][0], np.min(data["p"])),
            max(maxima["p"][1], np.max(data["p"]))
        )

    return maxima

def velocity_plot(
    data, suptitle_names, fig, levels=200, 
    vmin_a=-0.5, vmax_a=0.5,
    vmin_o=-0.2, vmax_o=0.2
):
    fig0, fig1 = fig.subfigures(nrows=1, ncols=2)

    # Atmosphere
    subfigs = fig0.subfigures(nrows=4, ncols=1)
    for i in range(4):
        ax = subfigs[i].subplots()
        cf = ax.contourf(
        data[i]["points_x"], data[i]["points_y"], np.sqrt(data[i]["ua_x"]**2 + data[i]["ua_y"]**2), 
        levels=levels, vmin=vmin_a, vmax=vmax_a, cmap="bwr"
    )
        cf.set_edgecolor("face")
        subfigs[i].colorbar(cf)
        subfigs[i].suptitle(suptitle_names[i])

    # Ocean
    subfigs = fig1.subfigures(nrows=4, ncols=1)
    for i in range(4):
        ax = subfigs[i].subplots()
        cf = ax.contourf(
        data[i]["points_x"], data[i]["points_y"], np.sqrt(data[i]["uo_x"]**2 + data[i]["uo_y"]**2), 
        levels=levels, vmin=vmin_o, vmax=vmax_o, cmap="bwr_r"
    )
        cf.set_edgecolor("face")
        subfigs[i].colorbar(cf)
        subfigs[i].suptitle(suptitle_names[i])

    fig0.suptitle("Atmosphere", fontsize="xx-large")
    fig1.suptitle("Ocean", fontsize="xx-large")

def temperature_plot(data, suptitle_names, fig, levels=200, 
    vmin_a=0.99, vmax_a=1.01,
    vmin_o=0.99, vmax_o=1.01
):
    fig0, fig1 = fig.subfigures(nrows=1, ncols=2)

    # Atmosphere
    subfigs = fig0.subfigures(nrows=4, ncols=1)
    for i in range(4):
        ax = subfigs[i].subplots()
        cf = ax.contourf(
        data[i]["points_x"], data[i]["points_y"], data[i]["ta"], 
        levels=levels, vmin=vmin_a, vmax=vmax_a, cmap="bwr"
    )
        cf.set_edgecolor("face")
        subfigs[i].colorbar(cf)
        subfigs[i].suptitle(suptitle_names[i])

    # Ocean
    subfigs = fig1.subfigures(nrows=4, ncols=1)
    for i in range(4):
        ax = subfigs[i].subplots()
        cf = ax.contourf(
        data[i]["points_x"], data[i]["points_y"], data[i]["to"], 
        levels=levels, vmin=vmin_o, vmax=vmax_o, cmap="bwr"
    )
        cf.set_edgecolor("face")
        subfigs[i].colorbar(cf)
        subfigs[i].suptitle(suptitle_names[i])

    fig0.suptitle("Atmosphere", fontsize="xx-large")
    fig1.suptitle("Ocean", fontsize="xx-large")

# %%
# print(get_maxima("./gs_results_npy", "hires_64_-10_-0.1"))

# %% 

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_0_0", "hires_64_0_-0.1", "hires_64_-10_0", "hires_64_-10_-0.1"]
]
suptitle_names = ["No Coupling", r"Atmosphere to Ocean $\downarrow$", r"Ocean to Atmosphere $\uparrow$", r"Full Coupling $\uparrow\downarrow$"]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(10, 10))
subfigs = fig.subfigures(nrows=4, ncols=1)
for i in range(4):
    ax = subfigs[i].subplots()
    cf = ax.contourf(
        data[i]["points_x"], data[i]["points_y"], np.sqrt(data[i]["ua_x"]**2 + data[i]["ua_y"]**2), 
        levels=200, vmin=-0.8, vmax=0.8, cmap="bwr"
    )
    cf.set_edgecolor("face")
    subfigs[i].colorbar(cf)
    subfigs[i].suptitle(suptitle_names[i])

fig.suptitle("Magnitude of Velocity", fontsize='xx-large')
fig.savefig("test.pdf")
del fig

# %%

# Temperatures in both Ocean and Atmosphere

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_0_0", "hires_64_0_-0.1", "hires_64_-10_0", "hires_64_-10_-0.1"]
]
suptitle_names = ["No Coupling", r"Atmosphere to Ocean $\downarrow$", r"Ocean to Atmosphere $\uparrow$", r"Full Coupling $\uparrow\downarrow$"]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
temperature_plot(data, suptitle_names, fig, levels=50)
fig.suptitle("Temperatures", fontsize='xx-large')
fig.savefig("Temperatures.pdf")
del fig

# %%

# Velocity Magnitudes in both ocean and Atmosphere

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_0_0", "hires_64_0_-0.1", "hires_64_-10_0", "hires_64_-10_-0.1"]
]
suptitle_names = ["No Coupling", r"Atmosphere to Ocean Coupling $\downarrow$", r"Ocean to Atmosphere Coupling $\uparrow$", r"Full Coupling $\uparrow\downarrow$"]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
velocity_plot(data, suptitle_names, fig, levels=50)
fig.suptitle("Velocity Magnitudes", fontsize='xx-large')
fig.savefig("velocity_magnitudes.pdf")
del fig


# %%

# Velocity Magnitudes in both ocean and Atmosphere vary sigma

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_-10_-0.025", "hires_64_-10_-0.05", "hires_64_-10_-0.075", "hires_64_-10_-0.1"]
]
suptitle_names = [
    r"$\sigma$ = -0.025", 
    r"$\sigma$ = -0.05",
    r"$\sigma$ = -0.075", 
    r"$\sigma$ = -0.1"
]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
velocity_plot(data, suptitle_names, fig, levels=50)
fig.suptitle(r"Velocity Magnitudes ($\gamma$ = -10)", fontsize='xx-large')
fig.savefig("velocity_magnitudes_varysigma.pdf")
del fig

# %%

# Velocity Magnitudes in both ocean and Atmosphere vary gamma

timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_-2.5_-0.1", "hires_64_-5_-0.1", "hires_64_-7.5_-0.1", "hires_64_-10_-0.1"]
]
suptitle_names = [
    r"$\gamma$ = -2.5", 
    r"$\gamma$ = -5", 
    r"$\gamma$ = -7.5", 
    r"$\gamma$ = -10"
]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
velocity_plot(data, suptitle_names, fig, levels=50)
fig.suptitle(r"Velocity Magnitudes ($\sigma$ = -0.1)", fontsize='xx-large')
fig.savefig("velocity_magnitudes_varygamma.pdf")

velocity_plot(data, suptitle_names, fig)
del fig
# %%

# Temperatures in both ocean and atmosphere vary sigma
timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_-10_-0.025", "hires_64_-10_-0.05", "hires_64_-10_-0.075", "hires_64_-10_-0.1"]
]
suptitle_names = [
    r"$\sigma$ = -0.025", 
    r"$\sigma$ = -0.05",
    r"$\sigma$ = -0.075", 
    r"$\sigma$ = -0.1"
]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
temperature_plot(data, suptitle_names, fig, levels=50)
fig.suptitle(r"Temperatures ($\gamma$ = -10)", fontsize='xx-large')
fig.savefig("temps_varysigma.pdf")
del fig

# %%

# Temperatures in both ocean and atmosphere vary gamma
timestep = 3000
data = [
    load_data("./gs_results_npy", name, timestep) 
    for name in ["hires_64_-2.5_-0.1", "hires_64_-5_-0.1", "hires_64_-7.5_-0.1", "hires_64_-10_-0.1"]
]
suptitle_names = [
    r"$\gamma$ = -2.5", 
    r"$\gamma$ = -5", 
    r"$\gamma$ = -7.5", 
    r"$\gamma$ = -10"
]
t = timestep * 0.2

fig = plt.figure(layout='constrained', figsize=(20, 10))
temperature_plot(data, suptitle_names, fig, levels=50)
fig.suptitle(r"Temperatures ($\sigma$ = -0.1)", fontsize='xx-large')
fig.savefig("temps_varygamma.pdf")
del fig
# %%
