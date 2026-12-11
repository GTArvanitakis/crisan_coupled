import matplotlib.pyplot as plt
import matplotlib.animation as mpla
import numpy as np

from poster_plots import temperature_plot, velocity_plot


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


def plot_next_state(frame, results_dir, experiment_name, maxima, fig, axs):
    t = 0.02 * frame
    print(f"Frame {frame}, t = {t}")
    axs[0, 0].clear()
    axs[0, 1].clear()
    axs[1, 0].clear()
    axs[1, 1].clear()
    axs[2, 0].clear()
    axs[2, 1].clear()
    axs[3, 0].clear()
    axs[3, 1].clear()

    fig.suptitle(f"t = {round(t, 4)} time-units")

    data = load_data(results_dir, experiment_name, frame)

    axs[0, 0].contourf(data["points_x"], data["points_y"], data["ua_x"], levels=50, vmin=maxima["ua_x"][0], vmax=maxima["ua_x"][1], cmap="bwr")
    axs[0, 1].contourf(data["points_x"], data["points_y"], data["ua_y"], levels=50, vmin=maxima["ua_y"][0], vmax=maxima["ua_y"][1], cmap="bwr")
    axs[1, 0].contourf(data["points_x"], data["points_y"], data["uo_x"], levels=50, vmin=maxima["uo_x"][0], vmax=maxima["uo_x"][1], cmap="bwr")
    axs[1, 1].contourf(data["points_x"], data["points_y"], data["uo_y"], levels=50, vmin=maxima["uo_y"][0], vmax=maxima["uo_y"][1], cmap="bwr")
    axs[2, 0].contourf(data["points_x"], data["points_y"], data["ta"], levels=50, vmin=maxima["ta"][0], vmax=maxima["ta"][1], cmap="bwr")
    axs[2, 1].contourf(data["points_x"], data["points_y"], data["to"], levels=50, vmin=maxima["to"][0], vmax=maxima["to"][1], cmap="bwr")
    axs[3, 0].contourf(data["points_x"], data["points_y"], data["p"], levels=50, vmin=maxima["p"][0], vmax=maxima["p"][1], cmap="bwr")
    axs[3, 1].contourf(data["points_x"], data["points_y"], np.sqrt(data["ua_sol_x"]**2 + data["ua_sol_y"]**2), levels=50)

    axs[0, 0].set_title("Zonal Velocity in Atmosphere")
    axs[0, 1].set_title("Meridional Velocity in Atmosphere")
    axs[1, 0].set_title("Zonal Velocity in Ocean")
    axs[1, 1].set_title("Meridional Velocity in Ocean")
    axs[2, 0].set_title("Temperature in Atmosphere")
    axs[2, 1].set_title("Temperature in Ocean")
    axs[3, 0].set_title("Pressure in Ocean")
    axs[3, 1].set_title("Magnitude of divergence free component of velocity in Atmosphere")


def do_animations(results_dir, experiment_name):
    # Below is a visualisation of the fields
    fig = plt.figure(figsize=(15, 10))
    axs = fig.subplots(nrows=4, ncols=2)
    fig.tight_layout()

    maxima = get_maxima(results_dir, experiment_name)

    print(maxima)

    anim = mpla.FuncAnimation(
        fig, plot_next_state, frames=range(0, 4751, 5), init_func=(lambda: None), 
        fargs=(results_dir, experiment_name, maxima, fig, axs)
    )
    anim.save(f"test_anim_{experiment_name}.mp4", fps=30)
    plt.close()

# do_animations("./gs_results_npy", "hires_64_-10_-0.1")
do_animations("./gs_results_npy", "hires_64_0_-0.1")
do_animations("./gs_results_npy", "hires_64_-10_0")
do_animations("./gs_results_npy", "hires_64_0_0")


# Animate
suptitle_names = [
    r"$\sigma$ = -0.025", 
    r"$\sigma$ = -0.05",
    r"$\sigma$ = -0.075", 
    r"$\sigma$ = -0.1"
]
fig = plt.figure(layout='constrained', figsize=(20, 10))

def plot_next_frame(frame, fig, suptitle_names):
    print(f"Frame {frame}")
    fig.clear()
    data = [
        load_data("./gs_results_npy", name, frame) 
        for name in [
            "hires_64_-10_-0.025", 
            "hires_64_-10_-0.05", 
            "hires_64_-10_-0.075",
            "hires_64_-10_-0.1"
        ]
    ]
    velocity_plot(data, suptitle_names, fig, levels=50)
    fig.suptitle(
        rf"Velocity Plots ($\gamma$ = -10, t = {round(frame * 0.2)})", 
        fontsize='xx-large'
    )

anim = mpla.FuncAnimation(
    fig, plot_next_frame, frames=range(0, 4751, 5), init_func=(lambda:None),
    fargs=(fig, suptitle_names)
)
anim.save("Velocity_varysigma.mp4", fps=30)


# Animate
suptitle_names = [
    r"$\sigma$ = -0.025", 
    r"$\sigma$ = -0.05",
    r"$\sigma$ = -0.075", 
    r"$\sigma$ = -0.1"
]
fig = plt.figure(layout='constrained', figsize=(20, 10))

def plot_next_frame(frame, fig, suptitle_names):
    print(f"Frame {frame}")
    fig.clear()
    data = [
        load_data("./gs_results_npy", name, frame) 
        for name in [
            "hires_64_-10_-0.025", 
            "hires_64_-10_-0.05", 
            "hires_64_-10_-0.075",
            "hires_64_-10_-0.1"
        ]
    ]
    temperature_plot(data, suptitle_names, fig, levels=50)
    fig.suptitle(
        rf"Temperature Plots ($\gamma$ = -10, t = {round(frame * 0.2)})", 
        fontsize='xx-large'
    )

anim = mpla.FuncAnimation(
    fig, plot_next_frame, frames=range(0, 4751, 50), init_func=(lambda:None),
    fargs=(fig, suptitle_names)
)
anim.save("Temperature_varysigma.mp4", fps=10)