import matplotlib.pyplot as plt
import matplotlib.animation as mpla
import numpy as np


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
        "ua_x" : 0,
        "ua_y" : 0,
        "ua_sol_x" : 0,
        "ua_sol_y" : 0,
        "ta" : 0,
        "uo_x" : 0,
        "uo_y" : 0,
        "to" : 0,
        "p" : 0
    }

    for i in range(0, 4751, 5):
        data = load_data(results_dir, experiment_name, i)
        maxima["ua_x"] = max(maxima["ua_x"], max(np.abs(data["ua_x"])))
        maxima["ua_y"] = max(maxima["ua_x"], max(np.abs(data["ua_y"])))
        maxima["ua_sol_x"] = max(maxima["ua_x"], max(np.abs(data["ua_sol_x"])))
        maxima["ua_sol_y"] = max(maxima["ua_x"], max(np.abs(data["ua_sol_y"])))
        maxima["uo_x"] = max(maxima["ua_x"], max(np.abs(data["uo_x"])))
        maxima["uo_y"] = max(maxima["ua_x"], max(np.abs(data["uo_y"])))
        maxima["ta"] = max(maxima["ta"], max(np.abs(data["ta"])))
        maxima["to"] = max(maxima["to"], max(np.abs(data["to"])))
        maxima["p"] = max(maxima["p"], max(np.abs(data["p"])))



# Some abstraction with regards to what to load...
results_dir = "./gs_results_npy"
experiment_name = "hires_64_-10_-0.1"

# Below is a visualisation of the fields
fig = plt.figure(figsize=(15, 10))
axs = fig.subplots(nrows=4, ncols=2)
fig.tight_layout()

def plot_next_state(frame, results_dir, experiment_name):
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

    axs[0, 0].contourf(data["points_x"], data["points_y"], data["ua_x"], levels=50)
    axs[0, 1].contourf(data["points_x"], data["points_y"], data["ua_y"], levels=50)
    axs[1, 0].contourf(data["points_x"], data["points_y"], data["uo_x"], levels=50)
    axs[1, 1].contourf(data["points_x"], data["points_y"], data["uo_y"], levels=50)
    axs[2, 0].contourf(data["points_x"], data["points_y"], data["ta"], levels=50)
    axs[2, 1].contourf(data["points_x"], data["points_y"], data["to"], levels=50)
    axs[3, 0].contourf(data["points_x"], data["points_y"], data["p"], levels=50)
    axs[3, 1].contourf(data["points_x"], data["points_y"], np.sqrt(data["ua_sol_x"]**2 + data["ua_sol_y"]**2), levels=50)

    axs[0, 0].set_title("Zonal Velocity in Atmosphere")
    axs[0, 1].set_title("Meridional Velocity in Atmosphere")
    axs[1, 0].set_title("Zonal Velocity in Ocean")
    axs[1, 1].set_title("Meridional Velocity in Ocean")
    axs[2, 0].set_title("Temperature in Atmosphere")
    axs[2, 1].set_title("Temperature in Ocean")
    axs[3, 0].set_title("Pressure in Ocean")
    axs[3, 1].set_title("Magnitude of divergence free component of velocity in Atmosphere")


# Some abstraction with regards to what to load...
results_dir = "./gs_results_npy"
experiment_name = "hires_64_-10_-0.1"

# Below is a visualisation of the fields
fig = plt.figure(figsize=(15, 10))
axs = fig.subplots(nrows=4, ncols=2)
fig.tight_layout()

anim = mpla.FuncAnimation(
    fig, plot_next_state, frames=range(0, 4751, 5), init_func=(lambda: None), 
    fargs=(results_dir, experiment_name)
)
anim.save("test_anim.mp4", fps=30)
