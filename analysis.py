import matplotlib.pyplot as plt
import numpy as np

"""
Feel free to modify this file to perform your turbulence analysis
"""

"""
This is an 
"""

# (Non-Dimensional) Points where the data is evaluated
# In mesh grid format
points_x = np.load("./results/hires_64_evaluation_points_x.npy")
points_y = np.load("./results/hires_64_evaluation_points_y.npy")

# Atmospheric velocity
ua = np.load("./results/hires_64_ua_i_0.npy")
ua_x = ua[:, 0].reshape(points_x.shape)
ua_y = ua[:, 1].reshape(points_x.shape)
# Divergence-free part of atmospheric velocity
ua_sol = np.load("./results/hires_64_ua_sol_i_0.npy")
ua_sol_x = ua_sol[:, 0].reshape(points_x.shape)
ua_sol_y = ua_sol[:, 1].reshape(points_x.shape)
# Atmosphere temperature
ta = np.load("./results/hires_64_Ta_i_0.npy").reshape(points_x.shape)
# Ocean velocity
uo = np.load("./results/hires_64_uo_i_0.npy")
uo_x = uo[:, 0].reshape(points_x.shape)
uo_y = uo[:, 1].reshape(points_x.shape)
# Ocean temperature
to = np.load("./results/hires_64_To_i_0.npy").reshape(points_x.shape)
# Ocean pressure
p = np.load("./results/hires_64_p_i_0.npy").reshape(points_x.shape)


"""
Below is an example visualisation of the loaded data
"""

# Visualise the fields
fig = plt.figure(figsize=(15, 10))
axs = fig.subplots(nrows=4, ncols=2)

axs[0, 0].contourf(points_x, points_y, ua_x, levels=50)
axs[0, 1].contourf(points_x, points_y, ua_y, levels=50)
axs[1, 0].contourf(points_x, points_y, uo_x, levels=50)
axs[1, 1].contourf(points_x, points_y, uo_y, levels=50)
axs[2, 0].contourf(points_x, points_y, ta, levels=50)
axs[2, 1].contourf(points_x, points_y, to, levels=50)
axs[3, 0].contourf(points_x, points_y, p, levels=50)
axs[3, 1].contourf(points_x, points_y, np.sqrt((ua_sol_x + ua_sol_y)**2), levels=50)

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
