# A Deterministic Coupled Ocean-Atmosphere Model

<img src="poster_plot.png" alt="Poster Field PLots" width="100%"></img>
From left to right we have the magnitude of the velocity in the Atmosphere (ATM) and Ocean (OC) and the temperature deviations in ATM and OC at $t=60$. From top to bottom we increase the value of the ATM->OC coupling parameter until we reach the fully coupled model in the fifth row. Thereafter, we decrease the OC->ATM parameter. 

We make the following observations: 

1. The jet in the atmosphere is visible only when atmosphere does not influence the ocean. The (nearly steady) OC prevents the formation of large vortices in the ATM. 

2. The formation of eddies in the ATM largely corresponds to those in OC unless there is zero coupling in one direction. 

3. Decreasing OC to ATM coupling still affects the Eddy stuctures in the ocean, demonstrating the presence of higher-order interactions through the feedback loop.

#
This repository contains code for solving for following equations [Crisan et al (2023)](https://doi.org/10.1088/1361-6544/ace1ce):

```math
\begin{aligned}
    \text{Atmosphere}: \ &\frac{\partial \mathbf{u}^a}{\partial t} + (\mathbf{u}^a\cdot \nabla)\mathbf{u}^a + \frac{1}{Ro^a} \hat{\mathbf{z}} \times \mathbf{u}^a + \frac{1}{C^a} \nabla \theta^a = {\nu}^a \Delta \mathbf{u}^a, \\
        &\frac{\partial \theta^a}{\partial t} + \nabla \cdot (\mathbf{u}^a \theta^a) = \gamma(\theta^a - \theta^o) + \eta^a \Delta \theta^a,\\
    \text{Ocean}: \ &\frac{\partial \mathbf{u}^o}{\partial t} + (\mathbf{u}^o\cdot \nabla)\mathbf{u}^o + \frac{1}{Ro^o} \hat{\mathbf{z}} \times \mathbf{u}^o + \frac{1}{Ro^o} \nabla p^o = \sigma(\mathbf{u}^o - \mathbf{u}_{sol}^a) + \nu^o \Delta \mathbf{u}^o,\\
    & \nabla \cdot \mathbf{u}^o = 0,\\
    &\frac{\partial \theta^o}{\partial t} + \mathbf{u}^o \cdot \nabla \theta^o = \eta^o \Delta \theta^o,
\end{aligned}
```
where different coupling parameters $\gamma$ and $\sigma$ are tested.

The discretisation is the same used by [Sharma and Korn (2026)](https://arxiv.org/abs/2603.26693), with codebase [here](https://github.com/sharma-kk/coupled_OA_model/tree/main).

The solutions are exported in VTK format for use with paraview and in Point-Wise NumPy array using Firedrake's [PointEvaluator](https://www.firedrakeproject.org/point-evaluation.html) for plotting with Matplotlib and posprocessing with third-party tools.

Code for plotting and animating field data is also provided.

### Running the model

To run the deterministic model for different values of $\gamma$ and $\sigma$ (in parallel):
```sh
mpiexec -n [number_of_cores] python ./gamma_sigma.py
```

To make the smaller plots:
```sh
python ./plots.py
```

To make the poster plot:
```sh
python ./poster_plot.py
```

To animate the fields:
```sh
python ./animation.py
```

The simulation results will be places on a (newly created, if necessary) folder called ``gs_results``. The plots will be placed in the root directory of the repository.

### Code Structure

``deterministic.py``: This contains the main object which represents a model. The discretisation (Finite Element spaces), the model state, the solvers, the time-stepping loop, and code for exporting the fields NumPy format are located here.

``equations.py``: Contains the variational form of the equations.

``init_conds.py``: Contains the code for setting up the initial conditions.

``gamma_sigma.py``: Contains the code which runs the model for different values of $\gamma$ and $\sigma$.

``analysis.py``: Contains sample code which loads the results at a specific timestep and plots the fields.

``animation.py``: Code for animating the fields.

``plots.py``: Contains code for few interesting field plots.

``poster_plot.py``: Contains the code for generating the large field plot used in the [MFC CDT](https://www.mfccdt.ac.uk/) poster displayed on 15/12/2026.
