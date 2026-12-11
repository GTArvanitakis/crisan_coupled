import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
np.set_printoptions(legacy='1.25') # avoid printing np.float64
from firedrake import *
from firedrake.petsc import PETSc

import equations


class deterministic_model():

    def __init__(
            self,
            res, dt, file_name,
            Lx, Ly,
            Ro, C_a, vis_a, diff_a,
            vis_o, diff_o,
            gamma, sigma,
            t_end,
            export_int,
            s_params
    ):
        # Parameters
        self.res = res
        self.Lx = Lx
        self.Ly = Ly
        self.dt = dt
        self.file_name = file_name
        self.Ro_a = Ro
        self.Ro_o = Ro
        self.C_a = C_a
        self.vis_a = vis_a
        self.diff_a = diff_a
        self.vis_o = vis_o
        self.diff_o = diff_o
        self.gamma = gamma
        self.sigma = sigma
        self.export_int = export_int
        self.s_params = s_params
        PETSc.Sys.Print(
            f"Simulation parameters: "
            f"Resolution = {self.res}, "
            f"Dt = {self.dt}, "
            f"eddy viscosity = {self.vis_a}, "
            f"diffusion coef. = {self.diff_a}, "
            f"coup. coef. sigma = {self.sigma}, "
            f"coup. coef. gamma = {self.gamma}"
        )


        # Mesh
        self.Nx = 7*res
        self.Ny = res
        self.mesh = PeriodicRectangleMesh(self.Nx, self.Ny, self.Lx, self.Ly, direction="x")
        self.mesh.name = "mesh_128"
        self.x, self.y = SpatialCoordinate(self.mesh)

        # Point evaluation for further data processing
        points_x, points_y = np.meshgrid(
            np.linspace(0, self.Lx, self.Nx+1, endpoint=True),
            np.linspace(0, self.Ly, self.Ny+1, endpoint=True),
            indexing='xy'
        )
        np.save(
            f"{self.file_name}_evaluation_points_x.npy",
            points_x
        )
        np.save(
            f"{self.file_name}_evaluation_points_y.npy",
            points_y
        )
        points_x = points_x.flatten()
        points_y = points_y.flatten()
        points = np.array([
            [points_x[i], points_y[i]] for i in range(len(points_x))
        ])
        print(points)

        self.point_eval = PointEvaluator(self.mesh, points)

        # Function Spaces
        self.V0 = FunctionSpace(self.mesh, "DG", 0)
        self.V1 = VectorFunctionSpace(self.mesh, "CG", 1)
        self.V2 = FunctionSpace(self.mesh, "CG", 1)
        self.V3 = FunctionSpace(self.mesh, "CG", 2)
        self.V4 = VectorFunctionSpace(self.mesh, "CG", 2, variant='alfeld')  # barycentric refinement
        self.V5 = FunctionSpace(self.mesh, "DG", 1, variant='alfeld')

        # Mixed finite element spaces for atm and oc solvers
        self.Z1 = self.V1 * self.V2  # functions for the atm. model
        self.Z2 = self.V4 * self.V5 * self.V2  # functions for the ocean model

        # Model State
        self.ua_      = Function(self.V1)  # on a normal mesh
        self.ua_sol_  = Function(self.V1)  # divergence-free part
        self.uo_      = Function(self.V4)  # on a bary split macro element
        self.Ta_      = Function(self.V2)
        self.To_      = Function(self.V2)
        self.p_       = Function(self.V5)  # pressure variable
        self.div_u    = Function(self.V2)  # Used by the helmholtz solver.

        self.ua_sol_.rename("ua_sol")
        self.p_.rename("ocean_pressure")
        self.To_.rename("ocean_temperature")
        self.Ta_.rename("atm_temperature")
        self.ua_.rename("atm_velocity")
        self.uo_.rename("ocean_velocity")

        # Solver solution functions (n+1 state during solution)
        self.w1 = Function(self.Z1)
        self.q = Function(self.V3)
        self.ua_sol = Function(self.V1)
        self.w2 = Function(self.Z2)

        # Atmospheric PROBLEM
        ua, Ta = split(self.w1)
        va, phi_a = TestFunctions(self.Z1)

        bc1 = [DirichletBC(self.Z1.sub(0).sub(1), Constant(0.0), (3, 4))]  # no penetration bc

        prob1 = NonlinearVariationalProblem(
            equations.atmo_momentum_equation(
                va,
                ua, self.ua_,
                Ta, self.Ta_,
                self.Ro_a, self.C_a, self.vis_a,
                self.dt
            ) +
            equations.atmo_temperature_equation(
                phi_a,
                ua, self.ua_,
                Ta, self.Ta_,
                self.To_,
                self.diff_a,
                self.gamma,
                self.dt
            ), self.w1, bcs=bc1
        )

        # Helmholtz PROBLEM
        q_trial = TrialFunction(self.V3)
        psi = TestFunction(self.V3)

        Aq = -inner(grad(q_trial), grad(psi)) * dx
        Lq = self.div_u * psi * dx

        prob_q = LinearVariationalProblem(Aq, Lq, self.q)

        # Ocean PROBLEM
        uo, p, To = split(self.w2)
        vo, eta, phi_o = TestFunctions(self.Z2)
        ua_sol = Function(self.V1)

        bc2 = [DirichletBC(self.Z2.sub(0).sub(1), Constant(0.0), (3, 4))]  # no penetration bc
        ns_ocean = MixedVectorSpaceBasis(
            self.Z2, [self.Z2.sub(0), VectorSpaceBasis(constant=True, comm=COMM_WORLD), self.Z2.sub(2)]
        )

        prob2 = NonlinearVariationalProblem(
            equations.oc_momentum_equation(
                vo,
                uo, self.uo_,
                ua_sol, self.ua_sol_,
                p,
                self.Ro_o, vis_o,
                sigma,
                self.dt
            ) +
            equations.oc_incompressibility(
                eta, uo, self.dt
            ) +
            equations.oc_temperature_equation(
                phi_o,
                uo, self.uo_,
                To, self.To_,
                diff_o,
                self.dt
            ), self.w2, bcs=bc2
        )

        # SOLVERS
        self.atm_solver = NonlinearVariationalSolver(prob1, solver_parameters=self.s_params)
        self.solver_q = LinearVariationalSolver(prob_q, nullspace=VectorSpaceBasis(constant=True, comm=COMM_WORLD))
        self.oc_solver = NonlinearVariationalSolver(prob2, nullspace=ns_ocean, solver_parameters=s_params)

        # Output files
        self.outfile = VTKFile(f"{self.file_name}.pvd")
        self.data_file = f"{self.file_name}_data.txt"
        self.KE = []

        # Time
        self.t = 0.0
        self.t_end = t_end
        self.i = 0


    def save_and_dia(self):
        PETSc.Sys.Print(f"Exporting data: Iteration i = {self.i}, Time t = {self.t}.")
        # VTK visualisation
        self.outfile.write(
            self.ua_, self.Ta_, self.ua_sol_, self.uo_, self.p_, self.To_,
            time=self.t
        )

        # Save point-evaluated data
        np.save(
            f"{self.file_name}_ua_{self.i}.npy",
            self.point_eval.evaluate(self.ua_)
        )
        np.save(
            f"{self.file_name}_Ta_{self.i}.npy",
            self.point_eval.evaluate(self.Ta_)
        )
        np.save(
            f"{self.file_name}_ua_sol_{self.i}.npy",
            self.point_eval.evaluate(self.ua_sol)
        )
        np.save(
            f"{self.file_name}_uo_{self.i}.npy",
            self.point_eval.evaluate(self.uo_)
        )
        np.save(
            f"{self.file_name}_p_{self.i}.npy",
            self.point_eval.evaluate(self.p_)
        )
        np.save(
            f"{self.file_name}_To_{self.i}.npy",
            self.point_eval.evaluate(self.To_)
        )

        energy_ = 0.5 * (norm(self.ua_) ** 2)
        self.KE.append(round(energy_, 6))
        with open(self.data_file, 'w') as kin:
            print(f'KE = {self.KE}', file = kin)

    def checkpoint(self):
        h5_file = f"{self.file_name}_model_state_{self.i}.h5"
        PETSc.Sys.Print(f'Saving the fields at t={round(self.t, 4)} into the .h5 file')
        with CheckpointFile(h5_file, 'w') as afile:
            afile.save_mesh(self.mesh)
            afile.save_function(self.ua_)
            afile.save_function(self.Ta_)
            afile.save_function(self.uo_)
            afile.save_function(self.To_)
            afile.save_function(self.p_)

    def run(self):
        self.save_and_dia()
        self.checkpoint()
        # self.i = 0
        while round(self.t, 4) <= self.t_end:
            self.t += self.dt
            self.i += 1
            PETSc.Sys.Print(f"[{self.file_name}] Iteration i = {self.i}, Time t = {self.t}.")

            # Solve ATM
            PETSc.Sys.Print(f"Solving Atmosphere")
            self.atm_solver.solve()
            ua, Ta = self.w1.subfunctions

            # Solve HH for ua_sol
            PETSc.Sys.Print(f"Computing ua_sol")
            self.div_u.assign(Function(self.V2).interpolate(div(ua)))
            self.solver_q.solve()
            self.ua_sol.assign(ua - Function(self.V1).interpolate(grad(self.q)))

            # solve ocean model
            PETSc.Sys.Print(f"Solving ocean")
            self.oc_solver.solve()
            uo, p, To = self.w2.subfunctions

            # Save new state to become the new model state
            self.p_.assign(p)
            self.ua_.assign(ua)
            self.Ta_.assign(Ta)
            self.uo_.assign(uo)
            self.To_.assign(To)
            self.ua_sol_.assign(self.ua_sol)

            # Compute diagnostics and save model state
            # Also save checkpoint
            if self.i % self.export_int == 0:
                self.save_and_dia()
                self.checkpoint()
