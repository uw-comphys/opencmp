.. Contains the eleventh tutorial.
.. _tutorial_11:

Tutorial 11 - Solving the k-epsilon RANS Turbulence Model (2D)
================================================================

The files for this tutorial can be found in "examples/backward_facing_step".

Governing Equations
--------------------

This tutorial demonstrates OpenCMP's high-Reynolds-number k-epsilon RANS turbulence model. The mean-flow momentum equation gains a turbulent (eddy) viscosity :math:`\nu_t` on top of the molecular kinematic viscosity :math:`\nu`, and two transport equations close the model -- turbulent kinetic energy :math:`k` and its dissipation rate :math:`\epsilon`:

.. math::
   \frac{\partial \bm{u}}{\partial t} + \bm{\nabla} \cdot \left( \bm{u} \bm{w} \right) - \bm{\nabla} \cdot \left[ 2 \left( \nu + \nu_t \right) \bm{S} \right] + \bm{\nabla} p &= \bm{f} \mbox{ in } \Omega \\
   \bm{\nabla} \cdot \bm{u} &= 0 \mbox{ in } \Omega \\
   \frac{\partial k}{\partial t} + \bm{\nabla} \cdot \left( \bm{u} k \right) - \bm{\nabla} \cdot \left[ \left( \nu + \frac{\nu_t}{\sigma_k} \right) \bm{\nabla} k \right] &= P_k - \epsilon \\
   \frac{\partial \epsilon}{\partial t} + \bm{\nabla} \cdot \left( \bm{u} \epsilon \right) - \bm{\nabla} \cdot \left[ \left( \nu + \frac{\nu_t}{\sigma_\epsilon} \right) \bm{\nabla} \epsilon \right] &= C_1 \frac{\epsilon}{k} P_k - C_2 \frac{\epsilon^2}{k}

The stress uses the same symmetric strain tensor as the turbulence production term. Here :math:`P_k = 2 \nu_t \, \bm{S} : \bm{S}` with :math:`\bm{S} = \frac{1}{2} \left( \bm{\nabla} \bm{u} + \bm{\nabla} \bm{u}^T \right)`, and the algebraic closure is :math:`\nu_t = C_\mu k^2 / \epsilon`.

The standard k-epsilon model is only valid in the fully turbulent log layer, so instead of resolving the viscous sublayer with mesh refinement, OpenCMP applies a wall function on the boundary marked ``wall``: near-wall cells get an algebraic wall-law eddy viscosity and dissipation, while velocity keeps its ordinary no-slip condition. Controlled by the ``[OTHER]`` switches ``wall_function`` and ``wall_boundary``.

Setting ``wall_treatment = integrated`` in ``[OTHER]`` replaces this default (``standard``) treatment. The first row of cells then represents a viscous/log layer: production and dissipation are averaged over its height, and in log-layer cells the wall-law shear stress is applied as a drag in place of the tangential no-slip condition. There is still no flow through the wall. It requires HDiv velocity, stationary walls and the k-based friction velocity, and has been validated for steady 2D flow only.

The example is the zero-angle backward-facing step of Driver and Seegmiller (1985), with step height :math:`H = 1` and reference velocity :math:`U_{\mathrm{ref}} = 1`. The upstream channel spans :math:`1 \le y \le 9` and expands to :math:`0 \le y \le 9` at the step, :math:`x = 0`. The inlet is at :math:`x = -6.5H` and the outlet at :math:`x = 42H`. ``wall`` covers both channel walls and the step face; ``inlet`` and ``outlet`` are the open ends.

The mesh, "backward_facing_step.msh", is a structured triangulation written directly in Gmsh format, so no geometry file is needed. It is refined beside the step face and across the separated shear layer, and its first cell row is thick enough for the wall treatment. The solve uses :math:`80{,}265` degrees of freedom.

The Main Configuration File
------------------------------

"config" uses discontinuous ``L2`` spaces for ``k`` and ``epsilon``, required by the wall treatment, with HDiv velocity at second order::

   [FINITE ELEMENT SPACE]
   elements = u       -> HDiv
              p       -> L2
              k       -> L2
              epsilon -> L2
   interpolant_order = 2

   [SOLVER]
   linearization_method = Oseen
   nonlinear_solver = NoMixing
   nonlinear_tolerance = relative -> 1e-4
                         absolute -> 1e-4
   nonlinear_max_iterations = 300
   relaxation_factors = 0.5, 0.5, 0.12, 0.26

   [OTHER]
   model = KEpsilonINS
   wall_function = True
   wall_boundary = wall
   wall_treatment = integrated

Four relaxation factors are given, one per component (:math:`\bm{u}`, :math:`p`, :math:`k`, :math:`\epsilon`). Under-relaxing keeps the segregated k-epsilon iteration from diverging while :math:`\nu_t` is still adjusting.

The Boundary and Initial Condition Configuration Files
-----------------------------------------------------------

The inlet uses the boundary layer measured at :math:`x = -4H`, stored in "inlet_profile.dat" and reflected about the centre of the upstream channel. These profiles are loaded with ``IMPORT``, which calls Python functions defined in "import_functions.py" (see :ref:`syntax`)::

   [DIRICHLET]
   u       = inlet -> IMPORT(inlet_u)
             wall  -> [0.0, 0.0]
   k       = inlet -> IMPORT(inlet_k)
   epsilon = inlet -> IMPORT(inlet_epsilon)

   [STRESS]
   u = outlet -> [0.0, 0.0]

   [NEUMANN]
   k       = outlet -> 0.0
             wall   -> 0.0
   epsilon = outlet -> 0.0
             wall   -> 0.0

The measured profile gives :math:`\overline{u'u'}` and :math:`\overline{v'v'}` but not the spanwise :math:`\overline{w'w'}`, which is taken as their mean, so :math:`k = \tfrac{3}{4} \left( \overline{u'u'} + \overline{v'v'} \right)`. The inlet dissipation is

.. math::
   \epsilon = \frac{C_\mu^{3/4} k^{3/2}}{\kappa \, \ell}, \qquad \ell = \min\left( \max(d, 0.1H), 1.5H \right),

where :math:`d` is the distance from the nearest wall, so the mixing length is limited by the incoming boundary layer thickness. Velocity uses no-slip on ``wall``; with ``wall_treatment = integrated`` this is replaced by the wall-law shear stress in cells that reach the log layer. The outlet has a "do-nothing" stress condition.

"ic_dir/ic_config" starts the whole upstream channel from the inlet profiles. Below the step corner, :math:`y < H`, the fluid starts at rest with small :math:`k` and :math:`\epsilon`::

   [KEpsilonINS]
   u       = all -> IMPORT(initial_u)
   p       = all -> 0.0
   k       = all -> IMPORT(initial_k)
   epsilon = all -> IMPORT(initial_epsilon)

Alternatively, ``auto_turbulence_inlet = <marker>`` in ``[OTHER]`` fills in inlet and initial :math:`k` and :math:`\epsilon` from a prescribed inlet velocity using a standard internal-flow estimate. Its hydraulic diameter and length-scale ratio are set by ``turbulence_hydraulic_diameter`` and ``turbulence_length_scale_ratio`` in the model configuration file. This example uses the measured profiles instead.

The Model Configuration File
--------------------------------

The kinematic viscosity gives :math:`Re_H = U_{\mathrm{ref}} H / \nu = 36{,}000`. The closure constants are listed at their default values; omitting them changes nothing::

   [PARAMETERS]
   kinematic_viscosity = all -> 2.777777777777778e-05
   c_mu = all -> 0.09
   c_1 = all -> 1.44
   c_2 = all -> 1.92
   sigma_k = all -> 1.0
   sigma_epsilon = all -> 1.3
   kappa = all -> 0.4187
   e_log = all -> 9.793

   [FUNCTIONS]
   source = u -> [0.0, 0.0]

Running the Simulation
--------------------------

From "examples/backward_facing_step", run :code:`python3 -m opencmp config`.

Since ``transient = False``, this is a steady-state solve driven by Picard (Oseen) iteration rather than time steps. The snapshot below shows the steady velocity magnitude, with surface line integral convolution to show the flow direction. It is clipped to :math:`x < 20H`; the computational domain extends to the outlet at :math:`x = 42H`. The recirculation bubble sits just downstream of the step:

.. image:: ../_static/tutorial_11.png
   :width: 700
   :align: center
   :alt: Steady-state velocity magnitude for the backward-facing-step k-epsilon solve, shown for x < 20H.

Comparison with Experiment
--------------------------

The solution is compared with the zero-angle backward-facing step experiment of Driver and Seegmiller (AIAA Journal 23(2), 1985), using the data from the `NASA Turbulence Modeling Resource <https://tmbwg.github.io/turbmodels/backstep_val.html>`_. The results below come from this example.

The first figure compares the mean streamwise velocity and the Reynolds shear stress upstream of the step (:math:`x/H = -4`) and at four stations downstream of it.

.. image:: ../_static/tutorial_11_profiles.png
   :width: 100%
   :align: center
   :alt: Velocity and Reynolds shear stress profiles from OpenCMP and the Driver and Seegmiller experiment.

The second figure shows the skin friction and pressure coefficients along the bottom wall,

.. math::
   C_f = \frac{\tau_w}{\tfrac{1}{2} \rho U_{\mathrm{ref}}^2}, \qquad
   C_p = \frac{p - p_{\mathrm{ref}}}{\tfrac{1}{2} \rho U_{\mathrm{ref}}^2},

where :math:`\tau_w` is the wall shear stress and :math:`p_{\mathrm{ref}}` is the wall pressure at :math:`x = -4.5H`. Negative :math:`C_f` marks reversed flow in the recirculation bubble, and its change from negative to positive marks reattachment.

.. image:: ../_static/tutorial_11_cf_cp.png
   :width: 100%
   :align: center
   :alt: Skin friction and pressure coefficients from OpenCMP and the Driver and Seegmiller experiment.

OpenCMP predicts reattachment at :math:`x_r = 5.67H`, against the measured :math:`6.26 \pm 0.10H`. Upstream skin friction and the velocity profiles agree well with the measurements. The bubble is about 9% short, so the pressure recovers early. This is typical of the standard high-Reynolds-number k-epsilon model with wall functions, which predicted :math:`5.5H` for the same experiment in Steffen (NASA TM-106173, 1993).
