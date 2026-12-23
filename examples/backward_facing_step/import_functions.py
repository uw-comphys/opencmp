"""Inlet and initial data for the Driver-Seegmiller backward-facing step.

The inlet, at x = -6.5H, uses the boundary layer measured at x = -4H, reflected
about the centre of the upstream channel (y = 5H). The unmeasured spanwise
variance w'w' is taken as the mean of u'u' and v'v', so k = 0.75 (u'u' + v'v').
Epsilon uses a mixing length limited by the incoming boundary layer thickness.
"""

from pathlib import Path

import ngsolve as ngs
import numpy as np

C_MU, KAPPA = 0.09, 0.4187

_y, _u, _uu, _vv = np.loadtxt(Path(__file__).with_name('inlet_profile.dat'), unpack=True)
_d = np.r_[0.0, _y - 1.0, 5.0]  # Distance from the nearest wall, with end points.
_k = 0.75e-3 * (_uu + _vv)
_k = np.r_[_k[0], _k, _k[-1]]
_epsilon = C_MU ** 0.75 * _k ** 1.5 / (KAPPA * np.maximum(0.1, np.minimum(_d, 1.5)))


def _profile(values):
    """Quadratic spline in the distance from the nearest upstream wall."""
    distance = ngs.IfPos(5.0 - ngs.y, ngs.y - 1.0, 9.0 - ngs.y)
    return ngs.BSpline(2, [0.0, *_d, 5.0], list(values))(distance)


def _upstream(value, below):
    """The inlet profile above the step corner (y > H), a constant below it."""
    return ngs.IfPos(ngs.y - 1.0, value, below)


def inlet_u(t_param, model_variables, mesh, time_step):
    return ngs.CoefficientFunction((_profile(np.r_[0.0, _u, _u[-1]]), 0.0))


def inlet_k(t_param, model_variables, mesh, time_step):
    return _profile(_k)


def inlet_epsilon(t_param, model_variables, mesh, time_step):
    return _profile(_epsilon)


def initial_u(t_param, model_variables, mesh, time_step):
    return _upstream(inlet_u(t_param, model_variables, mesh, time_step),
                     ngs.CoefficientFunction((0.0, 0.0)))


def initial_k(t_param, model_variables, mesh, time_step):
    return _upstream(inlet_k(t_param, model_variables, mesh, time_step), 1e-4)


def initial_epsilon(t_param, model_variables, mesh, time_step):
    return _upstream(inlet_epsilon(t_param, model_variables, mesh, time_step), 1e-4)
