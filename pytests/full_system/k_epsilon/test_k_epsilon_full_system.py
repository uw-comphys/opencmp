"""Full-system smoke coverage for the single-phase k-epsilon model."""

import ngsolve as ngs
import pytest
from netgen.geom2d import unit_square

from opencmp.models import KEpsilonINS
from opencmp.solvers import get_solver_class
from opencmp.config_functions import ConfigParser
from opencmp.helpers.testing import run_example


def test_transient_cg_smoke() -> None:
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    run_example(config)


def test_transient_dg_smoke() -> None:
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    config['DG']['DG'] = 'True'
    config['FINITE ELEMENT SPACE']['elements'] = (
        'u -> HDiv\n'
        'p -> L2\n'
        'k -> L2\n'
        'epsilon -> L2'
    )
    run_example(config)


def test_wall_function_smoke() -> None:
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    config['DG']['DG'] = 'True'
    config['FINITE ELEMENT SPACE']['elements'] = (
        'u -> HDiv\n'
        'p -> L2\n'
        'k -> L2\n'
        'epsilon -> L2'
    )
    config['OTHER']['wall_function'] = 'True'
    config['OTHER']['wall_boundary'] = 'bottom'
    run_example(config)


def test_homogeneous_decay(tmp_path, caplog) -> None:
    """One backward Euler step with a known spatially uniform solution."""
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    mesh = tmp_path / 'square.vol'
    unit_square.GenerateMesh(maxh=1).Save(str(mesh))
    config['MESH']['filename'] = str(mesh)
    config['OTHER']['run_dir'] = str(tmp_path)
    config['DG']['DG'] = 'True'
    config['FINITE ELEMENT SPACE']['elements'] = 'u -> HDiv\np -> L2\nk -> L2\nepsilon -> L2'
    config['SOLVER']['nonlinear_tolerance'] = 'relative -> 1e-11\nabsolute -> 1e-13'
    config['SOLVER']['nonlinear_max_iterations'] = '20'

    # Invert the discrete decay equations to obtain the initial data.
    k, eps = 0.01, 0.2
    dt = float(config['TRANSIENT']['dt'])
    for folder in ('bc_dir', 'ic_dir', 'model_dir', 'ref_sol_dir'):
        (tmp_path / folder).mkdir()
    (tmp_path / 'bc_dir/bc_config').write_text(
        '[DIRICHLET]\nu = bottom|right|top|left -> [0.0, 0.0]\n')
    (tmp_path / 'ic_dir/ic_config').write_text(
        '[KEpsilonINS]\nu = all -> [0.0, 0.0]\np = all -> 0.0\n'
        f'k = all -> {k + dt * eps}\n'
        f'epsilon = all -> {eps + dt * 1.92 * eps**2 / k}\n')
    (tmp_path / 'model_dir/model_config').write_text(
        '[PARAMETERS]\nkinematic_viscosity = all -> 0.00002\n'
        '[FUNCTIONS]\nsource = u -> [0.0, 0.0]\n')
    (tmp_path / 'ref_sol_dir/ref_sol_config').write_text('[REFERENCE SOLUTIONS]\n[METRICS]\n')

    solver = get_solver_class(config)(KEpsilonINS, config)
    result = solver.solve()
    assert 'did not converge' not in caplog.text
    for name, expected in (('k', k), ('epsilon', eps)):
        field = result.components[solver.model.model_components[name]]
        assert ngs.Integrate((field - expected)**2, solver.model.mesh) < 1e-20


def test_relaxation_is_independent_of_comma_spacing() -> None:
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    config['SOLVER']['relaxation_factors'] = '0.5,0.5,0.12,0.26'
    solver = get_solver_class(config)(KEpsilonINS, config)
    assert solver.model.relaxation_factors == [0.5, 0.5, 0.12, 0.26]

    config['SOLVER']['relaxation_factors'] = '0.5,0.5,0.12'
    with pytest.raises(ValueError, match='relaxation_factors'):
        get_solver_class(config)(KEpsilonINS, config)


def _integrated_config() -> ConfigParser:
    config = ConfigParser('pytests/full_system/k_epsilon/config')
    config['DG']['DG'] = 'True'
    config['FINITE ELEMENT SPACE']['elements'] = 'u -> HDiv\np -> L2\nk -> L2\nepsilon -> L2'
    config['OTHER']['wall_function'] = 'True'
    config['OTHER']['wall_boundary'] = 'bottom'
    config['OTHER']['wall_treatment'] = 'integrated'
    return config


def test_integrated_wall_treatment_smoke() -> None:
    run_example(_integrated_config())


@pytest.mark.parametrize('section, key, value, error, message', [
    ('OTHER', 'wall_treatment', 'other', ValueError, 'wall_treatment'),
    ('OTHER', 'wall_function', 'False', ValueError, 'wall_function'),
    ('FINITE ELEMENT SPACE', 'elements',
     'u -> VectorL2\np -> L2\nk -> L2\nepsilon -> L2', NotImplementedError, 'HDiv'),
])
def test_integrated_wall_treatment_rejects_unsupported_setups(
        section, key, value, error, message) -> None:
    config = _integrated_config()
    config[section][key] = value
    with pytest.raises(error, match=message):
        get_solver_class(config)(KEpsilonINS, config)
