"""Check fixed-step Picard factor reuse and recovery on a short INS case."""

from pathlib import Path
from shutil import copytree, ignore_patterns
from typing import Optional

import ngsolve as ngs
import numpy as np
import pytest

from opencmp.config_functions import ConfigParser
from opencmp.models import INS
from opencmp.models.base_model import _PicardCorrectionFailure, _PicardCorrections
from opencmp.solvers.transient_multistep import TransientMultiStepSolver


def _make_solver(run_dir: Path, *, enabled: bool, max_iterations: int = 20) -> TransientMultiStepSolver:
    copytree('pytests/full_system/ins/sinusoidal_transient', run_dir, ignore=ignore_patterns('output'))
    config = ConfigParser(str(run_dir / 'config'))
    config.set('OTHER', 'run_dir', str(run_dir))
    config.set('ERROR ANALYSIS', 'check_error', 'False')
    config.set('SOLVER', 'preconditioner', 'None')
    config.set('SOLVER', 'nonlinear_max_iterations', str(max_iterations))
    config.set('SOLVER', 'nonlinear_tolerance', 'relative -> 1e-8\nabsolute -> 1e-10')
    config.set('SOLVER', 'picard_corrections', str(enabled))
    config.set('TRANSIENT', 'time_range', '0.0, 0.001')
    return TransientMultiStepSolver(INS, config)


def test_picard_corrections_reuse_factors_from_a_poor_guess(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    reference = _make_solver(tmp_path / 'ordinary', enabled=False).solve().vec.FV().NumPy().copy()
    solver = _make_solver(tmp_path / 'corrected', enabled=True)
    free = np.array(list(solver.model.fes.FreeDofs()))
    solve = solver._single_solve

    def solve_from_poor_guess() -> Optional[bool]:
        coefficients = solver.gfu.vec.FV().NumPy()
        coefficients[free] += np.random.default_rng(7).uniform(-5.0, 5.0, int(free.sum()))
        solver.model.update_linearization(solver.gfu)
        return solve()

    monkeypatch.setattr(solver, '_single_solve', solve_from_poor_guess)
    inverses = 0
    original_inverse = ngs.BaseMatrix.Inverse

    def count_inverse(matrix, *args, **kwargs):
        nonlocal inverses
        inverses += 1
        return original_inverse(matrix, *args, **kwargs)

    monkeypatch.setattr(ngs.BaseMatrix, 'Inverse', count_inverse)
    corrections = 0
    apply = _PicardCorrections.apply

    def check_boundary(state, a, L, gfu):
        nonlocal corrections
        corrections += 1
        boundary = gfu.vec.FV().NumPy()[~free].copy()
        apply(state, a, L, gfu)
        np.testing.assert_array_equal(gfu.vec.FV().NumPy()[~free], boundary)

    monkeypatch.setattr(_PicardCorrections, 'apply', check_boundary)

    result = solver.solve().vec.FV().NumPy()
    assert corrections > 0
    assert inverses == 1
    np.testing.assert_allclose(result, reference, atol=2e-6, rtol=1e-6)


def test_picard_corrections_restore_guess_and_wind_for_retry(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    reference = _make_solver(tmp_path / 'ordinary', enabled=False).solve().vec.FV().NumPy().copy()
    solver = _make_solver(tmp_path / 'retried', enabled=True)
    model = solver.model
    wind = model.W[model.model_components['u']].vec
    solve = model.solve_single_step
    attempts = []

    def inspect_attempt(a, L, preconditioners, gfu):
        attempts.append((model._picard_corrections is not None, gfu.vec.FV().NumPy().copy(),
                         wind.FV().NumPy().copy()))
        return solve(a, L, preconditioners, gfu)

    def stall(state, a, L, gfu):
        gfu.vec[:] = float('nan')
        wind[:] = float('nan')
        raise _PicardCorrectionFailure('test stall')

    monkeypatch.setattr(model, 'solve_single_step', inspect_attempt)
    monkeypatch.setattr(_PicardCorrections, 'apply', stall)

    result = solver.solve().vec.FV().NumPy()
    assert [enabled for enabled, _, _ in attempts] == [True, False]
    np.testing.assert_array_equal(attempts[1][1], attempts[0][1])
    np.testing.assert_array_equal(attempts[1][2], attempts[0][2])
    np.testing.assert_array_equal(result, reference)


def test_picard_corrections_raise_if_ordinary_retry_hits_cap(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    solver = _make_solver(tmp_path / 'failed', enabled=True, max_iterations=1)
    solve = solver.model.solve_single_step
    attempts = []

    def observe_attempt(*args):
        converged = solve(*args)
        attempts.append((solver.model._picard_corrections is not None, converged))
        return converged

    def no_time_step_update():
        pytest.fail('an unconverged Picard solve reached the time step update')

    monkeypatch.setattr(solver.model, 'solve_single_step', observe_attempt)
    monkeypatch.setattr(solver, '_update_time_step', no_time_step_update)

    with pytest.raises(RuntimeError, match='Ordinary Picard retry failed to converge'):
        solver.solve()

    assert attempts == [(True, False), (False, False)]
    assert solver.num_iters == 0
    assert solver.model._picard_corrections is None
    assert not solver.model._require_picard_convergence
