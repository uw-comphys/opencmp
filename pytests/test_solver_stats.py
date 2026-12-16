"""Check transient solver statistics against the work performed by short proxy runs."""

import csv
from collections import Counter
from pathlib import Path
from shutil import copytree, ignore_patterns
from time import perf_counter, process_time
from typing import Callable, Optional

import ngsolve as ngs
import numpy as np
import pytest

from opencmp.config_functions import ConfigParser
from opencmp.models import Model, get_model_class
from opencmp.solvers import Solver, get_solver_class


POISSON = 'poisson/transient_coarse'
INS = 'ins/sinusoidal_transient'
FIELDS = ['step', 't', 'dt', 'accepted', 'converged', 'n_solves', 'n_factorizations',
          't_assembly', 't_factor', 't_solve', 't_step',
          'cpu_assembly', 'cpu_factor', 'cpu_solve', 'cpu_step']


def _proxy_config(case: str, run_dir: Path, *, stats: bool) -> ConfigParser:
    copytree(Path('pytests/full_system') / case, run_dir, ignore=ignore_patterns('output'))
    config = ConfigParser(str(run_dir / 'config'))
    config['OTHER']['run_dir'] = str(run_dir)
    config['TRANSIENT']['time_range'] = '0.0, 0.0025'
    config['ERROR ANALYSIS']['check_error'] = 'False'
    if stats:
        config['OTHER']['solver_stats'] = 'True'
    return config


def _make_solver(config: ConfigParser) -> Solver:
    model_class = get_model_class(config['OTHER']['model'], False)
    return get_solver_class(config)(model_class, config)


def _read_stats(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / 'output' / 'solver_stats.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == FIELDS
        return list(reader)


@pytest.mark.parametrize('case', [POISSON, INS])
def test_solver_stats_match_transient_work(
        case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: Counter = Counter()
    elapsed: Counter = Counter()

    def track(operation: Callable, name: str) -> Callable:
        def tracked(*args, **kwargs):
            calls[name] += 1
            start = perf_counter()
            cpu_start = process_time()
            result = operation(*args, **kwargs)
            elapsed[name] += perf_counter() - start
            elapsed['cpu_' + name] += process_time() - cpu_start
            return result
        return tracked

    monkeypatch.setattr(Model, 'linear_solve', track(Model.linear_solve, 'solve'))
    monkeypatch.setattr(ngs.BaseMatrix, 'Inverse', track(ngs.BaseMatrix.Inverse, 'factor'))
    monkeypatch.setattr(ngs.BilinearForm, 'Assemble', track(ngs.BilinearForm.Assemble, 'bilinear'))
    monkeypatch.setattr(ngs.LinearForm, 'Assemble', track(ngs.LinearForm.Assemble, 'linear'))

    def run_proxy(run_dir: Path, *, stats: bool) -> tuple[np.ndarray, list[tuple[Counter, Counter]]]:
        solver = _make_solver(_proxy_config(case, run_dir, stats=stats))
        solve_step = solver._solve
        steps = []

        def observed_step() -> None:
            calls.clear()
            elapsed.clear()
            solve_step()
            steps.append((calls.copy(), elapsed.copy()))

        monkeypatch.setattr(solver, '_solve', observed_step)
        result = solver.solve()
        return result.vec.FV().NumPy().copy(), steps

    disabled_dir = tmp_path / 'disabled'
    disabled, disabled_steps = run_proxy(disabled_dir, stats=False)
    assert not (disabled_dir / 'output' / 'solver_stats.csv').exists()

    enabled_dir = tmp_path / 'enabled'
    enabled, enabled_steps = run_proxy(enabled_dir, stats=True)
    np.testing.assert_allclose(enabled, disabled, rtol=1e-10, atol=1e-12)
    assert [counts for counts, _ in enabled_steps] == [counts for counts, _ in disabled_steps]

    rows = _read_stats(enabled_dir)
    assert [float(row['t']) for row in rows] == pytest.approx([0.001, 0.002, 0.0025])
    assert [float(row['dt']) for row in rows] == pytest.approx([0.001, 0.001, 0.0005])
    assert [row['accepted'] for row in rows] == ['1'] * 3
    assert [row['converged'] for row in rows] == ['1' if case == INS else ''] * 3
    if case == INS:
        assert any(counts['solve'] > 1 for counts, _ in enabled_steps)

    for row, (counts, times) in zip(rows, enabled_steps, strict=True):
        assert int(row['n_solves']) == counts['solve'] > 0
        assert int(row['n_factorizations']) == counts['factor'] == counts['solve']
        expected_assemblies = 1 + counts['solve'] if case == INS else 1
        assert counts['bilinear'] == counts['linear'] == expected_assemblies

        assembly, factor, solve, step = (float(row[field]) for field in FIELDS[7:11])
        assert assembly >= 0.99 * (times['bilinear'] + times['linear']) > 0
        assert factor >= 0.99 * times['factor'] > 0
        assert solve > 0
        assert assembly + factor + solve <= step * 1.00001

        cpu_assembly, cpu_factor, cpu_solve, cpu_step = (float(row[field]) for field in FIELDS[-4:])
        assert cpu_assembly >= 0.99 * (times['cpu_bilinear'] + times['cpu_linear']) > 0
        assert cpu_factor >= 0.99 * times['cpu_factor'] > 0
        assert cpu_solve > 0
        assert cpu_factor + cpu_solve <= times['cpu_solve'] * 1.00001
        assert cpu_assembly + cpu_factor + cpu_solve <= cpu_step * 1.00001


@pytest.mark.parametrize('case', [INS, 'k_epsilon'])
@pytest.mark.parametrize('tolerance, expected', [('0.0', '0'), ('1e6', '1')])
def test_nonlinear_status_is_independent_of_step_acceptance(
        case: str, tolerance: str, expected: str, tmp_path: Path) -> None:
    def run(stats: bool) -> np.ndarray:
        config = _proxy_config(case, tmp_path / ('enabled' if stats else 'disabled'), stats=stats)
        config['TRANSIENT']['scheme'] = 'adaptive two step'
        config['TRANSIENT']['time_range'] = '0.0, 0.001'
        config['TRANSIENT']['dt_tolerance'] = 'relative -> 1e-5\nabsolute -> 1.0'
        config['SOLVER']['nonlinear_max_iterations'] = '1'
        config['SOLVER']['nonlinear_tolerance'] = f'relative -> 0.0\nabsolute -> {tolerance}'
        solver = _make_solver(config)
        result = solver.solve()
        assert solver.num_iters == 1
        return result.vec.FV().NumPy().copy()

    np.testing.assert_allclose(run(True), run(False), rtol=1e-10, atol=1e-12)
    row, = _read_stats(tmp_path / 'enabled')
    assert (row['accepted'], row['converged'], row['n_solves']) == ('1', expected, '2')


def test_solver_stats_capture_rejected_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / 'rejected'
    config = _proxy_config(POISSON, run_dir, stats=True)
    config['TRANSIENT']['scheme'] = 'adaptive two step'
    config['TRANSIENT']['dt_tolerance'] = 'relative -> 1e-5\nabsolute -> 1.0'
    solver = _make_solver(config)
    solve_single_step = solver.model.solve_single_step
    first = True

    def reject_once(*args, **kwargs) -> Optional[bool]:
        nonlocal first
        result = solve_single_step(*args, **kwargs)
        if first:
            first = False
            return False
        return result

    monkeypatch.setattr(solver.model, 'solve_single_step', reject_once)
    solver.solve()
    rejected, retry, *_ = _read_stats(run_dir)

    assert (rejected['accepted'], rejected['converged'], rejected['n_solves']) == ('0', '0', '1')
    assert float(rejected['t']) == float(rejected['dt']) == pytest.approx(0.001)
    assert retry['step'] == rejected['step']
    assert (retry['accepted'], retry['converged'], retry['n_solves']) == ('1', '', '2')
    assert 0 < float(retry['t']) == float(retry['dt']) < float(rejected['dt'])


@pytest.mark.parametrize('history', ['latest', 'earlier', 'disabled', 'fresh'])
def test_solver_stats_restart(tmp_path: Path, history: str) -> None:
    run_dir = tmp_path / 'case'
    config = _proxy_config('restart/transient_poisson', run_dir, stats=history != 'disabled')
    config['TRANSIENT']['time_range'] = '0.0, 0.02'
    _make_solver(config).solve()
    path = run_dir / 'output' / 'solver_stats.csv'
    if history == 'disabled':
        assert not path.exists()
    original = path.read_bytes() if path.exists() else None

    config['OTHER']['solver_stats'] = 'True'
    config['TRANSIENT']['time_range'] = '0.0, 0.03'
    if history != 'fresh':
        config['OTHER']['resume_from_previous'] = 'True'
        config['OTHER']['restart_from'] = 'output/poisson_sol/poisson_0.01.sol' if history == 'earlier' else 'LATEST'
    solver = _make_solver(config)
    solver.solve()

    rows = _read_stats(run_dir)
    times = [0.03] if history == 'disabled' else [0.01, 0.02, 0.03]
    assert [float(row['t']) for row in rows] == pytest.approx(times)
    assert [int(row['step']) for row in rows] == list(range(len(times)))
    if history == 'latest':
        assert path.read_bytes().startswith(original)
    assert solver.num_iters == {'latest': 1, 'earlier': 2, 'disabled': 1, 'fresh': 3}[history]
    archives = list(path.parent.glob('solver_stats_*.csv'))
    if history in ('earlier', 'fresh'):
        assert len(archives) == 1
        assert archives[0].read_bytes() == original
    else:
        assert not archives


def test_solver_stats_restart_skips_rejected_attempt(tmp_path: Path) -> None:
    path = tmp_path / 'solver_stats.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(dict(step=4, t=0.1, accepted=0))
        writer.writerow(dict(step=4, t=0.09, accepted=1))
        writer.writerow(dict(step=5, t=0.1, accepted=1))

    assert Solver._prepare_solver_stats(path, 0.1) == 6
    original = path.read_bytes()
    assert Solver._prepare_solver_stats(path, 0.05) == 0
    assert path.read_text().splitlines() == [','.join(FIELDS)]
    archive, = tmp_path.glob('solver_stats_*.csv')
    assert archive.read_bytes() == original
