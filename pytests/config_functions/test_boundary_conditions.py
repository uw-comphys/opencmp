"""Tests for loading boundary conditions from config files."""

import sys

import ngsolve as ngs
from ngsolve.meshes import MakeStructured2DMesh

from opencmp.config_functions.boundary_conditions import BCFunctions


def test_dirichlet_value_can_be_imported_from_python(tmp_path, monkeypatch) -> None:
    """IMPORT(...) receives the mesh, as documented in the config syntax guide."""
    # IMPORT imports the run directory's module by this fixed name; isolate it.
    monkeypatch.delitem(sys.modules, 'import_functions', raising=False)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    # Another import_functions.py elsewhere on the path must not shadow this one.
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / 'import_functions.py').write_text(
        'import ngsolve as ngs\n\n'
        'def left_u(t_param, model_variables, mesh, time_step):\n'
        '    assert mesh is not None\n'
        '    return ngs.CoefficientFunction((ngs.y * (1 - ngs.y), 0.0))\n')
    (tmp_path / 'bc_config').write_text('[DIRICHLET]\nu = left -> IMPORT(left_u)\n')
    mesh = MakeStructured2DMesh(quads=False, nx=2, ny=4)

    bc = BCFunctions(str(tmp_path / 'bc_config'), str(tmp_path), mesh, ['dirichlet'])

    value = bc.bc_dict['dirichlet']['u']['left'][0]
    assert ngs.Integrate(value[0], mesh, definedon=mesh.Boundaries('left')) == \
        ngs.Integrate(ngs.y * (1 - ngs.y), mesh, definedon=mesh.Boundaries('left'))
    sys.modules.pop('import_functions', None)
