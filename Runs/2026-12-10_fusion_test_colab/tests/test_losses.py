"""Regression for float32 probability endpoints and invalid probabilities."""
import ast
from pathlib import Path
import numpy as np
import pytest

source = (Path(__file__).resolve().parents[1] / 'scripts/inference.py').read_text()
tree = ast.parse(source)
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'require', 'losses'}]
namespace = {'np': np}
exec(compile(ast.Module(body=functions, type_ignores=[]), '<losses>', 'exec'), namespace)
losses = namespace['losses']


def test_float32_endpoints_are_finite():
    p = np.array([0, 1, 0, 1], dtype=np.float32)
    y = np.array([0, 1, 1, 0])
    result = losses(y, p, 'presence')
    assert np.isfinite(result).all()
    assert result[0] < 1e-10 and result[1] < 1e-10
    assert result[2] > 30 and result[3] > 30


@pytest.mark.parametrize('p', [np.nan, -0.1, 1.1])
def test_invalid_probability_refused(p):
    with pytest.raises(RuntimeError):
        losses(np.array([1]), np.array([p]), 'presence')
