"""XWhy-aligned interfaces.

The first tests check Geo-SMILE's own classes. The last compares their
signatures with the real XWhy source. XWhy imports torch, transformers and LLM
SDKs at package import, so it is read with ``ast`` rather than imported. Point
``XWHY_SRC`` at a checkout's ``src/xwhy`` folder to run it; it is skipped
otherwise.
"""

import ast
import inspect
import os
from pathlib import Path

import pytest

from geosmile.core.config import ExplainerConfig, GeoSMILEConfig
from geosmile.core.explainer import BaseExplainer
from geosmile.core.result import BaseXWhyResult, GeoSMILEXWhyResult
from geosmile.distance.base import BaseDistance
from geosmile.distance.distances import WassersteinDistance
from geosmile.explainers import GeoSMILEExplainer
from geosmile.metrics.regression import RegressionMetricResult
from geosmile.perturbation.base import BasePerturbation
from geosmile.perturbation.feature import FeatureMaskPerturbation
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation
from geosmile.surrogate.base import BaseSurrogate
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.linear import LinearRegressionSurrogate
from geosmile.surrogate.types import SurrogateType


def test_class_hierarchy_matches_xwhy_roles() -> None:
    assert issubclass(GeoSMILEExplainer, BaseExplainer)
    assert issubclass(GeoSMILEXWhyResult, BaseXWhyResult)
    assert issubclass(GeoSMILEConfig, ExplainerConfig)
    assert issubclass(WassersteinDistance, BaseDistance)
    assert issubclass(LinearRegressionSurrogate, BaseSurrogate)
    assert issubclass(FeatureMaskPerturbation, BasePerturbation)
    assert issubclass(SpatialCoalitionPerturbation, BasePerturbation)


def test_explain_signature_is_xwhy_shaped() -> None:
    params = list(inspect.signature(GeoSMILEExplainer.explain).parameters)
    assert params[:2] == ["self", "instance"]
    assert "kwargs" in params


def test_surrogate_type_values_equal_xwhy_values() -> None:
    assert SurrogateType.LIME_RIDGE.value == "lime_ridge"
    assert SurrogateType.LIME.value == "lime_ols"
    assert set(inspect.signature(SurrogateFactory.create).parameters) == {
        "method",
        "kwargs",
    }


def _xwhy_src() -> Path:
    root = os.environ.get("XWHY_SRC")
    if not root or not Path(root, "core", "result.py").exists():
        pytest.skip(
            "Set XWHY_SRC to an XWhy checkout's src/xwhy to compare signatures."
        )
    return Path(root)


def _xwhy_class(path: Path, name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _methods(cls: ast.ClassDef) -> dict[str, list[str]]:
    return {
        n.name: [a.arg for a in n.args.args + n.args.kwonlyargs]
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
    }


def _fields(cls: ast.ClassDef) -> list[str]:
    return [
        n.target.id
        for n in cls.body
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    ]


@pytest.mark.parametrize(
    ("xwhy_file", "xwhy_class", "ours", "methods"),
    [
        ("core/explainer.py", "BaseExplainer", BaseExplainer, ["__init__", "explain"]),
        ("distance/base.py", "BaseDistance", BaseDistance, ["compute"]),
        (
            "surrogate/base.py",
            "BaseSurrogate",
            BaseSurrogate,
            ["fit", "predict", "coefficients"],
        ),
        (
            "surrogate/linear.py",
            "LinearRegressionSurrogate",
            LinearRegressionSurrogate,
            ["__init__", "fit", "predict", "coefficients"],
        ),
        (
            "surrogate/factory.py",
            "SurrogateFactory",
            SurrogateFactory,
            ["register", "create", "clear"],
        ),
        (
            "perturbation/base.py",
            "BasePerturbation",
            BasePerturbation,
            ["generate", "apply_mask"],
        ),
        (
            "core/result.py",
            "BaseXWhyResult",
            BaseXWhyResult,
            ["to_explanation", "plot"],
        ),
    ],
)
def test_signatures_match_real_xwhy(xwhy_file, xwhy_class, ours, methods) -> None:
    theirs = _methods(_xwhy_class(_xwhy_src() / xwhy_file, xwhy_class))
    skip = {"self", "cls", "args", "kwargs"}
    for method in methods:
        mine = [
            p
            for p in inspect.signature(getattr(ours, method)).parameters
            if p not in skip
        ]
        assert [a for a in theirs[method] if a not in skip] == mine, method


def test_data_containers_match_real_xwhy() -> None:
    src = _xwhy_src()
    assert _fields(_xwhy_class(src / "core/result.py", "BaseXWhyResult")) == [
        "coefficients",
        "metrics",
        "raw_data",
        "base_values",
    ]
    assert _fields(
        _xwhy_class(src / "metrics/regression.py", "RegressionMetricResult")
    ) == list(RegressionMetricResult.__dataclass_fields__)
    xwhy_cfg = _fields(_xwhy_class(src / "core/config.py", "ExplainerConfig"))
    assert xwhy_cfg == list(ExplainerConfig.model_fields)
    xwhy_types = [
        n.targets[0].id
        for n in _xwhy_class(src / "surrogate/types.py", "SurrogateType").body
        if isinstance(n, ast.Assign)
    ]
    assert {m.name for m in SurrogateType} <= set(xwhy_types)
