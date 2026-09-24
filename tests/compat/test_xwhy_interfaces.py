"""XWhy-aligned interfaces, checked against XWhy's real source.

XWhy imports torch, transformers and LLM SDKs at package import, so its source
is parsed with ``ast`` rather than imported. Point ``XWHY_SRC`` at a checkout's
``src/xwhy`` folder (CI pins commit bdb5502); without it only the local checks
run. Each comparison names the XWhy file and symbol it reads, and fails with a
clear message if XWhy moved it.
"""

import ast
import inspect
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from geosmile.core.config import ExplainerConfig, GeoSMILEConfig
from geosmile.core.explainer import BaseExplainer
from geosmile.core.result import BaseXWhyResult, GeoSMILEXWhyResult
from geosmile.distance.base import BaseDistance
from geosmile.distance.calculator import calculate_distance
from geosmile.distance.distances import WassersteinDistance
from geosmile.distance.types import DistanceType
from geosmile.explainers import GeoSMILEExplainer
from geosmile.explanation import Explanation
from geosmile.metrics.regression import RegressionMetricResult, RegressionMetrics
from geosmile.perturbation.base import BasePerturbation
from geosmile.perturbation.feature import FeatureMaskPerturbation
from geosmile.perturbation.spatial import SpatialCoalitionPerturbation
from geosmile.plots.metrics import plot_fidelity
from geosmile.surrogate.base import BaseSurrogate
from geosmile.surrogate.factory import SurrogateFactory
from geosmile.surrogate.linear import LinearRegressionSurrogate
from geosmile.surrogate.tree import TreeBasedSurrogate
from geosmile.surrogate.types import SurrogateType

Param = tuple[str, str, str | None]
SKIP = {"self", "cls"}


def test_class_hierarchy_matches_xwhy_roles() -> None:
    """Each Geo-SMILE class subclasses its XWhy-equivalent base."""
    assert issubclass(GeoSMILEExplainer, BaseExplainer)
    assert issubclass(GeoSMILEXWhyResult, BaseXWhyResult)
    assert issubclass(GeoSMILEConfig, ExplainerConfig)
    assert issubclass(WassersteinDistance, BaseDistance)
    assert issubclass(LinearRegressionSurrogate, BaseSurrogate)
    assert issubclass(FeatureMaskPerturbation, BasePerturbation)
    assert issubclass(SpatialCoalitionPerturbation, BasePerturbation)


def test_explain_is_xwhy_shaped_and_tolerant() -> None:
    """explain(instance, **kwargs); the constructor takes (model, config, ...)."""
    params = inspect.signature(GeoSMILEExplainer.explain).parameters
    assert list(params)[:2] == ["self", "instance"]
    assert any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    init = list(inspect.signature(GeoSMILEExplainer.__init__).parameters)
    assert init[:3] == ["self", "model", "config"]


# ---------------------------------------------------------- XWhy source access


def _xwhy_src() -> Path:
    root = os.environ.get("XWHY_SRC")
    if not root or not Path(root, "core", "result.py").exists():
        pytest.skip("Set XWHY_SRC to an XWhy checkout's src/xwhy to compare.")
    return Path(root)


def _tree(rel: str) -> ast.Module:
    path = _xwhy_src() / rel
    if not path.exists():
        pytest.fail(f"XWhy moved or removed {rel}; update this comparison.")
    return ast.parse(path.read_text(encoding="utf-8"))


def _class(rel: str, name: str) -> ast.ClassDef:
    found = [
        n for n in _tree(rel).body if isinstance(n, ast.ClassDef) and n.name == name
    ]
    if not found:
        pytest.fail(f"XWhy no longer defines {name} in {rel}.")
    return found[0]


def _function(rel: str, name: str, cls: str | None = None) -> ast.FunctionDef:
    body = _class(rel, cls).body if cls else _tree(rel).body
    found = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not found:
        owner = f"{cls}." if cls else ""
        pytest.fail(f"XWhy no longer defines {owner}{name} in {rel}.")
    return found[0]


def _xwhy_params(fn: ast.FunctionDef) -> list[Param]:
    """Return (kind, name, default source) for each parameter XWhy declares."""
    args = fn.args
    positional = args.posonlyargs + args.args
    padding: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults = padding + list(args.defaults)
    out: list[Param] = [
        ("positional", a.arg, None if d is None else ast.unparse(d))
        for a, d in zip(positional, defaults, strict=True)
    ]
    if args.vararg:
        out.append(("var_positional", args.vararg.arg, None))
    out += [
        ("keyword", a.arg, None if d is None else ast.unparse(d))
        for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    ]
    if args.kwarg:
        out.append(("var_keyword", args.kwarg.arg, None))
    return [p for p in out if p[1] not in SKIP]


def _our_params(fn: Callable[..., Any]) -> list[Param]:
    kinds = {
        inspect.Parameter.POSITIONAL_ONLY: "positional",
        inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional",
        inspect.Parameter.VAR_POSITIONAL: "var_positional",
        inspect.Parameter.KEYWORD_ONLY: "keyword",
        inspect.Parameter.VAR_KEYWORD: "var_keyword",
    }
    out: list[Param] = []
    for p in inspect.signature(fn).parameters.values():
        if p.name in SKIP:
            continue
        default = None if p.default is inspect.Parameter.empty else repr(p.default)
        out.append((kinds[p.kind], p.name, default))
    return out


def _normalise(params: list[Param]) -> list[Param]:
    """Compare kinds and names exactly, and defaults by value where literal."""
    norm: list[Param] = []
    for kind, name, default in params:
        if default is not None:
            try:
                default = repr(ast.literal_eval(default))
            except (ValueError, SyntaxError):
                default = "<expr>"
        norm.append((kind, name, default))
    return norm


# ------------------------------------------------------------- comparisons

SIGNATURES = [
    ("core/explainer.py", "BaseExplainer", "__init__", BaseExplainer.__init__),
    ("core/explainer.py", "BaseExplainer", "explain", BaseExplainer.explain),
    ("distance/base.py", "BaseDistance", "compute", BaseDistance.compute),
    ("surrogate/base.py", "BaseSurrogate", "fit", BaseSurrogate.fit),
    ("surrogate/base.py", "BaseSurrogate", "predict", BaseSurrogate.predict),
    ("surrogate/base.py", "BaseSurrogate", "coefficients", BaseSurrogate.coefficients),
    (
        "surrogate/linear.py",
        "LinearRegressionSurrogate",
        "__init__",
        LinearRegressionSurrogate.__init__,
    ),
    (
        "surrogate/linear.py",
        "LinearRegressionSurrogate",
        "fit",
        LinearRegressionSurrogate.fit,
    ),
    ("surrogate/tree.py", "TreeBasedSurrogate", "fit", TreeBasedSurrogate.fit),
    ("surrogate/factory.py", "SurrogateFactory", "register", SurrogateFactory.register),
    ("surrogate/factory.py", "SurrogateFactory", "create", SurrogateFactory.create),
    ("surrogate/factory.py", "SurrogateFactory", "clear", SurrogateFactory.clear),
    ("perturbation/base.py", "BasePerturbation", "generate", BasePerturbation.generate),
    (
        "perturbation/base.py",
        "BasePerturbation",
        "apply_mask",
        BasePerturbation.apply_mask,
    ),
    (
        "core/result.py",
        "BaseXWhyResult",
        "to_explanation",
        BaseXWhyResult.to_explanation,
    ),
    ("core/result.py", "BaseXWhyResult", "to_shap", BaseXWhyResult.to_shap),
    ("core/result.py", "BaseXWhyResult", "plot", BaseXWhyResult.plot),
    (
        "metrics/regression.py",
        "RegressionMetrics",
        "calculate",
        RegressionMetrics.calculate,
    ),
]


@pytest.mark.parametrize(("rel", "cls", "method", "ours"), SIGNATURES)
def test_method_signatures_match_xwhy(rel, cls, method, ours) -> None:
    """Parameter kinds, names, order and literal defaults are XWhy's."""
    theirs = _normalise(_xwhy_params(_function(rel, method, cls)))
    assert _normalise(_our_params(ours)) == theirs, f"{cls}.{method}"


@pytest.mark.parametrize(
    ("rel", "name", "ours"),
    [
        ("distance/calculator.py", "calculate_distance", calculate_distance),
        ("plots/metrics.py", "plot_fidelity", plot_fidelity),
    ],
)
def test_function_signatures_match_xwhy(rel, name, ours) -> None:
    """Free functions keep XWhy's parameters."""
    theirs = _normalise(_xwhy_params(_function(rel, name)))
    assert _normalise(_our_params(ours)) == theirs


def test_wasserstein_compute_matches_numeric_distance() -> None:
    """compute(source, target, mode='latent', **kwargs), as BaseNumericDistance."""
    theirs = _xwhy_params(
        _function("distance/distances.py", "compute", "BaseNumericDistance")
    )
    assert _normalise(_our_params(WassersteinDistance.compute)) == _normalise(theirs)


def _fields(cls: ast.ClassDef) -> list[str]:
    return [
        n.target.id
        for n in cls.body
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    ]


def test_data_containers_match_xwhy() -> None:
    """Dataclass and config fields are XWhy's, in order."""
    assert _fields(_class("core/result.py", "BaseXWhyResult")) == [
        "coefficients",
        "metrics",
        "raw_data",
        "base_values",
    ]
    assert _fields(_class("metrics/regression.py", "RegressionMetricResult")) == list(
        RegressionMetricResult.__dataclass_fields__
    )
    assert _fields(_class("core/config.py", "ExplainerConfig")) == list(
        ExplainerConfig.model_fields
    )
    assert _fields(_class("plots/visualisation/base.py", "Explanation")) == list(
        Explanation.__dataclass_fields__
    )


def test_result_and_explanation_methods_cover_xwhy() -> None:
    """Every public XWhy method exists here too."""
    for rel, name, ours in (
        ("core/result.py", "BaseXWhyResult", BaseXWhyResult),
        ("plots/visualisation/base.py", "Explanation", Explanation),
    ):
        theirs = {
            n.name
            for n in _class(rel, name).body
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
        }
        missing = sorted(m for m in theirs if not hasattr(ours, m))
        assert not missing, f"{name} lacks {missing}"


def _enum(rel: str, name: str) -> dict[str, str]:
    return {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in _class(rel, name).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }


def test_enum_values_and_properties_match_xwhy() -> None:
    """Shared enum members have XWhy's values; XWhy's properties exist."""
    for rel, name, ours in (
        ("surrogate/types.py", "SurrogateType", SurrogateType),
        ("distance/types.py", "DistanceType", DistanceType),
    ):
        theirs = _enum(rel, name)
        mine = {m.name: m.value for m in ours}
        assert set(mine) <= set(theirs), f"{name} has members XWhy lacks"
        assert {k: theirs[k] for k in mine} == mine, f"{name} values differ"
        properties = {
            n.name
            for n in _class(rel, name).body
            if isinstance(n, ast.FunctionDef)
            and any(
                isinstance(d, ast.Name) and d.id == "property" for d in n.decorator_list
            )
        }
        missing = sorted(p for p in properties if not hasattr(ours, p))
        assert not missing, f"{name} lacks properties {missing}"
