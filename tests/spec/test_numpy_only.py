import ast
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = ROOT / "KenanMiniNN"


def test_runtime_requirements_keep_cupy_optional() -> None:
    requirements = ROOT.joinpath("requirements.txt").read_text().splitlines()
    packages = [
        re.split(r"[<>=!~; ]", line.split("#", 1)[0].strip(), maxsplit=1)[0].lower()
        for line in requirements
        if line.split("#", 1)[0].strip()
    ]
    optional_packages = [
        re.split(
            r"[<>=!~; ]",
            line.split("# optional:", 1)[1].strip(),
            maxsplit=1,
        )[0].lower()
        for line in requirements
        if "# optional:" in line.lower()
    ]

    assert packages == ["numpy"]
    assert optional_packages == ["cupy-cuda12x"]


def test_package_imports_only_numpy_as_external_runtime_dependency() -> None:
    imported_roots: set[str] = set()
    for source in PACKAGE_DIR.rglob("*.py"):
        tree = ast.parse(source.read_text(), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(
                    alias.name.split(".", 1)[0]
                    for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_roots.add(node.module.split(".", 1)[0])

    external_imports = imported_roots - sys.stdlib_module_names - {
        "numpy",
        "cupy",
        "KenanMiniNN",
    }

    assert not external_imports
