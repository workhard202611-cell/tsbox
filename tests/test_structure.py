"""核查源码定位、目录索引、相对链接和公开仓库的文件范围。"""

import ast
import re
import subprocess
import unittest
from pathlib import Path

import tsbox
from tsbox.catalog import model_path

ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_every_forecast_has_distinct_source(self):
        names = tsbox.MODELS + tsbox.PRETRAINED
        modules = [model_path(name) for name in names]
        self.assertEqual(len(modules), len(set(modules)))
        for name, module in zip(names, modules):
            with self.subTest(name=name):
                path = ROOT / "src" / Path(*module.split(".")).with_suffix(".py")
                self.assertTrue(path.is_file(), module)
                self.assertIn(name, path.parent.joinpath("README.md").read_text(encoding="utf-8"))

    def test_catalog_aliases(self):
        self.assertEqual(model_path("GRU+SE"), model_path("gru"))
        self.assertEqual(model_path("RF"), model_path("RandomForest"))
        with self.assertRaises(ValueError):
            model_path("../outside")

    def test_classifier_and_block_sources(self):
        from tsbox.blocks import block_path
        from tsbox.classifiers import classifier_path

        for names, resolve in [(tsbox.BLOCKS, block_path), (tsbox.CLASSIFIERS, classifier_path)]:
            paths = [resolve(name) for name in names]
            self.assertEqual(len(paths), len(set(paths)))
            for path in paths:
                self.assertTrue(
                    (ROOT / "src" / Path(*path.split("."))).with_suffix(".py").is_file(), path
                )

    def test_catalog_covers_model_files(self):
        from tsbox.catalog import FAMILIES

        registered = {
            Path(*model_path(n).split(".")[2:]).with_suffix(".py")
            for names in FAMILIES.values()
            for n in names
        }
        directory = ROOT / "src" / "tsbox" / "models"
        implemented = {p.relative_to(directory) for p in directory.glob("*/[!_]*.py")}
        self.assertEqual(implemented, registered)


class DocumentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (ROOT / ".git").exists():
            raw = subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
            )
            cls.files = {ROOT / p for p in raw.decode("utf-8").split("\0") if p}
        else:
            # 通过源码归档获取项目时也能校验所有随附文档。
            cls.files = {
                item
                for name in ["src", "docs", "examples", "tests", "licenses", ".github"]
                for item in (ROOT / name).rglob("*")
                if item.is_file()
                and "__pycache__" not in item.parts
                and not any(part.endswith(".egg-info") for part in item.parts)
            }
            cls.files.update(p for p in ROOT.iterdir() if p.is_file())

    def test_each_directory_describes_its_files(self):
        missing = []
        parents = {p.parent for p in self.files}
        for folder in parents:
            # GitHub 优先展示 .github/README.md，管理目录改用 GUIDE.md 以保留项目首页。
            index = folder / ("GUIDE.md" if folder == ROOT / ".github" else "README.md")
            if index not in self.files:
                missing.append(str(index.relative_to(ROOT)))
                continue
            text = index.read_text(encoding="utf-8")
            for path in self.files | parents:
                if path.parent != folder or path == index:
                    continue
                target = path.name
                if path in parents:
                    target += "/GUIDE.md" if path == ROOT / ".github" else "/README.md"
                if f"]({target})" not in text:
                    missing.append(f"{index.relative_to(ROOT)} -> {target}")
        self.assertEqual(sorted(missing), [])

    def test_relative_links_resolve(self):
        broken = []
        for doc in self.files:
            if doc.suffix != ".md":
                continue
            content = doc.read_text(encoding="utf-8")
            for url in re.findall(r"\]\(([^)]+)\)", content):
                if url.startswith(("http://", "https://", "#")):
                    continue
                target = (doc.parent / url.split("#", 1)[0]).resolve()
                if target not in self.files:
                    broken.append(f"{doc.relative_to(ROOT)} -> {url}")
        self.assertEqual(sorted(broken), [])

    def test_python_files_explain_their_role(self):
        missing = [
            str(path.relative_to(ROOT))
            for path in self.files
            if path.suffix == ".py"
            and not ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
        ]
        self.assertEqual(sorted(missing), [])

    def test_repository_contains_source_and_docs_only(self):
        allowed = {".py", ".md", ".toml", ".yml", ".yaml"}
        for path in self.files:
            with self.subTest(path=path.relative_to(ROOT)):
                is_license = path.parent == ROOT / "licenses" and path.suffix == ".txt"
                is_meta = path.name in {"LICENSE", ".gitignore", ".gitattributes"}
                self.assertTrue(is_license or is_meta or path.suffix in allowed)
                self.assertNotIn(b"\0", path.read_bytes())
