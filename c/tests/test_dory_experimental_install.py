"""Qualified Dory installation is isolated, opt-in and override-safe."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openai_server import tune_child_env

ROOT = Path(__file__).resolve().parents[1]


def engine_selector():
    tree = ast.parse((ROOT / "coli").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "engine_for")
    scope = {"os": os, "HERE": "/installed/c", "_LIBEXEC": "/libexec",
             "_EXE": ".exe", "GLM": "/explicit/glm.exe",
             "UnknownFamilyError": ValueError,
             "resolve_model": lambda model: SimpleNamespace(
                 descriptor=SimpleNamespace(id=model, engine_artifact=model))}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "coli", "exec"), scope)
    return scope["engine_for"]


class QualifiedInstall(unittest.TestCase):
    def test_profile_is_not_an_implicit_global_default(self):
        for arch in ("dory", "qwen36", "inkling"):
            env = {}
            self.assertEqual(tune_child_env(env, arch), {})

    def test_qualified_profile_enables_only_retained_paths(self):
        env = {"DORY_EXPERIMENTAL_PROFILE": "qualified-v1"}
        tune_child_env(env, "dory")
        self.assertEqual(env["DORY_CUDA_RESIDENT"], "1")
        self.assertEqual(env["DORY_PREFILL_BATCH"], "8")
        for key in ("DORY_PREFIX_REUSE", "DORY_CUDA_WEIGHT_ARENA",
                    "COLI_CUDA_BD_FLOAT_PACKED", "COLI_CUDA_BD_FLOAT_PACKED_DECODE",
                    "DORY_CPU_SAMPLE_RADIX"):
            self.assertEqual(env[key], "1")
        for key in ("COLI_CUDA", "DORY_LOOPS", "DORY_KV_CACHE", "CTX",
                    "DORY_CUDA_Q_NORM_SCALE", "DORY_CUDA_GROUP_PROJECTIONS"):
            self.assertNotIn(key, env)

    def test_operator_reference_overrides_are_preserved(self):
        env = {"DORY_EXPERIMENTAL_PROFILE": "qualified-v1",
               "DORY_CUDA_RESIDENT": "0", "DORY_PREFIX_REUSE": "0",
               "DORY_CUDA_WEIGHT_ARENA": "0", "DORY_CPU_SAMPLE_RADIX": "0",
               "COLI_CUDA_BD_FLOAT_PACKED": "0",
               "COLI_CUDA_BD_FLOAT_PACKED_DECODE": "0",
               "COLI_CUDA": "0", "DORY_LOOPS": "4", "CTX": "4096"}
        original = dict(env)
        tune_child_env(env, "dory")
        self.assertEqual({key: env[key] for key in original}, original)

    def test_disabled_profile_keeps_original_behavior(self):
        env = {"DORY_EXPERIMENTAL_PROFILE": "0"}
        self.assertEqual(tune_child_env(env, "dory"), env)
        self.assertNotIn("DORY_CUDA_RESIDENT", env)

    def test_profile_does_not_enable_other_families(self):
        for arch in ("qwen36", "inkling", "qwen38"):
            env = {"DORY_EXPERIMENTAL_PROFILE": "qualified-v1"}
            self.assertEqual(tune_child_env(env, arch),
                             {"DORY_EXPERIMENTAL_PROFILE": "qualified-v1"})

    def test_unknown_dory_profile_fails_explicitly(self):
        with self.assertRaises(ValueError):
            tune_child_env({"DORY_EXPERIMENTAL_PROFILE": "unqualified"}, "dory")

    def test_qualified_dory_binary_selected_when_present(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("os.path.isfile", return_value=True):
            self.assertEqual(engine_selector()("dory"),
                             os.path.join("/installed/c", "dory-optimized", "dory.exe"))

    def test_missing_qualified_install_keeps_reference_engine(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("os.path.isfile", return_value=False), \
                patch("os.path.exists", return_value=True):
            self.assertEqual(engine_selector()("dory"),
                             os.path.join("/installed/c", "dory.exe"))

    def test_other_model_dispatch_unchanged(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("os.path.isfile", return_value=True), \
                patch("os.path.exists", return_value=True):
            self.assertEqual(engine_selector()("qwen36"),
                             os.path.join("/installed/c", "qwen36.exe"))

    def test_explicit_engine_override_wins(self):
        with patch.dict(os.environ, {"COLI_ENGINE": "/explicit/glm.exe"}, clear=True):
            self.assertEqual(engine_selector()("dory"), "/explicit/glm.exe")
