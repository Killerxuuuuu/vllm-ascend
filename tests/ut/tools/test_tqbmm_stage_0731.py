# SPDX-License-Identifier: Apache-2.0
"""Offline regression checks for the 0731 A/R staging tool."""

import ast
from types import SimpleNamespace

import pytest

from compare_tqbmm_service import tree_fingerprint
from tools.dsv4_a3_wo.stage_0731_service import CP, DSA, LINEAR, PREFLIGHT, patch_projection, patch_wo_a_loader, stage

NATIVE_LINEAR = """
class AscendColumnParallelLinear:
    prefix = "model.layers.0.self_attn.wo_a"
    weight = object()
    grouped = False
    def weight_loader(self, param, loaded_weight):
        if "wo_a" in self.prefix and get_ascend_device_type() != AscendDeviceType.A5:
            if self.grouped and loaded_weight != "matrix":
                raise ValueError("Unexpected wo_a weight shape")
            self.grouped = True
            return "grouped"
        else:
            return "base"
"""

PROJECTION = """import torch_npu
def project(self, o_proj_input):
    o_proj_input = torch_npu.npu_transpose_batchmatmul(
        o_proj_input, self.wo_a.weight, bias=None,
    )
    return o_proj_input
"""


@pytest.mark.parametrize("helpers", [(), ("extract_slice",), ("extract_slice", "insert_slice")])
def test_stage_preserves_native_and_freezes_copy(tmp_path, monkeypatch, helpers):
    native = tmp_path / "native"
    base = native / "vllm_ascend"
    for folder in (DSA.parent, CP.parent, "models", "ops/triton"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    (base / "models/deepseek_v4.py").touch()
    (base / "vllm_ascend_C.so").write_bytes(b"extension")
    if helpers:
        (base / "ops/triton/triton_utils.py").write_text("\n".join(f"{op} = object()" for op in helpers))
    (base / DSA).write_text(PROJECTION + PROJECTION.replace("def project", "def otp"))
    (base / CP).write_text(PROJECTION)
    (base / LINEAR).write_text(NATIVE_LINEAR)
    (base / "envs.py").write_text("import os\nenv_variables: dict = {\n}\n")
    out = tmp_path / "snapshot"
    stage(native, out)
    package = out / "vllm_ascend"
    assert (base / CP).read_text() == PROJECTION
    assert (base / LINEAR).read_text() == NATIVE_LINEAR
    assert (package / LINEAR).read_text() == patch_wo_a_loader(NATIVE_LINEAR)
    assert (package / CP).read_text().count("tqbmm_0731.enabled") == 1
    assert (package / DSA).read_text().count("tqbmm_0731.enabled") == 2
    helper = (package / "attention/tqbmm_0731.py").read_text(encoding="utf-8")
    assert "owner._get_batched_wo_a" not in helper
    assert "TQBMM WKN512R launched T=8192 layer=0" in helper
    v2 = (package / "ops/triton/transpose_quant_batch_matmul_v2.py").read_text(encoding="utf-8")
    use_compat = len(helpers) < 2
    assert ("triton.tqbmm_utils import extract_slice, insert_slice" in v2) == use_compat
    assert (package / "ops/triton/tqbmm_utils.py").exists() == use_compat
    compile(PREFLIGHT, "<preflight>", "exec")
    env = {}
    exec((package / "envs.py").read_text(), env)
    key = "VLLM_ASCEND_DSV4_WO_A_TRITON"
    monkeypatch.delenv(key, raising=False)
    assert env["env_variables"][key]() == 0
    monkeypatch.setenv(key, "2")
    assert env["env_variables"][key]() == 2
    monkeypatch.setenv(key, "1")
    with pytest.raises(ValueError):
        env["env_variables"][key]()
    before = tree_fingerprint(out)
    (package / "vllm_ascend_C.so").write_bytes(b"changed")
    assert before != tree_fingerprint(out)
    assert (base / "vllm_ascend_C.so").read_bytes() == b"extension"
    with pytest.raises(ValueError, match="new directory"):
        stage(native, out)


def test_wo_a_loader_only_groups_matrix():
    source = patch_wo_a_loader(NATIVE_LINEAR)
    assert patch_wo_a_loader(source) == source
    namespace = {"get_ascend_device_type": lambda: "A3", "AscendDeviceType": SimpleNamespace(A5="A5")}
    exec(source, namespace)
    layer = namespace["AscendColumnParallelLinear"]()
    assert layer.weight_loader(object(), "scale") == "base"
    assert not layer.grouped
    assert layer.weight_loader(layer.weight, "matrix") == "grouped"
    assert layer.weight_loader(object(), "scale") == "base"
    assert layer.weight_loader(object(), "offset") == "base"
    assert layer.weight_loader(layer.weight, "matrix") == "grouped"
    with pytest.raises(ValueError, match="Unexpected wo_a weight shape"):
        layer.weight_loader(layer.weight, "bad matrix")
    namespace["get_ascend_device_type"] = lambda: "A5"
    assert layer.weight_loader(layer.weight, "matrix") == "base"


def test_projection_dispatch_and_native_fallback():
    tree = ast.parse(patch_projection(PROJECTION, cp=True))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    shim = SimpleNamespace(enabled=lambda owner: True, _a3_int8_grouped_wo_a_for_layer=lambda owner, x, g: g)
    namespace = {
        "tqbmm_0731": shim,
        "torch_npu": SimpleNamespace(npu_transpose_batchmatmul=lambda x, w, bias: w),
    }
    exec(compile(tree, "<projection>", "exec"), namespace)
    owner = SimpleNamespace(wo_a=SimpleNamespace(weight="native"))
    x = SimpleNamespace(shape=(8192, 1, 4096))
    assert namespace["project"](owner, x) == 1
    shim.enabled = lambda owner: False
    assert namespace["project"](owner, x) == "native"


def test_reject_wrong_image_layout():
    with pytest.raises(ValueError, match="weight_loader layout"):
        patch_wo_a_loader(NATIVE_LINEAR.replace("def weight_loader", "def weight_loader_v2"))
    with pytest.raises(ValueError, match="weight_loader guard"):
        patch_wo_a_loader(NATIVE_LINEAR.replace("self.prefix", "self.other"))
    with pytest.raises(ValueError, match="projection layout"):
        patch_projection(PROJECTION, cp=False)
    with pytest.raises(ValueError, match="projection layout"):
        patch_projection(PROJECTION.replace("self.wo_a.weight", "self.other.weight"), cp=True)
