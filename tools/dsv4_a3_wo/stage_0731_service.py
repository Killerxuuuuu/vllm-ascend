# SPDX-License-Identifier: Apache-2.0
"""Build a private A/R service tree from the 0731 image, without editing either checkout."""

import argparse
import ast
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2]
DSA = Path("attention/dsa_v1.py")
CP = Path("attention/context_parallel/dsa_cp.py")
LINEAR = Path("ops/linear.py")
TRITON = Path("ops/triton")
KERNEL = "transpose_quant_batch_matmul"
DRIVER = "compare_tqbmm_service.py"

PREFLIGHT = """
from pathlib import Path
import sys
import vllm
import vllm_ascend
from vllm_ascend import envs
from vllm_ascend.utils import adapt_patch

root = Path.cwd() / 'vllm_ascend'
print('vLLM:', vllm.__file__, 'Ascend:', vllm_ascend.__file__, flush=True)
if Path(vllm_ascend.__file__).resolve().parent != root:
    raise RuntimeError('Expected the staged plugin')
if not Path(vllm.__file__).resolve().is_relative_to('/vllm-workspace/vllm'):
    raise RuntimeError('Expected the original image vLLM')
adapt_patch(is_global_patch=True)
from vllm_ascend.attention import dsa_v1, tqbmm_0731
from vllm_ascend.attention.context_parallel import dsa_cp
from vllm_ascend.models import deepseek_v4

mode = int(sys.argv[1])
if envs.VLLM_ASCEND_DSV4_WO_A_TRITON != mode or (tqbmm_0731.PreparedWKN512R is not None) != (mode == 2):
    raise RuntimeError('Unexpected Wo_a implementation')
if dsa_v1.tqbmm_0731 is not tqbmm_0731 or dsa_cp.tqbmm_0731 is not tqbmm_0731:
    raise RuntimeError('Inconsistent Wo_a imports')
print('PASS: 0731 imports, mode =', mode)
"""


def definitions(source, names):
    """Copy only the named definitions; never import the newer platform or MoE code."""
    tree = ast.parse(source)
    result = []
    for name in names:
        matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one definition of {name}, found {len(matches)}")
        node = matches[0]
        lines = source.splitlines()[node.lineno - 1 : node.end_lineno]
        result.append(textwrap.dedent("\n".join(lines)))
    return "\n\n\n".join(result) + "\n"


def service_module(source):
    # Keep the experiment's layout, cache invalidation, CP fallback and launch marker.
    helpers = definitions(
        source,
        (
            "_is_w8a8_dynamic",
            "_get_batched_wo_a_weight",
            "_get_batched_wo_a_scale",
            "_a3_int8_grouped_wo_a",
            "_wo_a_tensor_signature",
            "_a3_int8_grouped_wo_a_for_layer",
        ),
    )
    for suffix in ("weight", "scale"):
        name = f"_get_batched_wo_a_{suffix}"
        helpers = helpers.replace(f"owner.{name}(num_groups)", f"{name}(owner, num_groups)")
    if "owner._get_batched_wo_a_" in helpers:
        raise ValueError("Unexpected Wo_a getter signature")
    constants = [
        ast.unparse(node)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).startswith("A3_WO_A_TRITON_")
    ]
    header = """# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON
from vllm_ascend import envs
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

if HAS_TRITON and envs.VLLM_ASCEND_DSV4_WO_A_TRITON == envs.WO_A_TRITON_WKN512R:
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul import PreparedDynamicWoA, dynamic_quant_grouped_wo_a
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul_v2 import PreparedWKN512R
else:
    PreparedDynamicWoA = PreparedWKN512R = dynamic_quant_grouped_wo_a = None

ACL_FORMAT_FRACTAL_ND = 2


def enabled(owner):
    return (get_ascend_device_type() == AscendDeviceType.A3
            and _is_w8a8_dynamic(owner.wo_a) and owner.wo_a.weight.dtype == torch.int8)


"""
    return header + "\n".join(constants) + "\n\n\n" + helpers


def patch_env(source, experiment):
    if "VLLM_ASCEND_DSV4_WO_A_TRITON" in source:
        raise ValueError("Expected the original 0731 envs.py")
    (table,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.AnnAssign)
        and ast.unparse(node.target) == "env_variables"
        and isinstance(node.value, ast.Dict)
    ]
    mode = definitions(experiment, ["_wo_a_triton_mode"])
    lines = source.splitlines(keepends=True)
    lines.insert(
        table.value.lineno,
        """    # A/R only: 0 = composition (default), 2 = WKN512R. Not sensitive.
    "VLLM_ASCEND_DSV4_WO_A_TRITON": _service_wo_a_mode,
""",
    )
    lines.insert(
        table.lineno - 1,
        f"""WO_A_TRITON_V1 = 1
WO_A_TRITON_WKN512R = 2

{mode}
def _service_wo_a_mode():
    mode = _wo_a_triton_mode()
    if mode == WO_A_TRITON_V1:
        raise ValueError("0731 service snapshot supports only composition and WKN512R")
    return mode


""",
    )
    return "".join(lines)


def patch_projection(source, *, cp):
    """Replace only the native wo_a matmul assignments; keep collectives and wo_b intact."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    expected_calls = 1 if cp else 2
    calls = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "torch_npu.npu_transpose_batchmatmul"
            and [ast.unparse(arg) for arg in node.value.args[:2]] == ["o_proj_input", "self.wo_a.weight"]
        ),
        key=lambda node: node.lineno,
    )
    if len(calls) != expected_calls or "tqbmm_0731" in source:
        raise ValueError(f"Unexpected 0731 projection layout: cp={cp}, found {len(calls)} Wo_a calls")
    for node in reversed(calls):
        if [ast.unparse(target) for target in node.targets] != ["o_proj_input"]:
            raise ValueError("Unexpected Wo_a destination")
        start = node.lineno - 1
        indent = " " * node.col_offset
        original = textwrap.indent("".join(lines[start : node.end_lineno]), "    ")
        lines[start : node.end_lineno] = [
            f"{indent}if tqbmm_0731.enabled(self):\n",
            f"{indent}    o_proj_input = tqbmm_0731._a3_int8_grouped_wo_a_for_layer(\n",
            f"{indent}        self, o_proj_input, o_proj_input.shape[1]\n",
            f"{indent}    )\n",
            f"{indent}else:\n",
            original,
        ]
    last_import = max(
        n.end_lineno
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom)) and n.end_lineno < calls[0].lineno
    )
    lines.insert(last_import, "from vllm_ascend.attention import tqbmm_0731\n")
    return "".join(lines)


def patch_wo_a_loader(source):
    """Only the main matrix may enter the native Wo_a grouping/reload path."""
    guards = [
        node.test
        for cls in ast.parse(source).body
        if isinstance(cls, ast.ClassDef) and cls.name == "AscendColumnParallelLinear"
        for method in cls.body
        if isinstance(method, ast.FunctionDef)
        and method.name == "weight_loader"
        and [arg.arg for arg in method.args.args] == ["self", "param", "loaded_weight"]
        for node in method.body
        if isinstance(node, ast.If) and node.orelse and "Unexpected wo_a weight shape" in ast.unparse(node)
    ]
    if len(guards) != 1:
        raise ValueError("Unexpected 0731 Wo_a weight_loader layout")
    guard = guards[0]
    terms = guard.values if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else [guard]
    if ast.unparse(terms[0]) != "'wo_a' in self.prefix":
        raise ValueError("Unexpected 0731 Wo_a weight_loader guard")
    if any(ast.unparse(term) == "param is self.weight" for term in terms):
        return source
    lines = source.splitlines(keepends=True)
    index, end = terms[0].end_lineno - 1, terms[0].end_col_offset
    lines[index] = lines[index][:end] + " and param is self.weight" + lines[index][end:]
    return "".join(lines)


def stage(native, output):
    base = native.resolve(strict=True) / "vllm_ascend"
    src = EXPERIMENT / "vllm_ascend"
    if output.resolve().is_relative_to(base.resolve()) or output.exists():
        raise ValueError("Choose a new directory outside the native package")
    if not (base / "models/deepseek_v4.py").is_file() or not list(base.glob("vllm_ascend_C*.so")):
        raise ValueError("Expected the 0731 image with deepseek_v4.py and compiled Ascend extension")
    files = {
        DSA: patch_projection((base / DSA).read_text(encoding="utf-8"), cp=False),
        CP: patch_projection((base / CP).read_text(encoding="utf-8"), cp=True),
        LINEAR: patch_wo_a_loader((base / LINEAR).read_text(encoding="utf-8")),
        Path("envs.py"): patch_env(
            (base / "envs.py").read_text(encoding="utf-8"), (src / "envs.py").read_text(encoding="utf-8")
        ),
        Path("attention/tqbmm_0731.py"): service_module((src / DSA).read_text(encoding="utf-8")),
    }
    for suffix in ("", "_v2"):
        path = TRITON / f"{KERNEL}{suffix}.py"
        files[path] = (src / path).read_text(encoding="utf-8")
    # Older images may expose only one of the two slice helpers imported by V2.
    # Keep their other kernels on their original triton_utils module.
    utils = TRITON / "triton_utils.py"
    native_utils = (base / utils).read_text(encoding="utf-8") if (base / utils).is_file() else ""
    if not all(op in native_utils for op in ("extract_slice", "insert_slice")):
        files[TRITON / "tqbmm_utils.py"] = (src / utils).read_text(encoding="utf-8")
        v2 = TRITON / f"{KERNEL}_v2.py"
        files[v2] = files[v2].replace(
            "triton.triton_utils import extract_slice", "triton.tqbmm_utils import extract_slice"
        )
    for path, source in files.items():
        compile(source, str(path), "exec")
    output.mkdir()
    dest = output / "vllm_ascend"
    shutil.copytree(base, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path, source in files.items():
        (dest / path).write_text(source, encoding="utf-8")
    shutil.copy2(EXPERIMENT / DRIVER, output / DRIVER)
    print(f"0731 A/R service snapshot: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("/vllm-workspace/vllm-ascend"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Test both modes in fresh image Python processes")
    args = parser.parse_args()
    stage(args.native, args.output)
    if args.verify:
        for mode in ("0", "2"):
            subprocess.run(
                [sys.executable, "-u", "-c", PREFLIGHT, mode],
                cwd=args.output,
                env={**os.environ, "VLLM_ASCEND_DSV4_WO_A_TRITON": mode},
                check=True,
            )
