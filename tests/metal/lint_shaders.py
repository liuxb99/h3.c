#!/usr/bin/env python3
"""Static checks for the Spark R03-B Metal prototypes.

This is not a Metal compiler. It checks the properties that can be checked
without one, and keeps the .metal files and the C references in sync:

  1. balanced braces / parentheses,
  2. every `kernel void` has a unique name and unique [[buffer(n)]] indices,
  3. threadgroup memory declared by a kernel stays within 32 KiB,
  4. no forbidden includes or APIs for the portability target (M3 + M5),
  5. blocking constants match the CPU references in tests/metal/,
  6. the prototype manifest is complete.

Exit status is non-zero on any violation.
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHADER_DIR = ROOT / "shaders" / "spark"
REF_DIR = ROOT / "tests" / "metal"

DTYPE_BYTES = {
    "ushort": 2, "short": 2, "half": 2, "float": 4, "uint": 4, "int": 4,
    "uchar": 1, "char": 1, "bool": 1,
}

# Prototype manifest: kernel name -> shader file.
MANIFEST = {
    "h3_sdpa_paged_rola_bf16": "h3_sdpa_paged_rola_bf16.metal",
    "h3_rola_block_scores": "h3_sdpa_paged_rola_bf16.metal",
    "h3_linear_w4a8_bf16": "h3_linear_w4a8_bf16.metal",
    "h3_spark_sdpa_v2": "h3_sdpa_v2.metal",
    "h3_linear_w4a8_int8_bf16": "h3_linear_w4a8_int8_bf16.metal",
}

FORBIDDEN = [
    ("MetalPerformanceShaders", "prototypes must be plain MSL, not MPS"),
    ("#include <metal_tensor>", "Metal 4 tensor APIs are M5-only; keep the "
                                "prototype portable to M3"),
]

THREADGROUP_LIMIT = 32768

failures: list[str] = []
raw_defines: dict[str, str] = {}
resolved: dict[str, int] = {}


def fail(message: str) -> None:
    failures.append(message)
    print(f"FAIL {message}")


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = _eval_node(node.left), _eval_node(node.right)
        operations = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
            ast.FloorDiv: lambda a, b: a // b,
        }
        for kind, operation in operations.items():
            if isinstance(node.op, kind):
                return operation(left, right)
    raise ValueError("unsupported expression")


def resolve(token: str, seen: tuple[str, ...] = ()) -> int | None:
    """Resolve a #define name (possibly an arithmetic expression) to an int."""
    if token.isdigit():
        return int(token)
    if token in resolved:
        return resolved[token]
    if token not in raw_defines or token in seen:
        return None
    expression = raw_defines[token]
    expression = re.sub(
        r"\b[A-Za-z_]\w*\b",
        lambda match: str(resolve(match.group(0), seen + (token,)))
        if resolve(match.group(0), seen + (token,)) is not None
        else match.group(0),
        expression,
    )
    try:
        tree = ast.parse(expression, mode="eval")
        value = int(_eval_node(tree))
    except (SyntaxError, ValueError):
        return None
    resolved[token] = value
    return value


def strip_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


def check_balance(name: str, source: str) -> None:
    for opening, closing in (("{", "}"), ("(", ")"), ("[", "]")):
        if source.count(opening) != source.count(closing):
            fail(f"{name}: unbalanced {opening}{closing} "
                 f"({source.count(opening)} vs {source.count(closing)})")


def kernel_bodies(source: str) -> dict[str, str]:
    """Split a shader into kernel name -> signature plus body text."""
    bodies: dict[str, str] = {}
    for match in re.finditer(r"kernel\s+void\s+(\w+)\s*\(", source):
        name = match.group(1)
        start = source.index("{", match.end())
        depth = 0
        for index in range(start, len(source)):
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    # Keep the parameter list: buffer attributes live there.
                    bodies[name] = source[match.start():index + 1]
                    break
    return bodies


def check_kernel(name: str, body: str, shader: str) -> None:
    buffers = [int(value) for value in
               re.findall(r"\[\[buffer\((\d+)\)\]\]", body)]
    if len(buffers) != len(set(buffers)):
        fail(f"{shader}:{name}: duplicate [[buffer(n)]] indices {buffers}")
    if not buffers:
        fail(f"{shader}:{name}: no buffer bindings")
    if "[[threadgroup_position_in_grid]]" not in body:
        fail(f"{shader}:{name}: missing threadgroup_position_in_grid")

    used = 0
    for dtype, dims in re.findall(
            r"threadgroup\s+(\w+)\s+\w+((?:\s*\[\s*\w+\s*\])+);", body):
        count = 1
        for dim in re.findall(r"\[\s*(\w+)\s*\]", dims):
            value = resolve(dim)
            if value is None:
                fail(f"{shader}:{name}: unresolved threadgroup dimension {dim}")
                continue
            count *= value
        used += DTYPE_BYTES.get(dtype, 0) * count
    if used > THREADGROUP_LIMIT:
        fail(f"{shader}:{name}: threadgroup memory {used} B exceeds "
             f"{THREADGROUP_LIMIT} B")
    else:
        print(f"  {shader}:{name}: threadgroup {used} B, "
              f"{len(buffers)} buffers")


def check_constants() -> None:
    reference = (REF_DIR / "paged_attention_ref.h").read_text()
    dequant = (REF_DIR / "dequant_ref.h").read_text()
    pairs = [
        ("H3_BLOCK_Q", "H3_REF_BLOCK_Q", reference),
        ("H3_BLOCK_K", "H3_REF_BLOCK_K", reference),
        ("H3_TILE_K", "H3_REF_TILE_K", reference),
        ("H3_PAGE_TOKENS", "H3_REF_PAGE_TOKENS", reference),
        ("H3_BM", "H3_GEMM_REF_BM", dequant),
        ("H3_BN", "H3_GEMM_REF_BN", dequant),
        ("H3_BK", "H3_GEMM_REF_BK", dequant),
    ]
    for shader_name, ref_name, text in pairs:
        match = re.search(rf"#define\s+{ref_name}\s+(\d+)", text)
        if not match:
            fail(f"{ref_name} missing from the C reference")
            continue
        shader_value = resolve(shader_name)
        if shader_value is None:
            fail(f"{shader_name} missing from the shaders")
            continue
        if shader_value != int(match.group(1)):
            fail(f"{shader_name}={shader_value} but "
                 f"{ref_name}={match.group(1)}")
    threads = resolve("H3_THREADS")
    simdgroups = resolve("H3_SIMDGROUPS")
    block_q = resolve("H3_BLOCK_Q")
    if threads and simdgroups and threads != simdgroups * 32:
        fail("H3_THREADS must be H3_SIMDGROUPS * 32")
    if block_q and simdgroups and block_q % simdgroups:
        fail("H3_BLOCK_Q must be divisible by H3_SIMDGROUPS")


def main() -> int:
    shaders = sorted(SHADER_DIR.glob("*.metal"))
    if not shaders:
        fail(f"no shaders under {SHADER_DIR}")
        return 1
    kernels: dict[str, str] = {}
    for path in shaders:
        source = strip_comments(path.read_text())
        print(f"checking {path.relative_to(ROOT)}")
        check_balance(path.name, source)
        for needle, reason in FORBIDDEN:
            if needle in source:
                fail(f"{path.name}: forbidden '{needle}' ({reason})")
        if "#include <metal_stdlib>" not in source:
            fail(f"{path.name}: missing #include <metal_stdlib>")
        if "using namespace metal;" not in source:
            fail(f"{path.name}: missing 'using namespace metal;'")
        for name, value in re.findall(
                r"#define\s+(H3_\w+)\s+([^\n]+)", source):
            raw_defines[name] = value.strip()
        bodies = kernel_bodies(source)
        if not bodies:
            fail(f"{path.name}: no kernel functions")
        for name, body in bodies.items():
            kernels[name] = path.name
            check_kernel(name, body, path.name)

    for name, expected in MANIFEST.items():
        if name not in kernels:
            fail(f"manifest kernel {name} not found in {expected}")
    for name in sorted(set(kernels) - set(MANIFEST)):
        fail(f"kernel {name} is not in the manifest")

    check_constants()

    if failures:
        print(f"\n{len(failures)} problem(s)")
        return 1
    print("\nall shader checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
