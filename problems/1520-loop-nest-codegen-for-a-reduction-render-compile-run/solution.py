import ctypes
import os
import subprocess
import tempfile
import numpy as np


def render_reduce(shape, axes, op="sum", name="reduce"):
    n = len(shape)
    axes = tuple(axes)
    axes_set = set(axes)

    kept = [i for i in range(n) if i not in axes_set]
    reduced = [i for i in range(n) if i in axes_set]

    # row-major strides for input
    in_strides = [1] * n
    for i in range(n - 2, -1, -1):
        in_strides[i] = in_strides[i + 1] * shape[i + 1]

    # row-major strides for output (kept axes only)
    out_shape = [shape[i] for i in kept]
    out_strides = [1] * len(kept)
    for i in range(len(kept) - 2, -1, -1):
        out_strides[i] = out_strides[i + 1] * out_shape[i + 1]
    out_stride_of_axis = {ax: out_strides[k] for k, ax in enumerate(kept)}

    lines = []
    lines.append(f"void {name}(float* restrict out, const float* restrict in) {{")
    indent = 1

    def ind(level):
        return "  " * level

    # ---- output loops (kept axes, in axis order) ----
    for ax in kept:
        lines.append(
            f"{ind(indent)}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{"
        )
        indent += 1

    # ---- accumulator reset (per output element) ----
    if op == "sum":
        lines.append(f"{ind(indent)}float acc = 0.0f;")
    elif op == "max":
        lines.append(f"{ind(indent)}float acc = -INFINITY;")
    else:
        raise ValueError(f"unsupported op: {op!r}")

    # ---- reduce loops (reduced axes, in axis order) ----
    for ax in reduced:
        lines.append(
            f"{ind(indent)}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{"
        )
        indent += 1

    # ---- update ----
    flat = " + ".join(f"r{ax} * {in_strides[ax]}" for ax in range(n))
    if op == "sum":
        lines.append(f"{ind(indent)}acc = acc + in[{flat}];")
    else:  # max
        lines.append(f"{ind(indent)}acc = fmaxf(acc, in[{flat}]);")

    # ---- close reduce loops ----
    for _ in reduced:
        indent -= 1
        lines.append(f"{ind(indent)}}}")

    # ---- write back to out ----
    if kept:
        out_flat = " + ".join(
            f"r{ax} * {out_stride_of_axis[ax]}" for ax in kept
        )
    else:
        out_flat = "0"
    lines.append(f"{ind(indent)}out[{out_flat}] = acc;")

    # ---- close output loops ----
    for _ in kept:
        indent -= 1
        lines.append(f"{ind(indent)}}}")

    lines.append("}")
    return "\n".join(lines)


def run_reduce(shape, axes, x, op="sum"):
    axes = tuple(axes)
    axes_set = set(axes)

    x = np.ascontiguousarray(x, dtype=np.float32)

    out_shape = tuple(shape[i] for i in range(len(shape)) if i not in axes_set)
    out = np.zeros(out_shape, dtype=np.float32)

    code = "#include <math.h>\n" + render_reduce(shape, axes, op=op, name="reduce")

    with tempfile.TemporaryDirectory() as d:
        c_path = os.path.join(d, "kernel.c")
        so_path = os.path.join(d, "kernel.so")

        with open(c_path, "w") as f:
            f.write(code)

        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", "-w", "-lm", c_path, "-o", so_path],
            check=True,
        )

        lib = ctypes.CDLL(so_path)
        fn = getattr(lib, "reduce")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None

        fn(
            out.ctypes.data_as(ctypes.c_void_p),
            x.ctypes.data_as(ctypes.c_void_p),
        )

    return out