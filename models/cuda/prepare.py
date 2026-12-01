"""Lower the shared model kernel bindings to a CUDA launch ABI at build time."""
from pathlib import Path
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "bonsai": ["kernels", "prefill"],
    "inkling": ["kernels", "vision", "vision_attention", "prefill_attention", "prefill_matmul"],
}
BUILTINS = {
    "thread_position_in_grid": "blockIdx.x * blockDim.x + threadIdx.x",
    "threadgroup_position_in_grid": "blockIdx.x",
    "thread_index_in_threadgroup": "threadIdx.x",
    "thread_index_in_simdgroup": "(threadIdx.x & 31)",
    "simdgroup_index_in_threadgroup": "(threadIdx.x >> 5)",
}


def entry(match):
    name, signature = match.groups()
    bindings, indices = {}, []
    for parameter in signature.split(","):
        binding = re.fullmatch(r"\s*(.+?)\s*\[\[\s*buffer\((\d+)\)\s*\]\]\s*", parameter, re.S)
        if binding:
            decl, number = binding.groups()
            # Scalars in a CUDA parameter block are passed by value.
            bindings[int(number)] = re.sub(r"constant\s+Params\s*&", "const Params ", decl)
        else:
            index = re.fullmatch(r"\s*uint\s+(\w+)\s*\[\[\s*(\w+)\s*\]\]\s*", parameter)
            if not index:
                raise ValueError(f"unsupported parameter in {name}: {parameter}")
            var, builtin = index.groups()
            indices.append(f"const uint {var} = {BUILTINS[builtin]};")
    # Keep binding numbers stable, including skipped argument slots.
    args = [bindings.get(i, f"const void *unused_{i}") for i in range(max(bindings) + 1)]
    return f'extern "C" __global__ void {name}({", ".join(args)}) {{\n' + "\n".join(indices)


def prepare(model, paged):
    files = FILES[model]
    if paged:
        files = ["kernels"] + (["prefill_attention"] if model == "inkling" else [])
    src = "\n".join((ROOT.parent / model / "src" / (f + ".metal")).read_text() for f in files)
    src = re.sub(r"^#include <metal_\w+>", "", src, flags=re.M)
    # Expand model-defined entry point families and select the page-table ABI.
    cpp = [os.environ.get("CC", "cc"), "-E", "-P", "-x", "c++", "-DRINK_CUDA=1", "-"]
    if paged:
        cpp.append("-DRINK_PAGED_KV=1")
    src = subprocess.run(cpp, input=src, text=True, stdout=subprocess.PIPE, check=True).stdout
    src = re.sub(r"kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", entry, src, flags=re.S)
    src = src.replace("using namespace metal;", "").replace("metal::dot", "rink_dot")
    src = re.sub(r"\bthreadgroup\s+(?=(?:const\s+)?\w+\s*\*)", "", src)
    src = re.sub(r"\bthreadgroup\b", "__shared__", src)
    src = re.sub(r"\bdevice\s+", "", src)
    src = re.sub(r"\bconstant\s+", "const ", src)
    # Annotate the device helpers, including function templates.
    src = re.sub(r"^(?:inline\s+)?(\w+\s+\w+\s*\()", r"__device__ __forceinline__ \1", src, flags=re.M)
    primitives = (ROOT / "primitives.cuh").read_text()
    native = (ROOT.parent / model / "src/cuda.cuh").read_text()
    if model == "inkling":
        for header in ["cuda_prefill.cuh", "cuda_attention.cuh"]:
            native += "\n" + (ROOT.parent / model / "src" / header).read_text()
    return "\n".join([primitives, native, src])


if __name__ == "__main__":
    model, out = sys.argv[1:]
    for paged, name in [(False, "kernels"), (True, "paged")]:
        (Path(out) / (name + ".cu")).write_text(prepare(model, paged))
