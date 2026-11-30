"""Run all CPU/host contract tests against an installed target; device work is disabled."""

import argparse, os, subprocess, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("installed", type = Path)
parser.add_argument("results", type = Path)
args = parser.parse_args()
root = Path(__file__).resolve().parent
target = args.installed.resolve()
out = args.results.resolve()
out.mkdir(exist_ok = False)
env = dict(
    os.environ,
    PYTHONDONTWRITEBYTECODE = "1",
    HF_HUB_OFFLINE = "1",
    TRANSFORMERS_OFFLINE = "1",
    TORCH_DEVICE_BACKEND_AUTOLOAD = "0",
    ASCEND_RT_VISIBLE_DEVICES = "",
    CUDA_VISIBLE_DEVICES = "",
    OMP_NUM_THREADS = "1",
    MKL_NUM_THREADS = "1",
    TORCHINDUCTOR_COMPILE_THREADS = "1",
)
env.pop("PYTHONPATH", None)


def run(name, *arguments):
    # Insert only the tested target. Keep third-party packages in the selected interpreter.
    boot = 'import runpy,sys; target,script,*rest=sys.argv[1:]; sys.path.insert(0,target); sys.argv=[script,*rest]; runpy.run_path(script,run_name="__main__")'
    label = (
        name if not arguments or name != "check_constructor" else name + "-" + str(arguments[-1])
    )
    with (out / (label + ".log")).open("x") as log:
        process = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                boot,
                str(target),
                str(root / (name + ".py")),
                *map(str, arguments),
            ],
            env = env,
            stdout = log,
            stderr = subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError(f"{label} failed with code {process.returncode}. See {log.name}")
    print(label, flush = True)


run("check_installed", target, out / "installed.json")
run(
    "check_operator_install",
    target / "unsloth_pto_backend/entry/operators-v1/source/module_install.py",
)
run("check_private_generation")
run("check_scope", target, out / "scope.json")
for fault in ("healthy", "cleanfail", "drainfail"):
    run("check_constructor", target, out / (fault + ".json"), fault)
