# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""MXC (Studio "High sandbox") version ladder diagnostic for Windows. CPU only.

For each Microsoft MXC release (newest first) it downloads the npm tarball, checks it against the
registry's sha512 integrity, builds a Studio pin for it on the fly, installs it with Studio's own
installer code into an isolated Studio home, and runs:
  * `wxc-exec --probe` (tier),
  * Studio's live Python probe (a trivial sandboxed `python` run with positive / negative controls),
  * Studio's live Terminal probe with cmd.exe.
A final `studio` arm runs the checked-out branch's own installer with its default pin choice, then
Studio's capability snapshot and setup plan, and prints the MXC version it chose.

Never elevates unless --allow-host-prep is given (CI runners only: they are already administrators;
on a desktop it would raise UAC, which Studio must never do on its own).

Usage:  python mxc_ladder.py --repo <unsloth checkout> --root <scratch dir> [--versions 1.3.0,1.2.0,...]
Writes <root>/ladder.json and prints `MXC_LADDER <arm> ...` summary lines.
"""

from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

DEFAULT_VERSIONS = "1.3.0,1.2.0,1.1.0,1.0.1,1.0.0"
REGISTRY = "https://registry.npmjs.org/@microsoft/mxc-sdk"


def _trim(text, n = 3000):
    text = text or ""
    return text if len(text) <= n else "..." + text[-n:]


def host_facts() -> dict:
    facts = {"python": sys.version, "executable": sys.executable, "machine": platform.machine()}
    try:
        v = sys.getwindowsversion()
        facts["winver"] = dict(
            major = v.major, minor = v.minor, build = v.build, product_type = v.product_type
        )
    except Exception as exc:  # noqa: BLE001
        facts["winver"] = repr(exc)
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
        ) as key:
            for name in (
                "UBR",
                "DisplayVersion",
                "ProductName",
                "EditionID",
                "CurrentBuild",
                "BuildLabEx",
                "InstallationType",
            ):
                try:
                    facts[name] = winreg.QueryValueEx(key, name)[0]
                except OSError:
                    facts[name] = None
    except Exception as exc:  # noqa: BLE001
        facts["registry"] = repr(exc)
    for name in (
        "LOCALAPPDATA",
        "TEMP",
        "USERPROFILE",
        "PROCESSOR_ARCHITECTURE",
        "RUNNER_NAME",
        "ImageOS",
        "ImageVersion",
    ):
        facts[f"env:{name}"] = os.environ.get(name)
    try:
        facts["is_admin"] = bool(__import__("ctypes").windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        facts["is_admin"] = None
    return facts


def owner_install() -> dict:
    """Read-only: the owner's own Studio MXC folder and recent server log lines about MXC / sandbox."""
    home = Path(os.environ.get("USERPROFILE", "")) / ".unsloth" / "studio"
    info = {"home": str(home), "exists": home.is_dir()}
    rt = home / "mxc-runtime"
    if rt.is_dir():
        info["mxc_runtime_listing"] = [
            f"{p.relative_to(rt)} {p.stat().st_size if p.is_file() else 'DIR'}"
            for p in sorted(rt.rglob("*"))[:40]
        ]
        marker = rt / "pin-demoted.json"
        info["pin_demoted"] = (
            marker.read_text(encoding = "utf-8", errors = "replace") if marker.is_file() else None
        )
    logs = sorted(glob.glob(str(home / "logs" / "server" / "*.log")), key = os.path.getmtime)[-6:]
    lines = []
    for log in logs:
        try:
            for line in open(log, encoding = "utf-8", errors = "replace"):
                low = line.lower()
                if "mxc" in low or "sandbox" in low or "wxc" in low:
                    lines.append(f"{os.path.basename(log)}: {line.strip()[:400]}")
        except OSError:
            pass
    info["log_lines"] = lines[-80:]
    info["unsloth_dist"] = [
        os.path.basename(h)
        for h in glob.glob(
            str(home / "unsloth_studio" / "Lib" / "site-packages" / "unsloth-*.dist-info")
        )
    ]
    return info


def fetch_pin_fields(version: str, cache: Path) -> dict:
    """Download the npm tarball once, verify npm's sha512 integrity, and return MxcPin(**fields)."""
    meta = json.loads(urllib.request.urlopen(f"{REGISTRY}/{version}", timeout = 60).read())
    integrity = meta["dist"]["integrity"]
    algo, b64 = integrity.split("-", 1)
    assert algo == "sha512", integrity
    path = cache / f"mxc-sdk-{version}.tgz"
    if not path.is_file():
        data = urllib.request.urlopen(meta["dist"]["tarball"], timeout = 300).read()
        path.write_bytes(data)
    data = path.read_bytes()
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != b64:
        raise RuntimeError(f"{version}: tarball does not match the registry integrity")
    artifacts = {}
    names = {"wxc-exec.exe": "exec", "wxc-host-prep.exe": "prep", "mxc_ffi.dll": "ffi"}
    with tarfile.open(fileobj = io.BytesIO(data), mode = "r:gz") as bundle:
        for member in bundle.getmembers():
            parts = member.name.split("/")
            if (
                len(parts) == 4
                and parts[:2] == ["package", "bin"]
                and parts[3] in names
                and member.isfile()
            ):
                arch = {"x64": "x86_64", "arm64": "arm64"}.get(parts[2])
                if arch is None:
                    continue
                blob = bundle.extractfile(member).read()
                artifacts[(arch, names[parts[3]])] = (
                    member.name,
                    len(blob),
                    hashlib.sha256(blob).hexdigest(),
                )
    return dict(
        version = version,
        revision = meta.get("gitHead") or f"npm-{version}",
        archive_size = len(data),
        archive_sha256 = hashlib.sha256(data).hexdigest(),
        artifacts = artifacts,
    )


def _capture_spawn(mxc_adapter, sink: list):
    original = mxc_adapter.spawn

    def spawn(request, **kwargs):
        proc = original(request, **kwargs)
        communicate = proc.communicate

        def wrapped(*a, **k):
            out, err = communicate(*a, **k)
            sink.append({"output": _trim(out, 2000), "returncode": proc.returncode})
            return out, err

        try:
            proc.communicate = wrapped
        except Exception as exc:  # noqa: BLE001
            sink.append({"wrap_failed": repr(exc)})
        return proc

    mxc_adapter.spawn = spawn
    return original


def _import_studio(repo: Path):
    sys.path.insert(0, str(repo / "studio"))
    sys.path.insert(0, str(repo / "studio" / "backend"))
    from core.inference import mxc_runtime, mxc_adapter, mxc_policy, mxc_probe, wsl_host  # noqa: E402
    import install_mxc_prebuilt as installer  # noqa: E402
    from backend.core.inference import mxc_runtime as inst_runtime  # noqa: E402

    return mxc_runtime, mxc_adapter, mxc_policy, mxc_probe, wsl_host, installer, inst_runtime


def _live(out: dict, label: str, mxc_probe, mxc_adapter, mxc_runtime, executable: str, kind: str):
    sink: list = []
    original = _capture_spawn(mxc_adapter, sink)
    t0 = time.time()
    try:
        ok, reason = mxc_probe._probe(executable, kind)
    except Exception:  # noqa: BLE001
        ok, reason = False, traceback.format_exc()[-1500:]
    finally:
        mxc_adapter.spawn = original
        mxc_runtime.forget_verified_runtime()
    out[f"live:{label}"] = {
        "ok": ok,
        "reason": reason,
        "seconds": round(time.time() - t0, 1),
        "trace": sink if not ok else [],
    }
    return ok


def child_version(repo: Path, home: Path, version: str, cache: Path, allow_host_prep: bool) -> dict:
    os.environ["UNSLOTH_STUDIO_HOME"] = str(home)
    os.environ.pop("UNSLOTH_MXC_PIN", None)
    home.mkdir(parents = True, exist_ok = True)
    mxc_runtime, mxc_adapter, mxc_policy, mxc_probe, wsl_host, installer, inst_runtime = (
        _import_studio(repo)
    )
    out: dict = {"arm": version, "home": str(home)}
    arch = mxc_runtime._expected_architecture()
    fields = fetch_pin_fields(version, cache)
    if (arch, "exec") not in fields["artifacts"]:
        out["skip"] = f"no wxc-exec.exe for {arch}"
        return out
    pin = mxc_runtime.MxcPin(**fields)
    inst_pin = inst_runtime.MxcPin(**fields)
    legacy = pin.has_host_prep
    out["has_host_prep"] = legacy
    out["has_ffi"] = (arch, "ffi") in fields["artifacts"]
    for mod, p in ((mxc_runtime, pin), (inst_runtime, inst_pin)):
        if legacy:
            mod.LEGACY_PIN = p
            mod.PINS = (mod.PRIMARY_PIN, p)
        else:
            mod.PRIMARY_PIN = p
            mod.PINS = (p, mod.LEGACY_PIN)
    os.environ["UNSLOTH_MXC_PIN"] = version  # forced_pin(): this exact version, no auto demotion
    install_dir = home / "mxc-runtime" / f"windows-{arch}"
    t0 = time.time()
    try:
        out["install_changed"] = installer.install_mxc_release(install_dir, inst_pin)
    except Exception as exc:  # noqa: BLE001
        out["install_error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["install_seconds"] = round(time.time() - t0, 1)
    out["selected_pin"] = mxc_runtime.selected_pin().version
    try:
        out["probe_tier"] = mxc_runtime.probe_tier(install_dir, pin = pin)
    except Exception as exc:  # noqa: BLE001
        out["probe_tier"] = None
        out["probe_tier_error"] = f"{type(exc).__name__}: {exc}"
    try:
        raw = subprocess.run(
            [str(install_dir / "wxc-exec.exe"), "--probe"],
            capture_output = True,
            text = True,
            timeout = 90,
            cwd = str(install_dir),
        )
        out["raw_probe"] = {
            "exit": raw.returncode,
            "out": _trim(raw.stdout, 1500),
            "err": _trim(raw.stderr, 600),
        }
    except Exception as exc:  # noqa: BLE001
        out["raw_probe"] = repr(exc)
    if legacy:
        try:
            out["host_prep_missing"] = mxc_runtime.probe_host_prep_steps(
                env = mxc_adapter._control_environment()
            )
        except Exception as exc:  # noqa: BLE001
            out["host_prep_missing"] = f"{type(exc).__name__}: {exc}"
        if out.get("probe_tier") != "base-container":
            admin = bool(host_facts().get("is_admin"))
            out["is_admin"] = admin
            # Only an already elevated runner: elsewhere this would raise a UAC prompt.
            if allow_host_prep and admin and out.get("host_prep_missing"):
                try:
                    out["host_prep_ran"] = installer.prepare_host(install_dir)
                except Exception as exc:  # noqa: BLE001
                    out["host_prep_ran"] = f"{type(exc).__name__}: {exc}"
            os.environ["UNSLOTH_MXC_ALLOW_DACL_FALLBACK"] = "1"
            out["dacl_fallback_enabled"] = mxc_policy.dacl_fallback_enabled()
    _live(out, "python", mxc_probe, mxc_adapter, mxc_runtime, sys.executable, "python")
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    _live(out, "cmd", mxc_probe, mxc_adapter, mxc_runtime, cmd, "terminal")
    if out["has_ffi"] and not legacy:
        os.environ["UNSLOTH_MXC_BACKEND"] = "ffi"
        _live(out, "python_ffi", mxc_probe, mxc_adapter, mxc_runtime, sys.executable, "python")
        os.environ.pop("UNSLOTH_MXC_BACKEND", None)
    return out


def child_studio(repo: Path, home: Path) -> dict:
    """The branch as shipped: its installer's own choice, then Studio's capability + setup plan."""
    os.environ["UNSLOTH_STUDIO_HOME"] = str(home)
    for name in ("UNSLOTH_MXC_PIN", "UNSLOTH_MXC_BACKEND", "UNSLOTH_MXC_ALLOW_DACL_FALLBACK"):
        os.environ.pop(name, None)
    home.mkdir(parents = True, exist_ok = True)
    mxc_runtime, mxc_adapter, mxc_policy, mxc_probe, wsl_host, installer, inst_runtime = (
        _import_studio(repo)
    )
    arch = mxc_runtime._expected_architecture()
    install_dir = home / "mxc-runtime" / f"windows-{arch}"
    out: dict = {
        "arm": "studio",
        "home": str(home),
        "native_machine": wsl_host.native_machine(),
        "windows_release": mxc_runtime._windows_release(),
        "builtin_container_supported": mxc_runtime.builtin_container_supported(
            mxc_runtime._windows_release()
        ),
        "pins": [p.version for p in getattr(mxc_runtime, "PINS", ())],
    }
    t0 = time.time()
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "studio" / "install_mxc_prebuilt.py"),
            "--install-dir",
            str(install_dir),
        ],
        capture_output = True,
        text = True,
        timeout = 1500,
        env = dict(os.environ),
    )
    out["installer_exit"] = proc.returncode
    out["installer_output"] = _trim(proc.stdout + proc.stderr, 2500)
    out["install_seconds"] = round(time.time() - t0, 1)
    marker = home / "mxc-runtime" / "pin-demoted.json"
    out["pin_demoted"] = marker.read_text(encoding = "utf-8") if marker.is_file() else None
    try:
        out["selected_pin"] = mxc_runtime.selected_pin().version
    except Exception as exc:  # noqa: BLE001
        out["selected_pin"] = repr(exc)
    out["install_listing"] = (
        sorted(f"{p.name} {p.stat().st_size}" for p in install_dir.glob("*"))
        if install_dir.is_dir()
        else None
    )
    _live(out, "python", mxc_probe, mxc_adapter, mxc_runtime, sys.executable, "python")
    try:
        from core.inference import os_sandbox, sandbox_setup_plan

        for tool in os_sandbox.ISOLATED_TOOLS:
            target = os_sandbox.tool_isolation_target(tool)
            snap = os_sandbox.capability_snapshot(
                force = True, execution_kind = tool, selected_executable = target
            )
            out[f"capability:{tool}"] = {
                "target": target,
                "available": snap.available,
                "reason": snap.reason,
                "backend": getattr(snap, "backend", None),
            }
        plan = sandbox_setup_plan.detect(force = True).as_dict()
        out["setup_plan"] = {
            k: plan.get(k) for k in ("action", "reason", "elevation", "needs_consent", "steps")
        }
    except Exception:  # noqa: BLE001
        out["capability_error"] = traceback.format_exc()[-2500:]
    return out


def summary_line(name: str, arm: dict) -> str:
    if "fatal" in arm:
        return f"MXC_LADDER {name}: FATAL {arm['fatal'].strip().splitlines()[-1][:300]}"
    if name == "studio":
        caps = {t: arm.get(f"capability:{t}", {}).get("available") for t in ("python", "terminal")}
        return (
            f"MXC_LADDER studio: installer_exit={arm.get('installer_exit')} chose={arm.get('selected_pin')} "
            f"live_python={arm.get('live:python', {}).get('ok')} capability={caps} "
            f"plan={(arm.get('setup_plan') or {}).get('reason')!r} "
            f"installer={arm.get('installer_output', '').strip().splitlines()[-1:]}"
        )
    if "skip" in arm or "install_error" in arm:
        return f"MXC_LADDER {name}: {arm.get('skip') or arm.get('install_error')}"
    lives = {
        k[5:]: (v["ok"] if v["ok"] else f"FAIL({v['reason'][:160]})")
        for k, v in arm.items()
        if k.startswith("live:")
    }
    return f"MXC_LADDER {name}: tier={arm.get('probe_tier')} {arm.get('probe_tier_error', '')[:160]} live={lives}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type = Path, required = True)
    ap.add_argument("--root", type = Path, required = True)
    ap.add_argument("--versions", default = DEFAULT_VERSIONS)
    ap.add_argument("--no-studio-arm", action = "store_true")
    ap.add_argument(
        "--studio-only", action = "store_true", help = "only the checkout's own installer choice"
    )
    ap.add_argument(
        "--allow-host-prep", action = "store_true", help = "CI runners only (already admin)"
    )
    ap.add_argument("--child", default = None)
    args = ap.parse_args()
    args.root = args.root.resolve()
    cache = args.root / "npm-cache"
    cache.mkdir(parents = True, exist_ok = True)
    if args.child:
        try:
            if args.child == "studio":
                result = child_studio(args.repo, args.root / "home_studio")
            else:
                result = child_version(
                    args.repo,
                    args.root / f"home_{args.child}",
                    args.child,
                    cache,
                    args.allow_host_prep,
                )
        except Exception:  # noqa: BLE001
            result = {"arm": args.child, "fatal": traceback.format_exc()[-3000:]}
        print("MXCDIAG_RESULT=" + json.dumps(result, default = repr))
        return 0
    report = {"host": host_facts(), "owner_install": owner_install(), "arms": {}}
    report["repo_head"] = subprocess.run(
        ["git", "-C", str(args.repo), "rev-parse", "HEAD"], capture_output = True, text = True
    ).stdout.strip()
    arms = (
        []
        if args.studio_only
        else [v for v in args.versions.split(",") if v] + ([] if args.no_studio_arm else ["studio"])
    )
    for arm in arms:
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in ("UNSLOTH_MXC_PIN", "UNSLOTH_MXC_BACKEND", "UNSLOTH_MXC_ALLOW_DACL_FALLBACK")
        }
        argv = [
            sys.executable,
            "-u",
            __file__,
            "--repo",
            str(args.repo),
            "--root",
            str(args.root),
            "--child",
            arm,
        ]
        if args.allow_host_prep:
            argv.append("--allow-host-prep")
        try:
            proc = subprocess.run(argv, capture_output = True, text = True, timeout = 1800, env = env)
            line = next(
                (l for l in proc.stdout.splitlines() if l.startswith("MXCDIAG_RESULT=")), None
            )
            report["arms"][arm] = (
                json.loads(line.split("=", 1)[1])
                if line
                else {"fatal": f"exit {proc.returncode}: {_trim(proc.stdout + proc.stderr)}"}
            )
            report["arms"][arm]["child_stderr_tail"] = _trim(proc.stderr, 1500)
        except Exception:  # noqa: BLE001
            report["arms"][arm] = {"fatal": traceback.format_exc()[-2000:]}
        print(summary_line(arm, report["arms"][arm]), flush = True)
    h = report["host"]
    print(
        f"MXC_LADDER host: {h.get('ProductName')} {h.get('DisplayVersion')} build {h.get('CurrentBuild')}.{h.get('UBR')} "
        f"type={h.get('winver')} arch={h.get('env:PROCESSOR_ARCHITECTURE')} admin={h.get('is_admin')}"
    )
    (args.root / "ladder.json").write_text(
        json.dumps(report, indent = 1, default = repr), encoding = "utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
