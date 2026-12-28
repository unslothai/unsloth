# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import errno
import os
import sys
import time
from pathlib import Path
from typing import Callable, NoReturn, Optional, Sequence, Tuple


def _normalize_standard_streams():
    """Must run before the loggers import: structlog binds stdout at import, so a None stdout is kept."""
    for name, mode in (("stdin", "r"), ("stdout", "w"), ("stderr", "w")):
        if getattr(sys, name, None) is not None:
            continue
        try:
            stream = open(os.devnull, mode, encoding = "utf-8", errors = "replace")
        except Exception:
            # Normalizing must never itself be what kills startup.
            continue
        setattr(sys, name, stream)
        # sys.__stdout__ etc are None too; rich reads sys.__stdout__.fileno() at import.
        if getattr(sys, f"__{name}__", None) is None:
            setattr(sys, f"__{name}__", stream)


_normalize_standard_streams()


def _is_tegra():
    """utils.tegra.is_tegra, inlined: this runs before the backend is on sys.path."""
    try:
        if os.path.exists("/etc/nv_tegra_release"):
            return True
        with open("/proc/device-tree/compatible", "rb") as fh:
            return b"nvidia,tegra" in fh.read()
    except OSError:
        return False


def _fix_torch_cuda_ld_path():
    """Prepends torch's bundled CUDA libs; a foreign LD_LIBRARY_PATH shadows them and breaks import."""
    if sys.platform != "linux":
        return False
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if not ld_path:
        return False
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if not spec or not spec.origin:
            return False
        torch_dir = os.path.dirname(spec.origin)
        site_pkgs = os.path.dirname(torch_dir)
        nvidia_dir = os.path.join(site_pkgs, "nvidia")

        lib_dirs = []
        torch_lib = os.path.join(torch_dir, "lib")
        if os.path.isdir(torch_lib):
            lib_dirs.append(torch_lib)
        # Jetson: JetPack's CUDA stays first (#4862).
        if os.path.isdir(nvidia_dir) and not _is_tegra():
            for sub in sorted(os.listdir(nvidia_dir)):
                lib = os.path.join(nvidia_dir, sub, "lib")
                if os.path.isdir(lib):
                    lib_dirs.append(lib)
        if not lib_dirs:
            return False

        existing = ld_path.split(":")
        if existing[: len(lib_dirs)] == lib_dirs:
            return False  # already at the front, nothing to do

        torch_set = set(lib_dirs)
        cleaned = [p for p in existing if p not in torch_set]
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + cleaned)
        return True
    except Exception:
        return False


_LD_FIXED_SENTINEL = "_UNSLOTH_STUDIO_LD_FIXED"


def _maybe_reexec_for_cuda_ld_path():
    """Only from a true entry point: os.execv replaces the process, so embedders must not re-exec."""
    if _LD_FIXED_SENTINEL in os.environ:
        return
    if not _fix_torch_cuda_ld_path():
        return
    os.environ[_LD_FIXED_SENTINEL] = "1"
    argv = getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv]
    os.execv(sys.executable, argv)


# Suppress C-level dependency warnings globally (e.g. SwigPyPacked).
os.environ["PYTHONWARNINGS"] = "ignore"

backend_dir = Path(__file__).parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# First, so these vars land before anything below can size an OpenMP/BLAS pool. Imports stdlib only.
from utils.cpu_threads import configure_cpu_threads

try:
    configure_cpu_threads()
except ValueError as exc:
    configured = os.environ.get("UNSLOTH_CPU_THREADS")
    raise SystemExit(f"Error: Invalid UNSLOTH_CPU_THREADS value {configured!r}: {exc}") from None

# Run as a script, nothing has turned the loader's error boxes off yet; main.py does it only once it is imported.
if __name__ == "__main__":
    from utils.subprocess_compat import turn_windows_loader_error_boxes_off
    turn_windows_loader_error_boxes_off()

# Windows ROCm lacks a distributed backend, so torchao/xformers die on import; stubs go first.
from core._torchao_stub import (
    alias_torchao_fqn_to_config,
    hide_xformers_built_for_another_torch,
    install_torchao_windows_rocm_stub,
    install_xformers_windows_rocm_stub,
)

install_xformers_windows_rocm_stub()
hide_xformers_built_for_another_torch()
install_torchao_windows_rocm_stub()
alias_torchao_fqn_to_config()

# Conda Python: seed platform._sys_version_cache before attrs/rich/structlog imports or it crashes.
import _platform_compat  # noqa: F401

from loggers import get_logger, install_uvicorn_duplicate_exception_filter
from startup_banner import print_studio_access_banner, print_studio_stop_hint
from utils.host_policy import (
    is_wildcard_host,
    normalize_wildcard_bind_host,
    resolved_bind_address_count,
    published_url_host as _url_host,
    wildcard_ip_versions,
    wildcard_loopback_host,
)

logger = get_logger(__name__)

DISABLE_PUBLIC_CHECK_ENV = "UNSLOTH_STUDIO_DISABLE_PUBLIC_CHECK"


def public_check_disabled() -> bool:
    """True when the operator opts out of the ifconfig.me and check-host.net startup lookups."""
    return os.environ.get(DISABLE_PUBLIC_CHECK_ENV, "").strip().lower() in {"1", "true", "yes"}


def _resolve_lan_ip(ip_version: int = 4) -> str:
    """This machine's own LAN-facing address, with no third-party network call: a UDP route lookup plus
    the active interfaces, and the lookup only fixes the local end of the socket."""
    from lan_access import detect_lan_addresses

    try:
        addresses = detect_lan_addresses(ip_version)
    except Exception:
        addresses = []
    if addresses:
        return addresses[0]
    return "0.0.0.0" if ip_version == 4 else "::"


def _resolve_external_ip() -> str:
    """Internet-facing address, not the LAN one; the last resort skips _resolve_lan_ip's LAN filtering."""
    import socket
    import urllib.request

    # 1. GCE metadata server (<10ms on GCE, times out fast elsewhere).
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip",
            headers = {"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout = 1) as resp:
            ip = resp.read().decode().strip()
            if ip:
                return ip
    except Exception:
        pass

    # 2. Public IP service. Third-party, so skippable; the LAN address below still works.
    if not public_check_disabled():
        try:
            with urllib.request.urlopen("https://ifconfig.me", timeout = 3) as resp:
                ip = resp.read().decode().strip()
                if ip:
                    return ip
        except Exception:
            pass

    # A UDP connect sends nothing; it only fixes the local end.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "0.0.0.0"


def _install_uvicorn_startup_log_rewrite(bind_host: str) -> None:
    """Resolves the network-share host here so no caller can pass in the internet-facing address."""
    import logging
    import re

    display_host = _network_share_host_for_bind(bind_host)
    rewrite_host = is_wildcard_host(bind_host) and bool(display_host) and display_host != bind_host
    new_suffix = "(To stop: press Ctrl+C -- on macOS, Control+C not Command+C)"
    old_suffix_re = re.compile(r"\(Press CTRL\+C to quit\)")
    old_prefix = "Uvicorn running on "
    new_prefix = "Unsloth Studio running on "

    def _rewrite(text: str) -> str:
        if text.startswith(old_prefix):
            text = new_prefix + text[len(old_prefix) :]
        return old_suffix_re.sub(new_suffix, text)

    class _UvicornStartupRewrite(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            try:
                msg = record.msg if isinstance(record.msg, str) else ""
                if (
                    msg.startswith(old_prefix)
                    and isinstance(record.args, tuple)
                    and len(record.args) >= 3
                ):
                    if rewrite_host and record.args[1] == bind_host:
                        record.args = (
                            record.args[0],
                            display_host,
                            record.args[2],
                            *record.args[3:],
                        )
                    record.msg = _rewrite(msg)
                    cmsg = getattr(record, "color_message", None)
                    if isinstance(cmsg, str):
                        record.color_message = _rewrite(cmsg)
            except Exception:
                pass
            return True

    f = _UvicornStartupRewrite()
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).addFilter(f)


def _local_port_open(
    host: str,
    port: int,
    timeout: float = 1.0,
) -> bool:
    import socket
    try:
        with socket.create_connection((host, port), timeout = timeout):
            return True
    except OSError:
        return False


def _working_local_url(port: int) -> "str | None":
    """A working loopback URL (127.0.0.1 or ::1) on this machine; None if neither responds."""
    if _local_port_open("127.0.0.1", port):
        return f"{_url_scheme}://127.0.0.1:{port}"
    if _local_port_open("::1", port):
        return f"{_url_scheme}://[::1]:{port}"
    return None


def _localhost_ipv6_mismatch_url(bind_host: str, port: int) -> "str | None":
    """The IPv4 loopback URL when localhost will not reach 127.0.0.1. Local Unsloth binds to 127.0.0.1,
    and where localhost resolves to IPv6 only (::1), http://localhost:<port> fails or hits a different
    process even though the IPv4 URL works."""
    import socket

    if bind_host != "127.0.0.1" or not port or port <= 0:
        return None

    ipv4_url = f"{_url_scheme}://127.0.0.1:{port}"

    # Only warn once Unsloth is confirmed answering on IPv4 loopback.
    if _working_local_url(port) != ipv4_url:
        return None

    try:
        addr_info = socket.getaddrinfo("localhost", port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except Exception:
        return None

    if not addr_info:
        return None

    has_ipv4_loopback = False
    has_ipv6_loopback = False
    for family, _, _, _, sockaddr in addr_info:
        if family == socket.AF_INET and sockaddr and sockaddr[0] == "127.0.0.1":
            has_ipv4_loopback = True
        elif family == socket.AF_INET6 and sockaddr:
            host = sockaddr[0].split("%", 1)[0]
            if host == "::1":
                has_ipv6_loopback = True

    # Unsloth binds 127.0.0.1 only, so anything on ::1 is another process; only IPv6-only strands.
    if has_ipv6_loopback and not has_ipv4_loopback:
        return ipv4_url
    return None


def _stdout_color_ok() -> bool:
    if os.environ.get("NO_COLOR", "").strip():
        return False
    if os.environ.get("FORCE_COLOR", "").strip():
        return True
    try:
        return sys.stdout.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def _print_localhost_ipv6_mismatch_warning(local_url: str, port: int) -> None:
    use_color = _stdout_color_ok()
    warn_c = "\033[38;5;215;1m" if use_color else ""
    reset = "\033[0m" if use_color else ""

    print(
        f"{warn_c}  Warning: localhost resolves to IPv6 (::1), but Unsloth "
        f"Unsloth is listening on 127.0.0.1 only. Open {local_url} instead of "
        f"{_url_scheme}://localhost:{port}.{reset}",
        flush = True,
    )


def _verify_global_reachability(
    display_host: str,
    port: int,
    wsl_nat: bool = False,
) -> None:
    """Failures are swallowed: a broken check-host.net probe is not a broken Unsloth."""
    global _public_reachable
    # Reset to "unknown" each run; set True/False only when the probe decides.
    _public_reachable = None
    import ipaddress
    import json
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    if not display_host or is_wildcard_host(display_host):
        return

    use_color = _stdout_color_ok()
    dim = "\033[38;5;245m" if use_color else ""
    ok_c = "\033[38;5;120;1m" if use_color else ""
    err_c = "\033[38;5;203;1m" if use_color else ""
    warn_c = "\033[38;5;215;1m" if use_color else ""
    local_url_c = "\033[38;5;108;1m" if use_color else ""
    reset = "\033[0m" if use_color else ""

    url = f"{_url_scheme}://{_url_host(display_host)}:{port}"

    # Private/loopback/link-local addresses aren't globally routable.
    try:
        addr = ipaddress.ip_address(display_host)
        if addr.is_loopback or addr.is_private or addr.is_link_local:
            _public_reachable = False
            if wsl_nat:
                return
            print(
                f"{dim}  Note: {display_host} is a private/LAN address -- "
                f"reachable on this network only, not from the public internet."
                f"{reset}",
                flush = True,
            )
            return
    except ValueError:
        pass

    # The probe hands display_host:port to a third party and asks it to connect.
    if public_check_disabled():
        logger.debug("Skipping the check-host.net probe (%s).", DISABLE_PUBLIC_CHECK_ENV)
        return

    try:
        qs = urllib.parse.urlencode({"host": f"{_url_host(display_host)}:{port}", "max_nodes": 3})
        req = urllib.request.Request(
            f"https://check-host.net/check-tcp?{qs}",
            headers = {
                "Accept": "application/json",
                "User-Agent": "unsloth-studio-reachability/1",
            },
        )
        with urllib.request.urlopen(req, timeout = 5) as resp:
            init = json.loads(resp.read().decode("utf-8", errors = "replace"))
        req_id = init.get("request_id")
        if not req_id:
            return

        results = {}
        deadline = time.monotonic() + 15.0
        poll_req = urllib.request.Request(
            f"https://check-host.net/check-result/{req_id}",
            headers = {
                "Accept": "application/json",
                "User-Agent": "unsloth-studio-reachability/1",
            },
        )
        while time.monotonic() < deadline:
            time.sleep(1.5)
            try:
                with urllib.request.urlopen(poll_req, timeout = 5) as resp:
                    results = json.loads(resp.read().decode("utf-8", errors = "replace"))
            except Exception:
                continue
            if results and all(v is not None for v in results.values()):
                break
            decisive = [
                v
                for v in results.values()
                if isinstance(v, list)
                and v
                and isinstance(v[0], dict)
                and ("time" in v[0] or "error" in v[0])
            ]
            if len(decisive) >= 2:
                break

        ok_nodes = err_nodes = 0
        for v in results.values():
            if not isinstance(v, list) or not v or not isinstance(v[0], dict):
                continue
            if "time" in v[0]:
                ok_nodes += 1
            elif "error" in v[0]:
                err_nodes += 1
        total = ok_nodes + err_nodes

        print("", flush = True)
        if ok_nodes:
            _public_reachable = True
            print(
                f"{ok_c}  Reachability check: {url}/ is reachable from the "
                f"public internet ({ok_nodes}/{total} probe nodes connected).{reset}",
                flush = True,
            )
        elif err_nodes:
            _public_reachable = False
            print(
                f"{err_c}  Reachability check: {url}/ is NOT reachable from "
                f"the public internet ({err_nodes}/{total} probe nodes failed).{reset}",
                flush = True,
            )
            print(
                f"{dim}    Usually a cloud firewall (AWS security group, "
                f"GCP firewall / Azure NSG rule) or home router isn't "
                f"allowing inbound TCP {port}.{reset}",
                flush = True,
            )
            print(
                f"{dim}    No firewall change needed -- SSH local-forward "
                f"from your own computer:{reset}",
                flush = True,
            )
            print(
                f"{dim}        ssh -L {port}:localhost:{port} <user>@{display_host}{reset}",
                flush = True,
            )
            print(
                f"{dim}    then open {_url_scheme}://localhost:{port}/ in your browser.{reset}",
                flush = True,
            )
            local_url = _working_local_url(port)
            if local_url:
                print(
                    f"{local_url_c}  You can access Unsloth Studio locally "
                    f"in the meantime: {local_url}{reset}",
                    flush = True,
                )
        else:
            print(
                f"{warn_c}  Reachability check: probe nodes did not respond "
                f"in time -- could not verify {url}/.{reset}",
                flush = True,
            )
    except urllib.error.URLError:
        pass
    except Exception:
        pass


def _display_host_for_bind(host: str) -> str:
    wildcard_versions = wildcard_ip_versions(host)
    if not wildcard_versions:
        return host
    ipv4_display_host = None
    if 4 in wildcard_versions:
        ipv4_display_host = _resolve_external_ip()
        if not is_wildcard_host(ipv4_display_host):
            return ipv4_display_host
    if 6 in wildcard_versions:
        from lan_access import detect_lan_addresses
        addresses = detect_lan_addresses(6)
        if addresses:
            return addresses[0]
    return ipv4_display_host or "::"


def _start_display_host_resolution(host: str) -> Callable[[], str]:
    """Runs _display_host_for_bind off the main thread so its network lookups overlap the app import.

    Returns a getter that joins and yields the same value, or raises the same exception, as a direct
    call. A non-wildcard bind needs no lookup: no thread, the host itself."""
    if not wildcard_ip_versions(host):
        return lambda: host

    # Imported here, not in the thread, so it never waits on the import lock held by `from main import app`.
    import socket  # noqa: F401
    import ssl  # noqa: F401
    import urllib.request  # noqa: F401
    from threading import Thread

    # main.py installs these before its first connection; the worker connects before main.py runs,
    # so install them here (both idempotent) to keep the OS trust store and the RFC 8305 connector.
    from utils.native_tls import activate_native_tls
    from utils.happy_eyeballs import activate_happy_eyeballs

    activate_native_tls()
    activate_happy_eyeballs()

    outcome: dict = {}

    def _resolve() -> None:
        try:
            outcome["host"] = _display_host_for_bind(host)
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = Thread(target = _resolve, name = "studio-display-host", daemon = True)
    worker.start()

    def _result() -> str:
        worker.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["host"]

    return _result


def _network_share_host_for_bind(host: str) -> str:
    """LAN address for bound families only: a wildcard WAN IP is unroutable; IPv6-only gets no IPv4."""
    wildcard_versions = wildcard_ip_versions(host)
    if not wildcard_versions:
        return host
    for ip_version in wildcard_versions:
        lan_host = _resolve_lan_ip(ip_version)
        if not is_wildcard_host(lan_host):
            return lan_host
    return host


def _is_wsl_nat() -> bool:
    from lan_access import _wsl_networking_mode

    # "unknown" = WSL too old for wslinfo, which is NAT; "none" has no network at all.
    if _wsl_networking_mode() not in ("nat", "unknown"):
        return False
    # Lazy import (every wildcard bind gets here); Docker Desktop containers also read "unknown".
    from utils.paths.file_manager import _in_container

    return not _in_container()


def _print_wsl_windows_hint(port: int) -> None:
    """WSL2 NAT: Windows reaches a wildcard bind via localhost forwarding (#11187)."""
    dim = "\033[38;5;245m" if _stdout_color_ok() else ""
    reset = "\033[0m" if dim else ""
    print(
        f"{dim}  WSL2: open {_url_scheme}://localhost:{port} in a Windows browser. Other devices on your "
        f"network can't reach WSL's NAT address; set networkingMode=mirrored in "
        f"%UserProfile%\\.wslconfig for LAN access.{reset}",
        flush = True,
    )


def _loopback_bind_host_for(host: str) -> str:
    return wildcard_loopback_host(host) or "127.0.0.1"


def _direct_server_url(host: str, port: int) -> "Optional[str]":
    """The API panel's direct (non-tunnel) base, or None when this launch has no address worth publishing. The
    frontend prefers any non-null server_url over the origin the client reached, so publishing
    ``http://0.0.0.0:<port>`` (a wildcard bind with no LAN address: WSL behind NAT, loopback-only) would
    put an unroutable address in the API examples, the desktop agent command and a copied preview link."""
    # A TLS certificate usually names a DNS host, not the LAN IP; the frontend then falls back to its own origin.
    if not port or port <= 0 or _url_scheme == "https":
        return None
    share_host = _network_share_host_for_bind(host)
    if is_wildcard_host(share_host):
        return None
    return f"{_url_scheme}://{_url_host(share_host)}:{port}"


def _tool_policy_notice(host: str, secure: bool, enable_tools: "Optional[bool]") -> str:
    """One-line tool-policy summary for the plain-server startup banner, so a
    network-reachable launch is never silent about code execution."""
    if enable_tools is False:
        return "Server-side tools are DISABLED (--disable-tools)."
    if enable_tools is None:
        return (
            "Server-side tools follow each request's enable_tools; the Unsloth UI's "
            "tool toggles decide. Pass --enable-tools to force them on for every "
            "request."
        )
    state = "ENABLED (--enable-tools)"
    if secure:
        return (
            f"Server-side tools are {state}, reachable via the authenticated "
            "Cloudflare HTTPS tunnel. Anyone with the API key can run code on "
            "this machine. Do not share the API key. Pass --disable-tools to turn off."
        )
    from utils.host_policy import is_external_host

    if is_external_host(host):
        return (
            f"Server-side tools are {state} and this port is network-reachable. "
            "Anyone who can reach it with the API key can run code on this "
            "machine. Do not share the API key. Pass --disable-tools to turn off."
        )
    return f"Server-side tools are {state} for loopback. Pass --disable-tools to turn off."


def _emit_tool_policy_notice(host: str, secure: bool, enable_tools: "Optional[bool]") -> None:
    print(_tool_policy_notice(host, secure, enable_tools), flush = True)


def _emit_secure_startup_output(port: int, enable_tools: "Optional[bool]" = None) -> None:
    """Secure-mode banner: only the Cloudflare link (loopback has no public raw URL)."""
    print("")
    print("🦥 Unsloth Studio is running (secure)")
    print("─" * 52)
    _print_cloudflare_line(secure = True)
    print(f"  On this machine only: http://127.0.0.1:{port}/")
    print("─" * 52)
    _emit_tool_policy_notice("127.0.0.1", True, enable_tools)
    print_studio_stop_hint()


def _emit_startup_output(
    host: str,
    port: int,
    display_host: str,
    secure: bool = False,
    enable_tools: "Optional[bool]" = None,
    lan_addresses: "tuple[str, ...]" = (),
    remote_access_starting: bool = False,
) -> None:
    """A loopback launch with LAN addresses bound is network-reachable, so the banner must say so."""
    if secure:
        _emit_secure_startup_output(port, enable_tools)
        return
    wildcard_bind = is_wildcard_host(host)
    localhost_mismatch_url = _localhost_ipv6_mismatch_url(host, port)
    print_studio_access_banner(
        port = port,
        bind_host = host,
        display_host = display_host,
        # The LAN-device hint needs the LAN address, not display_host, which may be public.
        network_host = _network_share_host_for_bind(host),
        include_stop_hint = False,
        lan_addresses = lan_addresses,
        scheme = _url_scheme,
        remote_access_starting = remote_access_starting,
    )
    if localhost_mismatch_url:
        _print_localhost_ipv6_mismatch_warning(localhost_mismatch_url, port)
    elif wildcard_bind:
        wsl_nat = _is_wsl_nat()
        if wsl_nat:
            _print_wsl_windows_hint(port)
        _verify_global_reachability(display_host, port, wsl_nat = wsl_nat)
        if _url_scheme == "http":  # --cloudflare is refused alongside --ssl-certfile
            _print_cloudflare_line(
                loopback_host = _loopback_bind_host_for(host),
                remote_access_starting = remote_access_starting,
            )
    _emit_tool_policy_notice(lan_addresses[0] if lan_addresses else host, False, enable_tools)
    print_studio_stop_hint()


def _print_cloudflare_line(
    secure: bool = False,
    loopback_host: str = "127.0.0.1",
    remote_access_starting: bool = False,
) -> None:
    from startup_banner import stdout_supports_color

    accent = "\033[38;5;150;1m"
    warn = "\033[38;5;215;1m"
    reset = "\033[0m"
    color = stdout_supports_color()

    def _emit(text: str, style: str = "") -> None:
        print(f"{style}{text}{reset}" if (color and style) else text)

    if _cloudflare_url:
        if _public_reachable is False:
            _emit(f"  Use the secure link access via Cloudflare instead: {_cloudflare_url}", accent)
        else:
            _emit(f"  Secure link access via Cloudflare: {_cloudflare_url}", accent)
        if not secure:
            if _public_reachable is True:
                _emit(
                    "  Cloudflare tunnel: ON. This Cloudflare URL is PUBLIC, and the "
                    "raw port is also publicly reachable. --no-cloudflare disables "
                    f"only the Cloudflare URL; bind {loopback_host} or close firewall "
                    "access to keep Unsloth private.",
                    warn,
                )
            else:
                _emit(
                    "  Cloudflare tunnel: ON. This is a PUBLIC internet URL: anyone "
                    "who has it can reach this Unsloth. Relaunch with --no-cloudflare "
                    f"to disable the Cloudflare URL; bind {loopback_host} or close "
                    "firewall access to keep Unsloth private.",
                    warn,
                )
        return
    if remote_access_starting:
        # The banner already announces the saved auto-start tunnel; "OFF" would contradict it.
        if _public_reachable is True:
            _emit(
                "  The raw port is also reachable from the public internet (see the "
                "reachability check above): --no-cloudflare skips only the Cloudflare URL; "
                f"bind {loopback_host} or close firewall access to keep Unsloth private.",
                warn,
            )
        return
    if _cloudflare_requested:
        if _public_reachable is True:
            _emit(
                "  Cloudflare tunnel: requested but failed to start. The raw port is "
                "still reachable from the public internet (see the reachability check "
                "above): anyone who can reach it can access this Unsloth.",
                warn,
            )
        elif _public_reachable is False:
            _emit(
                "  Cloudflare tunnel: requested but failed to start. Unsloth is reachable "
                "on your local network only (no public link).",
                warn,
            )
        else:
            _emit(
                "  Cloudflare tunnel: requested but failed to start. There is no "
                "Cloudflare public link. Raw port reachability was not verified; "
                f"bind {loopback_host} or close firewall access to keep Unsloth private.",
                warn,
            )
    elif _cloudflare_flag:
        if _public_reachable is True:
            _emit(
                "  Cloudflare tunnel: OFF for this mode. The raw port is still "
                "reachable from the public internet (see the reachability check above): "
                "anyone who can reach it can access this Unsloth.",
                warn,
            )
        elif _public_reachable is False:
            _emit(
                "  Cloudflare tunnel: OFF for this mode. Unsloth is reachable on your "
                "local network only (no public link)."
            )
        else:
            _emit(
                "  Cloudflare tunnel: OFF for this mode. There is no Cloudflare public "
                "link. Raw port reachability was not verified; "
                f"bind {loopback_host} or close firewall access to keep Unsloth private.",
                warn,
            )
    elif _cloudflare_flag is False or _cloudflare_flag is None:
        # None = off by default (no flag); False = explicit --no-cloudflare.
        _reason = "default" if _cloudflare_flag is None else "--no-cloudflare"
        if _public_reachable is True:
            _emit(
                f"  Cloudflare tunnel: OFF ({_reason}). The raw port is still "
                "reachable from the public internet (see the reachability check above): "
                "pass --cloudflare to also expose a public Cloudflare HTTPS link, or "
                f"bind {loopback_host} to keep Unsloth private.",
                warn,
            )
        elif _public_reachable is False:
            _emit(
                f"  Cloudflare tunnel: OFF ({_reason}). Unsloth is reachable on your "
                "local network only. Pass --cloudflare to expose a public "
                "Cloudflare HTTPS link."
            )
        else:
            _emit(
                f"  Cloudflare tunnel: OFF ({_reason}). There is no Cloudflare "
                "public link. Raw port reachability was not verified; pass --cloudflare "
                "to expose a public Cloudflare HTTPS link, or "
                f"bind {loopback_host} or close firewall access to keep Unsloth private.",
                warn,
            )


def _get_pid_on_port(port: int) -> "tuple[int, str] | None":
    """(pid, name) listening on port; None without psutil so callers still report the conflict."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        for conn in psutil.net_connections(kind = "tcp"):
            if conn.status == "LISTEN" and conn.laddr.port == port:
                if conn.pid is None:
                    return None
                try:
                    proc = psutil.Process(conn.pid)
                    return (conn.pid, proc.name())
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    return (conn.pid, "<unknown>")
    except (psutil.AccessDenied, OSError) as e:
        # net_connections() needs elevated privileges on some platforms.
        logger.debug("Failed to scan network connections for port %s: %s", port, e)
    return None


def _bind_addresses(host: str, port: int) -> "set[str]":
    """Every address host resolves to; localhost gives both 127.0.0.1 and ::1, so record all of them."""
    import socket

    try:
        infos = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError:
        return {host}
    return {info[4][0] for info in infos} or {host}


def _addresses_collide(recorded: "str | None", host: str, port: int) -> bool:
    """Would recorded addresses block a bind to host; unknown or wildcard on either side collides."""
    if not recorded or is_wildcard_host(host):
        return True
    listed = {a.strip() for a in recorded.split(",") if a.strip()}
    if not listed or any(is_wildcard_host(address) for address in listed):
        return True
    return bool(listed & _bind_addresses(host, port))


def _is_port_free(host: str, port: int) -> bool:
    """Wildcard binds also check loopback: an SSH tunnel can hold 127.0.0.1 while 0.0.0.0 succeeds."""
    import socket

    sockets = []
    bound = []
    try:
        addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
        seen = set()
        for family, socktype, proto, _, sockaddr in addr_info:
            key = (family, socktype, proto, sockaddr)
            if key in seen:
                continue
            seen.add(key)
            bound.append((family, sockaddr))
            probe = socket.socket(family, socktype, proto)
            sockets.append(probe)
            # Windows SO_REUSEADDR lets a probe bind a live port; POSIX keeps it for TIME_WAIT.
            if sys.platform != "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
                probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            probe.bind(sockaddr)
        if not sockets:
            return False
    except OSError:
        return False
    finally:
        for probe in sockets:
            probe.close()

    # Connect decides: a bind can succeed beside a live listener. Short timeout: Windows ~2s.
    if is_wildcard_host(host):
        targets = [
            (socket.AF_INET, ("127.0.0.1", port)),
            (socket.AF_INET6, ("::1", port)),
        ]
    else:
        targets = bound
    for family, sockaddr in targets:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.25)
                result = s.connect_ex(sockaddr)
                if result == 0:
                    return False
                # Windows times out on a full-backlog listener exactly as on a free port.
                if result not in _CONNECT_REFUSED and _listener_collides(sockaddr[0], port):
                    return False
        except OSError:
            continue

    return True


_CONNECT_REFUSED = {errno.ECONNREFUSED, 10061}  # WSAECONNREFUSED


def _listener_collides(address: str, port: int) -> bool:
    """A same-family listener on *port* at *address* or its wildcard; a v6-only ``::`` shares the port
    with IPv4. Best effort: no psutil means no."""
    import socket

    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    try:
        import psutil
        listeners = [
            c.laddr[0]
            for c in psutil.net_connections(kind = "tcp")
            if c.status == psutil.CONN_LISTEN
            and c.family == family
            and c.laddr
            and c.laddr[1] == port
        ]
    except Exception:
        return False
    return any(_addresses_collide(listener, address, port) for listener in listeners)


def _find_free_port(
    host: str,
    start: int,
    max_attempts: int = 20,
    avoid_own_studio: bool = False,
) -> int:
    """Find a free port from `start`, trying up to max_attempts ports. ``avoid_own_studio`` aborts rather
    than skipping past one of our own servers in the fallback range, which would start a duplicate."""
    for offset in range(max_attempts):
        candidate = start + offset
        if _is_port_free(host, candidate):
            return candidate
        if avoid_own_studio:
            own = _own_studio_on_port(candidate, host)
            if own is not None:
                _abort_already_running(own, candidate)
    raise RuntimeError(f"Could not find a free port in range {start}-{start + max_attempts - 1}")


from utils.paths.storage_roots import studio_root as _studio_root
from utils.pid_records import (
    RecordedStart,
    linux_process_identity,
    recorded_start,
    pid_start_matches,
)

# Legacy single-instance file; still read so `stop` finds an older build's server.
_PID_FILE = _studio_root() / "studio.pid"
PID_FILE_GLOB = "studio-*.pid"
# Not a .pid: PID_FILE_GLOB readers expect a bound server with a port in the name.
STARTUP_MARKER_GLOB = "studio-starting-*.marker"
_OWN_STARTUP_MARKERS: "list[Path]" = []
_STARTUP_MARKER_HOOK_REGISTERED = False


def _pid_file_for_port(port: int) -> Path:
    # PID in the name: 127.0.0.1 and ::1 can share a port.
    return _studio_root() / f"studio-{port}-{os.getpid()}.pid"


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        pass
    if sys.platform == "win32":
        # os.kill(pid, 0) raises for every pid on Windows.
        import subprocess

        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH", "/FO", "CSV"],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
            )
        except Exception:
            # An uncertain probe must not erase a live backend's record.
            return True
        if out.returncode != 0:
            return True
        return f'"{int(pid)}"' in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _process_create_time(pid: int) -> "float | None":
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def _read_pid_record(path: Path) -> "tuple[int, RecordedStart, str | None] | None":
    try:
        lines = path.read_text(encoding = "utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if not lines or not lines[0].strip().isdigit():
        return None
    try:
        # isdigit() is not enough: a superscript two passes it but int() rejects it.
        pid = int(lines[0].strip())
    except ValueError:
        return None
    # kill(0) signals our whole process group; kill(1) is init. Never either.
    if pid < 2:
        return None
    created = recorded_start(lines)
    address = lines[2].strip() if len(lines) > 2 and lines[2].strip() else None
    return pid, created, address


def _pid_is_studio_backend(pid: int, created_times: "Sequence[RecordedStart]" = ()) -> bool:
    return pid_start_matches(pid, created_times, _process_create_time)


def _own_studio_on_port(port: int, host: str) -> "int | None":
    """PID of our own server on port for host, read from our PID records since psutil may be absent."""
    try:
        paths = list(_studio_root().glob(f"studio-{port}-*.pid"))
    except OSError:
        return None
    for path in paths:
        record = _read_pid_record(path)
        if record is None:
            continue
        pid, created, address = record
        if not _pid_alive(pid):
            # Pruning is a courtesy; an undeletable record must not abort startup.
            try:
                path.unlink(missing_ok = True)
            except OSError:
                pass
            continue
        if not _addresses_collide(address, host, port):
            continue
        if _pid_is_studio_backend(pid, [created]):
            return pid
    return _legacy_studio_on_port(port)


def _legacy_studio_on_port(port: int) -> "int | None":
    """A pre-upgrade server recorded only its PID, so match it to the listener. Falling back past one leaves it
    running while `_write_pid_file` overwrites the only record of it. When the listener is unknowable,
    assume it is ours."""
    record = _read_pid_record(_PID_FILE)
    if record is None:
        return None
    pid, created, _address = record
    if not _pid_alive(pid):
        return None
    # Only count a record still matching the live process; a stale one may share a reused PID.
    for other in _per_port_records():
        if other and other[0] == pid and _pid_is_studio_backend(pid, [other[1]]):
            return None
    blocker = _get_pid_on_port(port)
    if blocker is not None and blocker[0] != pid:
        return None
    if not _pid_is_studio_backend(pid, [created]):
        return None
    return pid


def _pid_record_version(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    # Reading the record can change atime without replacing or rewriting it.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _prune_dead_pid_records() -> None:
    """Needs the cache lock; epoch drift is not proof of death, so recheck file and PID before unlinking."""
    me = os.getpid()
    for pattern in (STARTUP_MARKER_GLOB, PID_FILE_GLOB):
        try:
            paths = list(_studio_root().glob(pattern))
        except OSError:
            continue
        for path in paths:
            if path in _OWN_STARTUP_MARKERS or path == _OWN_PID_FILE:
                continue
            try:
                before = _pid_record_version(path)
                record = _read_pid_record(path)
                if record is None or record[0] == me or _pid_alive(record[0]):
                    continue
                if path.stem.rsplit("-", 1)[-1] != str(record[0]):
                    continue
                if _read_pid_record(path) != record or _pid_record_version(path) != before:
                    continue
                if not _pid_alive(record[0]):
                    path.unlink(missing_ok = True)
            except OSError:
                continue


def write_startup_marker() -> None:
    """Written before uvicorn starts, under the cache-clear lock, so a sibling cannot miss it."""
    me = os.getpid()
    created = _process_create_time(me)
    identity = linux_process_identity(me)
    body = f"{me}\n{created if created is not None else ''}\n\n{identity or ''}\n"
    try:
        from utils.cache_cleanup import compiled_cache_lock, LOCK_BUSY, LOCK_HELD
    except Exception:
        import contextlib
        compiled_cache_lock = lambda **kwargs: contextlib.nullcontext()
        LOCK_BUSY, LOCK_HELD = "busy", "held"
    # A longer budget than a clear takes: publishing behind a holder that is mid-rmtree is the case worth
    # waiting out. Publishing anyway if the wait runs out is still right, because a marker that never appears
    # makes this backend invisible.
    with compiled_cache_lock(timeout = 30.0) as lock_state:
        if lock_state == LOCK_HELD:
            _prune_dead_pid_records()
        published_unlocked = lock_state == LOCK_BUSY
        if published_unlocked:
            logger.warning(
                "Publishing the startup marker without the cache lock: another backend "
                "has held it for 30s"
            )
        directory = _studio_root()
        path = directory / f"studio-starting-{me}.marker"
        try:
            directory.mkdir(parents = True, exist_ok = True)
            # Same layout as a per-port record; unknown start time is a blank line.
            path.write_text(body, encoding = "utf-8")
            # Not appended twice: the PID-named path is the same file, and a duplicate would be retried on exit.
            if path not in _OWN_STARTUP_MARKERS:
                _OWN_STARTUP_MARKERS.append(path)
        except OSError:
            pass
    if not _OWN_STARTUP_MARKERS:
        return
    import atexit

    # Register before the wait so an interrupt still removes the marker.
    global _STARTUP_MARKER_HOOK_REGISTERED
    if not _STARTUP_MARKER_HOOK_REGISTERED:
        atexit.register(_remove_startup_marker)
        _STARTUP_MARKER_HOOK_REGISTERED = True
    if published_unlocked:
        _wait_out_a_running_cache_clear(compiled_cache_lock, LOCK_BUSY)


# Not how long a clear takes: how long before starting beats refusing to start.
_CACHE_CLEAR_WAIT_SECONDS = 300.0


def _wait_out_a_running_cache_clear(compiled_cache_lock, lock_busy) -> None:
    """Must block until the cache clear ends, not return while another deletes it; OS lock frees on exit."""
    with compiled_cache_lock(timeout = _CACHE_CLEAR_WAIT_SECONDS) as state:
        if state == lock_busy:
            logger.warning(
                "Starting while another backend is still clearing the compiled cache: "
                "it has held the lock for %ss. Compiled modules may be removed underneath "
                "this one and recompiled.",
                int(30.0 + _CACHE_CLEAR_WAIT_SECONDS),
            )


# Outlast a typical Windows indexer/scanner holding the file.
_MARKER_REMOVAL_ATTEMPTS = 5
_MARKER_REMOVAL_BACKOFF_SECONDS = 0.2


def _remove_startup_marker() -> None:
    """A path leaves the list only once unlinked; a leftover marker would pin the compiled cache."""
    import time

    remaining = []
    while _OWN_STARTUP_MARKERS:
        path = _OWN_STARTUP_MARKERS.pop()
        for attempt in range(_MARKER_REMOVAL_ATTEMPTS):
            try:
                path.unlink(missing_ok = True)
                break
            except OSError:
                if attempt + 1 == _MARKER_REMOVAL_ATTEMPTS:
                    # Still tracked, so the atexit hook and any later call retry; this is a floor, not the only chance.
                    remaining.append(path)
                    break
                time.sleep(_MARKER_REMOVAL_BACKOFF_SECONDS)
    _OWN_STARTUP_MARKERS.extend(remaining)


def _record_written_at(path: Path) -> float:
    """When *path* was last written, or 0.0 when the filesystem will not say. 0.0 makes an unreadable time the
    oldest possible, so it never wins the "which statement about this PID came last" comparison below."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _timed_records() -> "list[tuple[tuple[int, RecordedStart, str | None], float]]":
    """Every startup marker and per-port record, each with its write time."""
    paths: "list[Path]" = []
    for pattern in (STARTUP_MARKER_GLOB, PID_FILE_GLOB):
        try:
            paths.extend(_studio_root().glob(pattern))
        except OSError:
            continue
    found = []
    for path in paths:
        record = _read_pid_record(path)
        if record is not None:
            found.append((record, _record_written_at(path)))
    return found


def _legacy_record() -> "tuple[tuple[int, RecordedStart, str | None], float] | None":
    try:
        if not _PID_FILE.is_file():
            return None
    except OSError:
        return None
    record = _read_pid_record(_PID_FILE)
    return None if record is None else (record, _record_written_at(_PID_FILE))


def _sibling_is_running(pid: int) -> bool:
    """Not a zombie: zombies answer kill(0) and can persist under a non-reaping PID 1, pinning the cache."""
    if not _pid_alive(pid):
        return False
    try:
        from utils.process_lifetime import _pid_is_zombie
    except Exception:  # noqa: BLE001
        return True
    return not _pid_is_zombie(pid)


def _live_sibling(records: "list", me: int, timed: "list") -> "int | None":
    for entry in records:
        if entry is None:
            continue
        record, written_at = entry
        pid, created, _address = record
        if pid == me or not _sibling_is_running(pid):
            continue
        # studio.pid has no start time, so corroborate against timestamped records for this PID; only
        # records no older than it count (a reused PID must not clear a live legacy backend's cache).
        corroborating = [
            other[1]
            for other, other_written in timed
            if other[0] == pid and other_written >= written_at
        ]
        if _pid_is_studio_backend(pid, [created] + corroborating):
            return pid
    return None


def live_sibling_backend() -> "int | None":
    """Another live backend PID or None, from startup marker and studio.pid; run before _write_pid_file."""
    me = os.getpid()
    timed = _timed_records()
    return _live_sibling(timed + [_legacy_record()], me, timed)


def _per_port_records() -> "list[tuple[int, RecordedStart, str | None] | None]":
    try:
        return [_read_pid_record(p) for p in _studio_root().glob(PID_FILE_GLOB)]
    except OSError:
        return []


def _resolve_port(
    host: str,
    port: int,
    avoid_own_studio: bool = True,
) -> int:
    """The requested port, or the next free one. With ``avoid_own_studio`` this aborts rather than falling back
    past one of our own servers, on *port* itself or anywhere in the fallback range, since skipping one is
    what strands it."""
    if _is_port_free(host, port):
        return port
    if avoid_own_studio:
        own = _own_studio_on_port(port, host)
        if own is not None:
            _abort_already_running(own, port)
    return _find_free_port(host, port + 1, avoid_own_studio = avoid_own_studio)


def _abort_already_running(pid: int, port: int) -> "NoReturn":
    print(
        f"Error: Unsloth Studio is already running on port {port} (PID {pid}). Run "
        "`unsloth studio stop` first, or start this one on a different --port.",
        file = sys.stderr,
        flush = True,
    )
    sys.exit(1)


# Direct launches bypass the CLI's env re-export; export custom roots so unsloth-zoo's
# import-time LLAMA_CPP_DEFAULT_DIR sees them. Skip legacy-default.
try:
    _LEGACY_STUDIO_ROOT = (Path.home() / ".unsloth" / "studio").resolve()
except (OSError, ValueError):
    _LEGACY_STUDIO_ROOT = Path.home() / ".unsloth" / "studio"
try:
    _STUDIO_ROOT_RESOLVED = _studio_root().resolve()
except (OSError, ValueError):
    _STUDIO_ROOT_RESOLVED = _studio_root()
from utils.paths.storage_roots import unsloth_home as _unsloth_home

_MASTER_ROOT = _unsloth_home()
# A master root at the legacy path still owns runtimes beside it.
if _STUDIO_ROOT_RESOLVED != _LEGACY_STUDIO_ROOT or _MASTER_ROOT is not None:
    if not os.environ.get("UNSLOTH_STUDIO_HOME"):
        os.environ["UNSLOTH_STUDIO_HOME"] = str(_STUDIO_ROOT_RESOLVED)
    # Runtimes sit at the master root, beside studio/.
    _MANAGED_ROOT = _MASTER_ROOT or _STUDIO_ROOT_RESOLVED
    _MANAGED_LLAMA_CPP_PATH = _MANAGED_ROOT / "llama.cpp"
    if not os.environ.get("UNSLOTH_LLAMA_CPP_PATH"):
        os.environ["UNSLOTH_LLAMA_CPP_PATH"] = str(_MANAGED_LLAMA_CPP_PATH)
    # CLI or launchers may pre-export this path; mark it managed, leaving other env pins explicit.
    from utils.llama_cpp_path_settings import mark_managed_llama_cpp_path

    mark_managed_llama_cpp_path(_MANAGED_LLAMA_CPP_PATH)

# Declare unsloth present so unsloth_zoo's install guard passes on a clean install.
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
# Studio decides training / export / chat-only from its own hardware detection, so keep
# `import unsloth` refusing on a GPU-less host here instead of loading the CPU training backend.
# A training worker on a host Studio trains on CPU opts back in (core/training/worker.py).
os.environ.setdefault("UNSLOTH_DISABLE_CPU_FALLBACK", "1")


_OWN_PID_FILE: "Path | None" = None


def _write_pid_file(port: int, host: str = ""):
    """Record this PID under its own port so `stop` can find every server."""
    global _OWN_PID_FILE
    path = _pid_file_for_port(port)
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
    except OSError:
        pass
    try:
        # Start time pins the record to this process; the bind address shows if it would block a launch.
        created = _process_create_time(os.getpid())
        address = ",".join(sorted(_bind_addresses(host, port))) if host else ""
        identity = linux_process_identity(os.getpid())
        body = f"{os.getpid()}\n{'' if created is None else repr(created)}\n{address}\n{identity or ''}\n"
        # Write-then-rename so a concurrent stop never reads a truncated record and deletes it.
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(body, encoding = "utf-8")
            os.replace(tmp, path)
        finally:
            # Scratch file is removed if os.replace fails; it lacks the .pid suffix, so no glob picks it up.
            tmp.unlink(missing_ok = True)
    except OSError:
        pass
    else:
        _OWN_PID_FILE = path
    # An older CLI stop reads only this file and expects a bare PID; write it independently of the per-port record, which may fail.
    try:
        # Never take it from a running server: a pre-upgrade server is recorded only here.
        prior = _read_pid_record(_PID_FILE) if _PID_FILE.is_file() else None
        if prior is None or prior[0] == os.getpid() or not _pid_alive(prior[0]):
            _PID_FILE.write_text(str(os.getpid()), encoding = "utf-8")
    except OSError:
        pass


def _legacy_heir() -> "int | None":
    """A live sibling's PID to inherit studio.pid, since an older CLI reads only that file."""
    try:
        paths = sorted(_studio_root().glob(PID_FILE_GLOB))
    except OSError:
        return None
    for path in paths:
        if _OWN_PID_FILE is not None and path == _OWN_PID_FILE:
            continue
        record = _read_pid_record(path)
        if record is None or record[0] == os.getpid():
            continue
        if _pid_alive(record[0]) and _pid_is_studio_backend(record[0], [record[1]]):
            return record[0]
    return None


def _remove_pid_file():
    """Removes this process PID records, keeps the startup marker a backend still importing from the cache needs; must not raise or abandon exit."""
    if _OWN_PID_FILE is not None:
        try:
            record = _read_pid_record(_OWN_PID_FILE) if _OWN_PID_FILE.is_file() else None
            if record is not None and record[0] == os.getpid():
                _OWN_PID_FILE.unlink(missing_ok = True)
        except OSError:
            pass
    try:
        record = _read_pid_record(_PID_FILE) if _PID_FILE.is_file() else None
        if record is not None and record[0] == os.getpid():
            # Hand the pointer to a live sibling rather than deleting it: older CLIs read only this file, so deleting it strands that sibling.
            heir = _legacy_heir()
            if heir is None:
                _PID_FILE.unlink(missing_ok = True)
            else:
                _PID_FILE.write_text(str(heir), encoding = "utf-8")
    except OSError:
        pass


# Windows terminates the process ~5s after a close event, so leave a margin.
_CONSOLE_SHUTDOWN_BUDGET = 4.5


# CTRL_CLOSE, CTRL_LOGOFF and CTRL_SHUTDOWN (2, 5, 6) are handled; Ctrl+C and Ctrl+Break (0, 1) are excluded: Python delivers them as signals.
_CONSOLE_SHUTDOWN_EVENTS = (2, 5, 6)


def _console_event_is_shutdown(event: int) -> bool:
    return event in _CONSOLE_SHUTDOWN_EVENTS


_CONSOLE_SYSTEM_SHUTDOWN_EVENTS = (5, 6)


def _run_console_shutdown(shutdown) -> None:
    try:
        shutdown()
    except Exception as error:
        logger.warning("Console-close cleanup failed: %s", error)
    # Windows kills the process soon after this returns: wait for the server's cleanup and the session log tail.
    cleanup_done = getattr(_server, "cleanup_done", None)
    if cleanup_done is not None:
        cleanup_done.wait(timeout = _CONSOLE_SHUTDOWN_BUDGET)
    _drain_session_log(timeout = 2.0)


# Not a signal handler: Windows runs this off the main thread, where signal.signal() raises.
def _console_shutdown() -> None:
    _server.open_request_grace = _OPEN_REQUEST_GRACE_SHORT
    _graceful_shutdown(_server)
    _shutdown_event.set()


def _install_windows_console_handler(shutdown) -> bool:
    """Closing the console skips signal handlers and atexit; Windows kills the process ~5s later, so shutdown takes no args and must not touch signal.signal."""
    if sys.platform != "win32":
        return False
    if "_WINDOWS_CONSOLE_HANDLER" in globals():
        return True
    try:
        import ctypes
        from ctypes import wintypes

        HANDLER = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        import threading

        def _on_console_event(event: int) -> bool:
            if _console_event_is_shutdown(event):
                if event in _CONSOLE_SYSTEM_SHUTDOWN_EVENTS:
                    from utils.gpu_stop import note_system_shutdown
                    note_system_shutdown()
                worker = threading.Thread(
                    target = _run_console_shutdown, args = (shutdown,), daemon = True
                )
                worker.start()
                worker.join(timeout = _CONSOLE_SHUTDOWN_BUDGET)
                return True
            # Ctrl+C/Ctrl+Break already arrive as signals; pass them on rather than shutting down twice.
            return False

        callback = HANDLER(_on_console_event)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.SetConsoleCtrlHandler.argtypes = [HANDLER, wintypes.BOOL]
        kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
        if not kernel32.SetConsoleCtrlHandler(callback, True):
            logger.warning(
                "Could not install the console-close handler (WinError %s); closing the "
                "window will skip subprocess cleanup.",
                ctypes.get_last_error(),
            )
            return False
        # Hold a reference: a collected callback leaves Windows calling into freed memory.
        globals()["_WINDOWS_CONSOLE_HANDLER"] = callback
        logger.info("Console-close handler installed")
        return True
    except Exception as error:
        logger.warning("Could not install the console-close handler: %s", error)
        return False


def _note_quit_signal():
    from utils.process_lifetime import mark_quit_signal_received
    mark_quit_signal_received()


def _forget_running_models() -> None:
    try:
        guard = sys.modules.get("core.inference.pc_restart_guard")
        if guard is not None:
            guard.note_exit()
    except Exception as e:
        logger.warning("Could not clear the running models file: %s", e)


def _forget_running_models_on_hangup() -> None:
    """A closed terminal still ends Studio at once; unless nohup already ignores that signal."""
    import signal

    hangup = getattr(signal, "SIGHUP", None)
    if hangup is None or signal.getsignal(hangup) != signal.SIG_DFL:
        return

    def _handler(signum, frame):
        _forget_running_models()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    signal.signal(hangup, _handler)


def _end_running_chats() -> None:
    """Not the API's requests: a cancelled one reads as a complete answer, a cut one as an error."""
    try:
        state = getattr(getattr(sys.modules.get("main"), "app", None), "state", None)
        supervisor = getattr(state, "chat_generation_supervisor", None)
        if supervisor is not None:
            supervisor.end_for_shutdown()
    except Exception as e:
        logger.warning("Could not end the running chats: %s", e)


def _graceful_shutdown(server = None):
    """Shut down subprocess backends and uvicorn; atexit is unreliable on Windows after Ctrl+C."""
    logger.info("Graceful shutdown initiated -- cleaning up subprocesses...")

    # 0a. Latch "quitting" first: in-flight loads can reach spawners whose step already ran.
    try:
        from utils.process_lifetime import mark_process_shutting_down
        mark_process_shutting_down()
    except Exception as e:
        logger.warning("Could not latch the process shutdown flag: %s", e)
    # Early: a logout can end this process before the cleanup below is done.
    _forget_running_models()

    # 0. Drop the LAN listener first: it shares the loop uvicorn is about to stop.
    try:
        from lan_access import close_lan_listener_lifecycle
        close_lan_listener_lifecycle()
    except Exception as e:
        logger.warning("Error stopping the LAN listener: %s", e)

    try:
        from core.training.training import _training_backend
        if _training_backend is not None:
            _training_backend.stop_for_shutdown()
    except Exception as e:
        logger.warning("Error stopping the training run for shutdown: %s", e)

    try:
        # sys.modules: an install that never trained a diffusion LoRA does not import it here.
        _diffusion = sys.modules.get("core.training.diffusion_training_service")
        if _diffusion is not None and _diffusion._service is not None:
            from core.training.training import _SHUTDOWN_STOP_TIMEOUT_S
            if not _diffusion._service.stop_for_shutdown(_SHUTDOWN_STOP_TIMEOUT_S):
                logger.warning("Shutdown: diffusion training did not finish saving in time")
    except Exception as e:
        logger.warning("Error stopping the diffusion training run for shutdown: %s", e)

    _end_running_chats()

    if server is not None:
        server.should_exit = True

    try:
        from core.inference.orchestrator import _inference_backend
        if _inference_backend is not None:
            _inference_backend._shutdown_subprocess(timeout = 5.0)
    except Exception as e:
        logger.warning("Error shutting down inference subprocess: %s", e)

    try:
        from core.export.orchestrator import _export_backend
        if _export_backend is not None:
            _export_backend._shutdown_subprocess(timeout = 5.0)
    except Exception as e:
        logger.warning("Error shutting down export subprocess: %s", e)

    try:
        from core.training.training import _training_backend
        if _training_backend is not None:
            _training_backend.force_terminate()
    except Exception as e:
        logger.warning("Error shutting down training subprocess: %s", e)

    try:
        from core.inference.model_slots import unload_extra_models
        from routes.inference import _llama_cpp_backend, cancel_pending_loads

        # Before the kill: a load in the lifecycle gate could spawn llama-server after this step.
        try:
            cancelled = cancel_pending_loads()
            if cancelled:
                logger.info("Cancelled %d in-flight model load(s) for shutdown", cancelled)
        except Exception as e:
            logger.warning("Could not cancel in-flight loads: %s", e)
        if _llama_cpp_backend is not None:
            # teardown = True marks an app-level stop, not the retry ladder reaping a child it replaces; only that may end an in-flight health wait.
            _llama_cpp_backend._kill_process(teardown = True)
        unload_extra_models()
    except Exception as e:
        logger.warning("Error shutting down llama-server: %s", e)

    try:
        from core.inference.npu_backend import peek_npu_backend
        _npu = peek_npu_backend()
        if _npu is not None:
            # Unload first: lemond then stops FastFlowLM itself, before the tree kill.
            _npu.shutdown()
    except Exception as e:
        logger.warning("Error shutting down the NPU runtime: %s", e)

    try:
        from cloudflare_tunnel import close_studio_tunnel_lifecycle
        close_studio_tunnel_lifecycle()
    except Exception as e:
        logger.warning("Error stopping Cloudflare tunnel: %s", e)

    try:
        from utils.gpu_stop import any_working, wake_card
        from utils.process_lifetime import clear_breadcrumb, terminate_all

        card_works = any_working()
        terminate_all()
        if card_works:
            wake_card()
        clear_breadcrumb()  # nothing left for the next startup to sweep
    except Exception as e:
        logger.warning("Error in process-lifetime sweep: %s", e)

    # Last: a retried `stop` or new launch must still find the server during cleanup.
    _remove_pid_file()
    logger.info("All subprocesses cleaned up")


# Bound the join so a stuck uvicorn shutdown cannot hang the terminal.
_SERVER_SHUTDOWN_JOIN_TIMEOUT = 5.0
# uvicorn cleans up only once every request has ended. Past this the cleanup starts anyway, and the
# request keeps running until the process exits.
_OPEN_REQUEST_GRACE = 5.0
# The desktop app kills its server 5s after asking it to stop, Windows a closed console's as well.
_OPEN_REQUEST_GRACE_SHORT = 3.0
_CLEANUP_TIMEOUT = 15.0


def _clean_up_past_open_requests(server):
    """On uvicorn's loop, as it shuts down: run the lifespan's cleanup once, after the grace at the latest."""
    import asyncio

    run_cleanup = server.lifespan.shutdown
    cleanup = None

    async def _once() -> None:
        nonlocal cleanup
        if cleanup is None:
            cleanup = asyncio.ensure_future(run_cleanup())
            cleanup.add_done_callback(lambda _task: server.cleanup_done.set())
        await asyncio.shield(cleanup)

    async def _after_grace() -> None:
        # Reread: a console closed after Ctrl+C shortens the grace that is already running.
        started = time.monotonic()
        while time.monotonic() - started < server.open_request_grace:
            await asyncio.sleep(0.1)
        if cleanup is None:
            logger.info("Cleaning up while a request is still open")
        await _once()

    server.lifespan.shutdown = _once
    return asyncio.create_task(_after_grace())


def _flush_standard_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    _drain_session_log()


def _wait_for_server_shutdown(timeout: Optional[float] = _SERVER_SHUTDOWN_JOIN_TIMEOUT) -> None:
    """Join the uvicorn thread so shutdown logs flush; skip the self-join on the server thread."""
    import threading

    thread = _server_thread
    if thread is None or thread is threading.current_thread():
        _flush_standard_streams()
        return
    thread.join(timeout = timeout)
    if thread.is_alive():
        cleanup_done = getattr(_server, "cleanup_done", None)
        if cleanup_done is None or not cleanup_done.wait(timeout = _CLEANUP_TIMEOUT):
            logger.warning("Timed out waiting for uvicorn server thread to stop")
    _flush_standard_streams()


def _exit_without_finalizing() -> NoReturn:
    """Exit as the interpreter would, minus finalization: freeing a loaded backend's heap takes seconds."""
    import atexit
    import threading

    # CPython's exit order. Unbounded join: to_thread work (dataset import, export) must finish its writes.
    threading._shutdown()
    atexit._run_exitfuncs()
    status = 0
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            # CPython's own exit status when it cannot flush a standard stream.
            status = 120
    # os._exit skips the writer thread; land the session log tail first.
    _close_session_log()
    # Windows ROCm: os._exit hangs on unsynchronized GPU work.
    try:
        from utils.gpu_exit_drain import drain_gpu_before_exit
        drain_gpu_before_exit(status)
    except Exception:
        pass
    os._exit(status)


_server = None
_server_thread = None
# "https" for an --ssl-certfile launch, used by every URL the launch prints for itself
_url_scheme = "http"

_shutdown_event = None

# trycloudflare.com URL for wildcard binds, set by run_server; None without a tunnel, including when a failure was silently ignored.
_cloudflare_url = None


def _publish_cloudflare_url(app_state, cloudflare_url: "Optional[str]") -> None:
    global _cloudflare_url
    _cloudflare_url = cloudflare_url
    app_state.cloudflare_url = cloudflare_url


# True if the last reachability probe confirmed public reachability, False if it confirmed NOT reachable, None if it did not decide.
_public_reachable = None

_cloudflare_requested = False
# Opt-in tri-state mirroring the CLI: None off by default, True on, False explicit --no-cloudflare.
_cloudflare_flag = None


_DEFAULT_FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def _iter_frontend_fallback_candidates() -> "list[Path]":
    """Yield `studio/frontend/dist` paths to try when the default is missing, covering PATH-shadowed binaries
    whose __file__ resolves into a site-packages tree with no vite build (e.g. plain `pip install
    unsloth`)."""
    import ast
    import re

    out: list[Path] = []
    venv_dir = _studio_root() / "unsloth_studio"
    for pattern in (
        "lib/python*/site-packages/studio/frontend/dist",
        "Lib/site-packages/studio/frontend/dist",
    ):
        out.extend(venv_dir.glob(pattern))
    # Editable source roots referenced from the installer venv.
    for sp_pattern in ("lib/python*/site-packages", "Lib/site-packages"):
        for sp in venv_dir.glob(sp_pattern):
            for finder in sp.glob("__editable___*_finder.py"):
                try:
                    src = finder.read_text(encoding = "utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                # [^}]* rejects nested dicts, which the setuptools editable template never emits.
                m = re.search(r"^MAPPING\s*(?::[^=]*)?=\s*(\{[^}]*\})", src, re.M | re.S)
                if not m:
                    continue
                try:
                    mapping = ast.literal_eval(m.group(1))
                except (SyntaxError, ValueError):
                    continue
                # literal_eval can return a set/list/None if `{...}` isn't a dict.
                if not isinstance(mapping, dict):
                    continue
                studio_pkg = mapping.get("studio")
                if studio_pkg:
                    out.append(Path(studio_pkg) / "frontend" / "dist")
    return out


def _resolve_frontend_path(frontend_path: Path) -> tuple[Optional[Path], list[Path]]:
    """Returns (chosen, attempted); chosen is a frontend dir containing index.html, else None."""
    attempted: list[Path] = []
    seen: set[Path] = set()

    def _try(p: Path) -> bool:
        try:
            key = p.resolve()
        except OSError:
            key = p
        if key in seen:
            return False
        seen.add(key)
        attempted.append(p)
        return (p / "index.html").is_file()

    if _try(Path(frontend_path)):
        return attempted[-1], attempted
    for alt in _iter_frontend_fallback_candidates():
        if _try(alt):
            return attempted[-1], attempted
    return None, attempted


def _frontend_serving_mode(*, api_only: bool, desktop_owned: bool) -> tuple[bool, bool]:
    tunnel_only = api_only and desktop_owned
    return not api_only or tunnel_only, tunnel_only


def _missing_frontend_is_fatal(*, tunnel_only: bool) -> bool:
    """Fatal only for the web UI; the desktop's --api-only launch would die before TAURI_PORT."""
    return not tunnel_only


class _AsyncLogFile:
    """Session-log file writes on one daemon thread, so a saturated disk cannot stall the event loop.

    Every route, /api/health included, used to block on the event loop thread inside write() while a
    model download saturated the disk. Callers now append to a bounded in-memory queue and return; the
    writer thread drains it in order and flushes after each batch. A full queue drops the newest data
    and counts it (the writer logs the count once it catches up) instead of blocking the caller.
    drain() waits, bounded, for the queue to empty; close() drains, stops the thread, and switches to
    direct writes so late shutdown output still lands. UNSLOTH_STUDIO_SYNC_FILE_LOG=1 opts out."""

    _MAX_QUEUED_CHARS = 16 * 1024 * 1024

    def __init__(
        self,
        fh,
        max_queued_chars = None,
    ):
        import collections
        import threading
        from loggers.config import stdout_file_writers

        self._fh = fh
        self._max_chars = max_queued_chars or self._MAX_QUEUED_CHARS
        self._queue = collections.deque()
        self._queued_chars = 0
        self._busy = False
        self._closed = False
        self._dropped = 0
        self._dropped_total = 0
        # Condition's default RLock: a finalizer collected under it can write to stderr from this thread.
        self._cond = threading.Condition()
        stdout_file_writers.append(self)
        self._worker = threading.Thread(target = self._run, name = "studio-session-log", daemon = True)
        self._worker.start()
        if hasattr(os, "register_at_fork"):
            import weakref

            ref = weakref.ref(self)

            def _after_fork_in_child():
                writer = ref()
                if writer is not None:
                    writer._reset_after_fork()

            os.register_at_fork(after_in_child = _after_fork_in_child)

    def holds_lock(self):
        return self._cond._is_owned()

    def _reset_after_fork(self):
        # The writer thread does not survive a fork; the parent still writes its own queue.
        import threading

        self._cond = threading.Condition()
        self._queue.clear()
        self._queued_chars = 0
        self._busy = False
        self._dropped = 0
        self._closed = True

    @property
    def dropped(self):
        """Writes dropped on a full queue over this writer's lifetime."""
        return self._dropped_total

    def fileno(self):
        return self._fh.fileno()

    def write(self, data):
        # A text stream, so bytes raise as io.TextIOWrapper's do. click.echo probes write(b"") to tell a
        # binary stream from a text one; accepting it made click send encoded bytes, which killed the writer.
        if not isinstance(data, str):
            raise TypeError(f"write() argument must be str, not {type(data).__name__}")
        if not data:
            return 0
        with self._cond:
            # After a timed-out close the worker may still own the file: queue behind it, never beside it.
            if not self._direct_locked():
                if self._queued_chars + len(data) > self._max_chars:
                    self._dropped += 1
                    self._dropped_total += 1
                    return len(data)
                self._queue.append(data)
                self._queued_chars += len(data)
                self._cond.notify()
                return len(data)
            # Closed: write directly, under the lock so order still holds against a final drain.
            try:
                self._fh.write(data)
            except Exception:
                pass
            return len(data)

    def flush(self):
        # Non-blocking by design: logging calls flush() after every record, often on the event loop.
        if not self._closed:
            return
        with self._cond:
            if self._direct_locked():
                try:
                    self._fh.flush()
                except Exception:
                    pass

    def _direct_locked(self):
        return self._closed and not self._queue and not self._busy

    def _run(self):
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    return
                # Busy and taken whole first, so a finalizer that writes from here on lands in the next batch.
                self._busy = True
                queue, self._queue = self._queue, type(self._queue)()
                self._queued_chars = 0
                try:
                    batch = "".join(queue)
                except TypeError:
                    # Never let one bad item end the thread: every later write would be lost with it.
                    text = [item for item in queue if isinstance(item, str)]
                    batch = "".join(text)
                    self._dropped += len(queue) - len(text)
                    self._dropped_total += len(queue) - len(text)
                dropped, self._dropped = self._dropped, 0
            try:
                if dropped:
                    self._fh.write(
                        f"[studio log: {dropped} write(s) dropped while the disk was too slow]\n"
                    )
                self._fh.write(batch)
                self._fh.flush()
            except Exception:
                pass
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    def drain(self, timeout = 10.0):
        """Wait until everything queued so far is on the file. Returns False on timeout."""
        import threading

        if threading.current_thread() is self._worker:
            return False
        with self._cond:
            if self._closed or not self._worker.is_alive():
                return not self._queue
            # A finalizer's write as the writer began to wait had nobody to notify.
            self._cond.notify_all()
            return self._cond.wait_for(lambda: not self._queue and not self._busy, timeout)

    def close(self, timeout = 10.0):
        """Drain, stop the writer, and fall back to direct writes. Safe to call more than once."""
        import threading

        drained = self.drain(timeout)
        with self._cond:
            if self._closed:
                return drained
            if not drained:
                # The writer is stuck on the disk; leave it to finish this batch, keep the rest ordered.
                self._closed = True
                self._cond.notify_all()
                return False
            self._closed = True
            self._cond.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join(timeout)
        try:
            self._fh.flush()
        except Exception:
            pass
        return True


class _AsyncConsole:
    """A console stream whose writes go through an _AsyncLogFile; everything else is the stream's own."""

    def __init__(self, stream, writer):
        self._stream = stream
        self._writer = writer

    def write(self, data):
        self._writer.write(data)
        return len(data)

    def flush(self):
        self._writer.flush()

    def close(self):
        self._writer.drain()
        self._stream.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


# The session log's writer, set by _setup_server_disk_logging; every writer here is drained on each shutdown path.
_session_log_writer = None
_async_log_writers = []


def _drain_session_log(timeout = 10.0) -> None:
    for writer in tuple(_async_log_writers):
        try:
            writer.drain(timeout)
        except Exception:
            pass


def _close_session_log(timeout = 10.0) -> None:
    for writer in tuple(_async_log_writers):
        try:
            writer.close(timeout)
        except Exception:
            pass


def _regular_file_identity(stream):
    """(st_dev, st_ino) when the stream is a regular file on disk (`> studio.log`, nohup), else None."""
    import stat as stat_mod

    try:
        st = os.fstat(stream.fileno())
    except Exception:
        return None
    return (st.st_dev, st.st_ino) if stat_mod.S_ISREG(st.st_mode) else None


def _async_console_streams(stdout, stderr):
    """A console redirected to a file sits on the same disk as the session log; a terminal or a pipe
    (the desktop shell, Colab's kernel) stays synchronous. stdout and stderr on one file (2>&1) share a
    writer, so their lines keep their order."""
    out_id = _regular_file_identity(stdout)
    err_id = _regular_file_identity(stderr)
    out_writer = _AsyncLogFile(stdout) if out_id is not None else None
    if err_id is not None and err_id == out_id:
        err_writer = out_writer
    else:
        err_writer = _AsyncLogFile(stderr) if err_id is not None else None
    writers = [w for w in {id(w): w for w in (out_writer, err_writer) if w is not None}.values()]
    return (
        _AsyncConsole(stdout, out_writer) if out_writer is not None else stdout,
        _AsyncConsole(stderr, err_writer) if err_writer is not None else stderr,
        writers,
    )


class _TeeStream:
    """Mirror writes to the original stream and a session log file. Console behavior is unchanged, and
    the file copy is best-effort: a full disk or a closed handle must never break the console.

    The file copy collapses carriage-return progress frames: a tqdm bar redraws "\\r<frame>" hundreds
    of times and a file keeps every one. Only frames are ever withheld: a partial line with no "\\r" (a
    prompt, a traceback torn by a hang) is written on arrival, and a held frame is closed off on its
    own line before the next record.

    Frames are picked exactly as the desktop reader picks them, so the session log and tauri.log stay
    interchangeable: strip the terminator (trim_line_endings), then take the last non-blank
    "\\r"-separated frame (collapse_progress_frames), both in src-tauri/src/process.rs. Reading the
    "\\r" of a CRLF as a redraw instead keeps the empty text after it and drops the line, which on
    Windows is every relayed child line there is."""

    def __init__(self, stream, log_fh):
        self._stream = stream
        self._log_fh = log_fh
        # Frame seen without a newline; a newer frame supersedes it, and it is flushed before the next line.
        self._pending_frame = ""

    @staticmethod
    def _last_frame(line):
        # A trailing "\r" terminates the line (CRLF, tqdm sign-off), not an empty redraw.
        line = line.rstrip("\r")
        if "\r" not in line:
            return line
        for frame in reversed(line.split("\r")):
            if frame.strip():
                return frame
        # Return a frame: a bare CR would land as CR CR LF.
        return line.rsplit("\r", 1)[-1]

    def _write_file(self, data):
        # Not a held-frame continuation (would flush it unterminated); print("", end="") reaches this path.
        if not data:
            return
        # Overwhelmingly the common case, and the one that must stay cheap.
        if "\r" not in data and not self._pending_frame:
            self._log_fh.write(data)
            return

        if self._pending_frame and data[:1] not in ("\r", "\n"):
            # Close the held frame on its own line; concatenating breaks a JSON reader.
            self._log_fh.write(self._pending_frame + "\n")
            self._pending_frame = ""

        buf = self._pending_frame + data
        self._pending_frame = ""
        head, newline, tail = buf.rpartition("\n")
        if newline:
            complete = head + newline
            self._log_fh.write("\n".join(self._last_frame(line) for line in complete.split("\n")))
        if tail:
            # Hold an unterminated tail only if it is a redraw, so a hang cannot swallow real output.
            if "\r" in tail:
                self._pending_frame = self._last_frame(tail)
            else:
                self._log_fh.write(tail)

    def write(self, data):
        try:
            self._write_file(data)
        except Exception:
            pass
        if self._stream is None:
            return len(data)
        return self._stream.write(data)

    def flush(self):
        try:
            self._log_fh.flush()
        except Exception:
            pass
        if self._stream is None:
            return
        try:
            self._stream.flush()
        except Exception:
            pass

    def close(self):
        # Closing the tee must never take the server down: forward close() best-effort since ipykernel close can raise; land any held frame.
        try:
            if self._pending_frame:
                self._log_fh.write(self._pending_frame + "\n")
                self._pending_frame = ""
            self._log_fh.flush()
            drain = getattr(self._log_fh, "drain", None)
            if drain is not None:
                drain()
        except Exception:
            pass
        if self._stream is None:
            return
        try:
            self._stream.close()
        except Exception:
            pass

    def __getattr__(self, name):
        if self._stream is None:
            raise AttributeError(name)
        return getattr(self._stream, name)


_WATCH_FD_THREAD_ATTR = "watch_fd_thread"


def _is_missing_watch_fd_thread(exc):
    """True only for ipython/ipykernel#867's missing-``watch_fd_thread`` error. ``AttributeError.name`` exists
    from Python 3.10; the message carries the attribute name on every version (possibly with a "Did you
    mean" tail), so check both and let every other AttributeError through."""
    if getattr(exc, "name", None) == _WATCH_FD_THREAD_ATTR:
        return True
    return _WATCH_FD_THREAD_ATTR in str(exc)


def _harden_console_close(stream):
    """Swallows only the AttributeError ipykernel raises from close() on a displaced stream, which would otherwise abort startup."""
    if stream is None:
        return
    try:
        _orig_close = stream.close
    except Exception:
        return

    def _safe_close(*args, **kwargs):
        try:
            return _orig_close(*args, **kwargs)
        except AttributeError as exc:
            if not _is_missing_watch_fd_thread(exc):
                # A real teardown failure; never hide it.
                raise
            # ipython/ipykernel#867: watchfd=False OutStream.close() joins a thread that was never created.
            return None

    try:
        stream.close = _safe_close
    except (AttributeError, TypeError):
        # A stream that forbids setting instance attributes; leave it as-is.
        pass


def _restrict_server_log_perms(log_dir: Path) -> None:
    """Best-effort owner-only modes on the server log dir and its existing session logs (POSIX only)."""
    if os.name == "nt":
        return
    try:
        os.chmod(log_dir, 0o700)
    except OSError:
        pass
    try:
        for old_log in log_dir.glob("server-*.log"):
            try:
                if not old_log.is_symlink() and old_log.stat().st_mode & 0o077:
                    os.chmod(old_log, 0o600)
            except OSError:
                pass
    except OSError:
        pass


def _setup_server_disk_logging():
    """Tees output to ~/.unsloth/studio/logs/server/ so hard crashes leave a stack; keeps newest 20; UNSLOTH_STUDIO_NO_FILE_LOG=1 opts out."""
    if os.environ.get("UNSLOTH_STUDIO_NO_FILE_LOG") == "1":
        return None
    try:
        log_dir = _studio_root() / "logs" / "server"
        log_dir.mkdir(parents = True, exist_ok = True, mode = 0o700)
        _restrict_server_log_perms(log_dir)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        log_path = log_dir / f"server-{stamp}-pid{os.getpid()}.log"
        # Owner-only from creation: the session log carries the startup banner's API key.
        fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        if os.name != "nt":
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        # Line-buffered so the tail survives a kill; errors="replace" stops encoding crashes.
        log_fh = os.fdopen(fd, "w", encoding = "utf-8", errors = "replace", buffering = 1)
    except Exception:
        return None

    global _session_log_writer, _async_log_writers
    tee_target = log_fh
    async_writes = os.environ.get("UNSLOTH_STUDIO_SYNC_FILE_LOG") != "1"
    if async_writes:
        try:
            # A slow disk must not stall the caller, and the caller is often the event loop.
            tee_target = _AsyncLogFile(log_fh)
            previous = _async_log_writers
            _session_log_writer = tee_target
            _async_log_writers = [tee_target]
            for writer in previous:
                writer.close(timeout = 2.0)
            import atexit

            # Registered early, so (atexit being LIFO) it runs after the shutdown handlers that log.
            atexit.register(_close_session_log)
        except Exception:
            tee_target = log_fh
            async_writes = False

    import faulthandler

    try:
        faulthandler.enable(file = log_fh, all_threads = True)
    except Exception:
        pass
    # Children inherit, so native-crash stacks land on the captured stderr.
    os.environ.setdefault("PYTHONFAULTHANDLER", "1")

    # Replacing the console streams orphans them from third-party live-console checks, so guard their close() first (ipykernel issue 867).
    _harden_console_close(sys.stdout)
    _harden_console_close(sys.stderr)

    # Streams are never None (normalized at import); the tee's None guards are defence-in-depth.
    console_out, console_err = sys.stdout, sys.stderr
    if async_writes:
        try:
            console_out, console_err, console_writers = _async_console_streams(
                console_out, console_err
            )
            _async_log_writers.extend(console_writers)
        except Exception:
            console_out, console_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(console_out, tee_target)
    sys.stderr = _TeeStream(console_err, tee_target)

    # Keep the newest 20; `protect` because same-second starts may not sort newest.
    try:
        from utils.log_retention import prune_log_dir
        prune_log_dir(log_dir, "server-*.log", protect = log_path)
    except Exception:
        pass
    return log_path


def _cloudflare_tunnel_should_start(
    *, cloudflare: bool, host: str, secure: bool, api_only: bool, is_colab: bool
) -> bool:
    """No Colab; --secure tunnels (loopback bind), else only wildcard binds, not api-only."""
    if is_colab or not cloudflare:
        return False
    if secure:
        return True
    return is_wildcard_host(host) and not api_only


async def _hold_ipv6_loopback(protocol_factory, server, host: str, backlog: int):
    """Also listen on [::1] when serving plain HTTP on 127.0.0.1. Browsers may send http://localhost to ::1
    first, so whoever else listens there (another OS user, a sandboxed tool sharing the host network) would
    get the page's requests and session token. Best effort: no IPv6 or a taken ::1 leaves 127.0.0.1 alone."""
    import asyncio

    if host != "127.0.0.1":
        return None
    try:
        port = _final_bound_port(server, 0)
        return await asyncio.get_running_loop().create_server(
            protocol_factory, host = "::1", port = port, backlog = backlog
        )
    except (OSError, RuntimeError) as exc:
        logger.debug("Not listening on [::1]: %s", exc)
        return None


def _final_bound_port(server, requested_port: int) -> int:
    """Resolve Uvicorn's OS-assigned port after readiness for ``port=0``."""
    if requested_port > 0:
        return requested_port
    for listener in getattr(server, "servers", ()):
        for sock in getattr(listener, "sockets", ()) or ():
            address = sock.getsockname()
            if isinstance(address, tuple) and len(address) >= 2 and int(address[1]) > 0:
                return int(address[1])
    raise RuntimeError("Uvicorn did not expose its final bound port")


def _bound_request_host(server) -> str:
    """Return a literal address from Uvicorn's active listener sockets."""
    for listener in getattr(server, "servers", ()):
        for sock in getattr(listener, "sockets", ()) or ():
            address = sock.getsockname()
            if not isinstance(address, tuple) or not address or not isinstance(address[0], str):
                continue
            host = address[0]
            loopback_host = wildcard_loopback_host(host)
            if loopback_host is not None:
                return loopback_host
            if len(address) >= 4 and address[3] and ":" in host and "%" not in host:
                return f"{host}%{address[3]}"
            return host
    raise RuntimeError("Uvicorn did not expose its bound address")


_CLOUDFLARE_INTENT_ENV = "_UNSLOTH_CLOUDFLARE_INTENT"


def _consume_cloudflare_intent(cloudflare: "Optional[bool]", secure: bool) -> str:
    """An explicit choice this run wins over the inherited marker, so a stale export cannot re-enable it."""
    inherited = os.environ.pop(_CLOUDFLARE_INTENT_ENV, None)
    if secure or cloudflare is True:
        return "enabled"
    if cloudflare is False:
        # Only "the parent omitted the option" softens this into unselected.
        return "unset" if inherited == "unset" else "disabled"
    if inherited in {"unset", "enabled", "disabled"}:
        return inherited
    return "unset"


def _stream_isatty(stream) -> bool:
    """isatty() that treats broken streams as non-interactive: it can raise under service wrappers (closed
    stdin gives ValueError; sys.stdin None in a Windows GUI gives AttributeError), and such a stream cannot
    host a prompt."""
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False


# Raw-bind prompt waits 30s for the FIRST keystroke, then launches anyway; detached ptys never type, and 30s fits a Docker HEALTHCHECK start period.
_UNATTENDED_PROMPT_SECONDS = 30.0


def _prompt_owns_the_terminal() -> bool:
    """A backgrounded job sees a TTY but tcsetattr sends SIGTTOU, so it must not prompt; on any doubt (no job control, no fileno) it returns True."""
    try:
        return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (AttributeError, OSError, ValueError):
        return True


def _exposure_phrase(*, tunnel_will_start: bool, host: str) -> str:
    """A tunnel is the public internet, a wildcard bind every interface; a concrete host is neither."""
    if tunnel_will_start:
        return "on the public internet"
    if is_wildcard_host(host):
        return "on every network interface"
    return f"at {host}, which other machines on the network can reach"


def _terminal_password_gate(
    *,
    tunnel_will_start: bool,
    host: str,
    secure: bool,
    api_only: bool,
    frontend_served: bool,
    is_colab: bool = False,
) -> Tuple[bool, bool]:
    """Must run before the socket binds: served HTML injects the default password on wildcard binds; not in a broad try/except, a storage failure must abort."""
    from auth.bootstrap_timeout import _is_exposed_bind

    # Raw non-loopback binds inject the bootstrap credential to the network too. Web UI only, never
    # api-only or Colab. secure = False: only socket reachability matters here.
    bind_is_exposed = (
        _is_exposed_bind(host, False) and frontend_served and not api_only and not is_colab
    )
    if not tunnel_will_start and not bind_is_exposed:
        return True, False

    # The parent already waited; consume (not peek) so it does not double the stall or leak.
    if os.environ.pop("UNSLOTH_STUDIO_UNATTENDED_PROMPT_DONE", "") and not tunnel_will_start:
        return True, False

    # Raw-bind-only launches decide promptability BEFORE opening auth storage, so a read-only or locked home gains no new failure point.
    if not tunnel_will_start and not (
        _stream_isatty(sys.stdin) and _stream_isatty(sys.stderr) and _prompt_owns_the_terminal()
    ):
        return True, False

    from auth import hashing as _auth_hashing
    from auth import storage as _auth_storage
    from auth.bootstrap_timeout import (
        bootstrap_timeout_seconds,
        should_arm_bootstrap_timeout,
    )
    from auth.terminal_prompt import (
        prompt_for_password_change,
        should_prompt_password_change,
    )

    _admin = _auth_storage.DEFAULT_ADMIN_USERNAME
    # Gate can run before lifespan: seed the admin row here (idempotent).
    _auth_storage.ensure_default_admin()
    requires_change = _auth_storage.requires_password_change(_admin)
    if not requires_change:
        return True, False

    if not should_prompt_password_change(
        tunnel_will_start = tunnel_will_start,
        bind_is_exposed = bind_is_exposed,
        requires_change = requires_change,
        stdin_isatty = _stream_isatty(sys.stdin),
        stderr_isatty = _stream_isatty(sys.stderr),
    ):
        # Headless raw bind: keep old behaviour; refuse-and-strip would break -H 0.0.0.0 containers and delete the .bootstrap_password they are read from.
        if not tunnel_will_start:
            return True, False
        # No terminal: proceed only if the bootstrap deadline arms; api-only and UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0 never arm it, leaving default credential public.
        deadline_arms = should_arm_bootstrap_timeout(
            host = host,
            secure = secure,
            api_only = api_only,
            frontend_served = frontend_served,
            is_colab = is_colab,
            requires_change = True,
            timeout_seconds = bootstrap_timeout_seconds(),
        )
        if not deadline_arms:
            print(
                "Refusing to publish Unsloth on a public Cloudflare URL: the "
                "default admin password was never changed, no terminal is "
                "attached to change it here, and the bootstrap shutdown "
                "deadline does not apply to this launch (api-only, or "
                "UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0). Change the password "
                "first (run `unsloth studio` locally and log in, or re-run "
                "with a terminal attached), then retry.",
                file = sys.stderr,
                flush = True,
            )
            return False, False
        # Absolute command here (stderr on the host); the 401 body carries only the PATH form.
        from routes.auth import _reset_password_command

        print(
            "  WARNING: the default admin password is still active while "
            "Unsloth is about to be published on a public Cloudflare URL, and "
            "no terminal is attached to change it here. The public page will "
            "NOT auto-fill the bootstrap credential. Set a new password by "
            "running `unsloth studio` locally with a terminal attached, or "
            f"`{_reset_password_command()}`. Unsloth shuts down after the "
            "bootstrap deadline (UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT, default 1h) "
            "unless the password is changed.",
            file = sys.stderr,
            flush = True,
        )
        # Never serve the default credential in HTML over a public URL.
        return True, True

    def _is_current_password(candidate: str) -> bool:
        record = _auth_storage.get_user_and_secret(_admin)
        if record is None:
            return False
        salt, pwd_hash, _jwt_secret, _must_change = record
        return _auth_hashing.verify_password(candidate, salt, pwd_hash)

    def _apply_change(new_password: str) -> None:
        # Same as routes/auth.py change_password: rotate JWT secret, revoke refresh tokens in one txn.
        _auth_storage.update_password(_admin, new_password, revoke_refresh_tokens = True)

    changed = prompt_for_password_change(
        min_length = _auth_storage.MIN_PASSWORD_LENGTH,
        is_current_password = _is_current_password,
        apply_change = _apply_change,
        out = sys.stderr,
        exposure = _exposure_phrase(tunnel_will_start = tunnel_will_start, host = host),
        # A raw bind must never block a launch that used to start: detached ptys never type, so they get a first-key timeout. Ctrl+C or EOF fails closed.
        first_key_timeout = None if tunnel_will_start else _UNATTENDED_PROMPT_SECONDS,
    )
    if changed is True:
        return True, True
    if changed is False or tunnel_will_start:
        # Ctrl+C / EOF is an explicit refusal for any reachable UI launch.
        return False, False
    # UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0 never arms the deadline, so say what will actually happen rather than promise a shutdown.
    deadline_arms = should_arm_bootstrap_timeout(
        host = host,
        secure = secure,
        api_only = api_only,
        frontend_served = frontend_served,
        is_colab = is_colab,
        requires_change = True,
        timeout_seconds = bootstrap_timeout_seconds(),
    )
    if deadline_arms:
        tail = (
            "Unsloth shuts down after the bootstrap deadline "
            "(UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT, default 1h) unless the password "
            "is changed."
        )
    else:
        tail = (
            "The bootstrap shutdown deadline is DISABLED for this launch "
            "(UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0), so nothing will stop it "
            "serving that credential."
        )
    from routes.auth import _reset_password_command

    print(
        "  WARNING: continuing with the auto-generated admin password on a bind "
        f"that is reachable from the network. {tail} Change it by logging in, or "
        f"with `{_reset_password_command()}`.",
        file = sys.stderr,
        flush = True,
    )
    return True, False


def _apply_supplied_password(password_value: "Optional[str]") -> None:
    """Sets the INITIAL admin password before the socket binds; only the first is set, an invalid value fails closed, and a storage failure aborts."""
    from auth import hashing as _auth_hashing
    from auth import storage as _auth_storage
    from auth.terminal_prompt import SUPPLIED_PASSWORD_ENV, resolve_supplied_password

    supplied = resolve_supplied_password(password_value)
    # Strip so children cannot read the plaintext via /proc/PID/environ, even when --password won.
    os.environ.pop(SUPPLIED_PASSWORD_ENV, None)
    if not supplied:
        return

    _admin = _auth_storage.DEFAULT_ADMIN_USERNAME
    _auth_storage.ensure_default_admin()
    if not _auth_storage.requires_password_change(_admin):
        print(
            "Error: an Unsloth admin password is already set; --password only sets "
            "the initial password. Change it in the UI, or run `unsloth studio "
            "reset-password` for a new one.",
            file = sys.stderr,
            flush = True,
        )
        sys.exit(1)

    def _is_current_password(candidate: str) -> bool:
        record = _auth_storage.get_user_and_secret(_admin)
        if record is None:
            return False
        salt, pwd_hash, _jwt_secret, _must_change = record
        return _auth_hashing.verify_password(candidate, salt, pwd_hash)

    if len(supplied) < _auth_storage.MIN_PASSWORD_LENGTH:
        print(
            f"Error: password must be at least {_auth_storage.MIN_PASSWORD_LENGTH} "
            "characters; not starting.",
            file = sys.stderr,
            flush = True,
        )
        sys.exit(1)
    if any(ch.isspace() for ch in supplied):
        print(
            "Error: password cannot contain spaces; not starting.",
            file = sys.stderr,
            flush = True,
        )
        sys.exit(1)
    if _is_current_password(supplied):
        print(
            "Error: the new password must differ from the current bootstrap "
            "password; not starting.",
            file = sys.stderr,
            flush = True,
        )
        sys.exit(1)
    _auth_storage.update_password(_admin, supplied, revoke_refresh_tokens = True)
    print(f"Password updated for '{_admin}'.", file = sys.stderr, flush = True)


def _apply_cli_tool_policy(enable_tools: "Optional[bool]") -> None:
    """None leaves policy unset per request; tools-on default would reach omitted-off launches."""
    if enable_tools is None:
        return
    from state.tool_policy import set_tool_policy

    set_tool_policy(enable_tools)


# Mirror CLI _PARALLEL_*; define above run_server() so embedders do not serialise chats.
_PARALLEL_MIN = 1
_PARALLEL_MAX = 64
_PARALLEL_DEFAULT_PLAIN = 4


def _drops_its_marker_on_failure(start):
    """Removes the startup marker on failure: an embedded host keeps running and no exit hook fires; a decorator since run_server signature is a contract."""
    import functools

    @functools.wraps(start)
    def started(*args, **kwargs):
        try:
            return start(*args, **kwargs)
        except BaseException:
            # Only with no server thread alive: a sibling could clear a live backend's cache.
            thread = _server_thread
            if thread is None or not thread.is_alive():
                _remove_startup_marker()
            raise

    return started


def _repair_pinned_diffusers(silent: bool) -> None:
    """Repair before importing the app; exit if packages may still be half replaced at timeout."""
    echo = (lambda _line: None) if silent else (lambda line: print(line, flush = True))
    try:
        from utils.diffusers_repair import (
            InstallInterrupted,
            PeerInstallInProgress,
            repair_diffusers_before_imports,
        )
    except Exception as exc:  # noqa: BLE001 -- a self-heal must never block startup
        echo(f"  - diffusers self-heal skipped: {exc}")
        return
    try:
        repair_diffusers_before_imports(echo)
    except (PeerInstallInProgress, InstallInterrupted) as exc:
        print(f"Error: {exc}", file = sys.stderr, flush = True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- a self-heal must never block startup
        echo(f"  - diffusers self-heal skipped: {exc}")


@_drops_its_marker_on_failure
def run_server(
    host: str = "127.0.0.1",
    port: int = 8888,
    frontend_path: Path = _DEFAULT_FRONTEND_PATH,
    silent: bool = False,
    api_only: bool = False,
    llama_parallel_slots: int = _PARALLEL_DEFAULT_PLAIN,
    cloudflare: "Optional[bool]" = None,
    secure: bool = False,
    enable_tools: "Optional[bool]" = None,
    password: "Optional[str]" = None,
    emit_tauri_port: bool = True,
    abort_if_own_studio: "Optional[bool]" = None,
    ssl_certfile: "Optional[str]" = None,
    ssl_keyfile: "Optional[str]" = None,
):
    """Start the FastAPI server. Public entry point: colab.py and other embedders import it.

    ``port`` auto-increments when the given one is in use. ``cloudflare`` is tri-state: None and
    False both mean off, True opts the public HTTPS tunnel in for a wildcard bind, and ``secure``
    implies True and rejects an explicit False. ``api_only`` still serves the packaged frontend
    when a Tauri-owned backend has a live tunnel. ``emit_tauri_port`` prints the machine-readable
    TAURI_PORT line the desktop app parses; ``run --api-only`` turns it off so it does not pollute
    the URL and API-key banner. ``enable_tools`` of None leaves the default on, honouring a
    request's own ``enable_tools: false``. ``ssl_certfile`` + ``ssl_keyfile`` serve HTTPS from that pair.

    Signal handlers are NOT registered here, so embedders keep their own interrupt semantics;
    standalone callers register them afterwards. Only the Windows handler for a closed console is.
    """
    global _server, _server_thread, _shutdown_event, _url_scheme

    if not isinstance(host, str) or not host.strip():
        raise SystemExit("--host cannot be empty; use 0.0.0.0 to bind every IPv4 interface.")

    from utils.prebuilt import prismml_managed_isolated as managed_test
    managed_test.arm_if_requested(
        host = host, port = port, cloudflare = cloudflare, secure = secure,
        enable_tools = enable_tools, api_only = api_only, parallel = llama_parallel_slots,
    )

    boot_started = time.perf_counter()

    # Reject before touching process globals: the tee replaces sys.stdout/stderr, and an embedder catching this SystemExit would keep it and nest tees.
    if secure and cloudflare is False:
        raise SystemExit(
            "--secure requires the Cloudflare tunnel; do not combine it with --no-cloudflare."
        )
    from utils.studio_tls import resolve_studio_tls

    tls = resolve_studio_tls(ssl_certfile, ssl_keyfile)
    if tls is not None and (secure or cloudflare):
        # The tunnel dials the origin over plain HTTP.
        raise SystemExit(
            "--ssl-certfile/--ssl-keyfile serve HTTPS directly; do not combine them with --secure or --cloudflare."
        )
    _url_scheme = "https" if tls is not None else "http"
    if not secure:
        try:
            host = normalize_wildcard_bind_host(host)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if port == 0 and resolved_bind_address_count(host) > 1:
            raise SystemExit(
                "--port 0 cannot be used when --host resolves to multiple bind addresses; "
                "choose an explicit port."
            )

    # Windows cp1252 cannot encode emoji, so reconfigure stdout to UTF-8; do it before the tee so it reaches the console stream.
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
        except Exception:
            pass

    # Session log + crash stacks BEFORE anything else, so import-time native crashes leave evidence.
    _session_log = _setup_server_disk_logging()
    if _session_log is not None and not silent:
        print(f"Session log: {_session_log}")

    # After the tee: PrintLoggerFactory captures sys.stdout at configure() time. Imported here
    # because tests stand a bare ModuleType in for `loggers`.
    from loggers.config import LogConfig

    LogConfig.setup_logging(
        service_name = "unsloth-studio-backend",
        env = os.getenv("ENVIRONMENT_TYPE", "production"),
    )

    logger.info(
        "run_server startup begin api_only=%s host=%s port=%s log_level=%s studio_home=%s "
        "python=%s pid=%s",
        api_only,
        host,
        port,
        os.getenv("LOG_LEVEL", "INFO"),
        _studio_root(),
        sys.version.split()[0],
        os.getpid(),
    )
    cloudflare_intent = _consume_cloudflare_intent(cloudflare, secure)

    # Reap every child if the parent dies abnormally (terminal close, Task Manager kill, SIGKILL); must run before any child can spawn.
    from utils.process_lifetime import initialize_parent_lifetime, reap_recorded_children

    initialize_parent_lifetime()
    # macOS has no PR_SET_PDEATHSIG or job objects; sweep leftovers from a crash before spawning.
    try:
        reaped = reap_recorded_children()
        if reaped:
            logger.warning("Reaped %d orphan(s) from a previous Unsloth: %s", len(reaped), reaped)
    except Exception as e:
        logger.warning("Could not sweep orphans from a previous run: %s", e)

    # --secure forces loopback so the raw port is never public. Else keep the tri-state for the banner.
    if secure:
        cloudflare = True
        host = "127.0.0.1"

    # `unsloth studio run` installs its own resolved policy and passes None here.
    _apply_cli_tool_policy(enable_tools)

    # Set env before importing main; api-only CORS is any-origin when secure, else Tauri-only.
    if api_only:
        os.environ["UNSLOTH_API_ONLY"] = "1"
    if secure:
        os.environ["UNSLOTH_SECURE"] = "1"

    import asyncio

    # nest_asyncio only with a running loop and Python <= 3.13: on 3.14 it breaks
    # asyncio.current_task() and 500s every request (archived upstream).
    if sys.version_info < (3, 14):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            import nest_asyncio
            nest_asyncio.apply()

    from threading import Thread, Event
    import uvicorn

    # Import is silent for minutes; flush the heads-up because piped stdout is block-buffered.
    if not silent:
        print(
            "Loading Unsloth Studio, please wait... (this can take a few minutes)",
            flush = True,
        )

    _repair_pinned_diffusers(silent)

    if not silent:
        print("  - loading PyTorch, Unsloth and Transformers...", flush = True)

    import_started = time.perf_counter()

    # Host lookup for banner/probe starts early, overlapping import; log line resolves its own.
    display_host_result = _start_display_host_resolution(host)

    # Before the import, to shrink the window where two launches think they are alone. The cache env
    # must be seeded first: UNSLOTH_COMPILE_LOCATION is part of the coordination key.
    try:
        from utils.paths.storage_roots import setup_cache_env
        setup_cache_env()
    except Exception:  # noqa: BLE001
        # main.py seeds it too, and does not depend on this having worked.
        pass
    write_startup_marker()

    import gc

    # The import builds ~330k long-lived objects the default threshold rescans ~270 times; 0 (GC off) is left alone.
    _gc_threshold = gc.get_threshold()
    if _gc_threshold[0]:
        gc.set_threshold(max(_gc_threshold[0], 100_000), *_gc_threshold[1:])
    _shared_process = any(name in sys.modules for name in ("torch", "mlx", "IPython"))
    try:
        from main import app, setup_frontend, _desktop_owner, _IS_COLAB
    finally:
        gc.set_threshold(*_gc_threshold)
    # Full collections over the app's own modules stop every reply, so keep them out. Not in a notebook: Unsloth's
    # gc_thawed() refreezes a frozen heap with the user's models in it, and those are then never freed.
    if not _shared_process:
        gc.freeze()

    # A callable, re-asked at shutdown. On app.state: main.py must not import this module.
    app.state.live_sibling_backend = live_sibling_backend

    logger.info(
        "Imported FastAPI app in %.1fms",
        (time.perf_counter() - import_started) * 1000,
    )
    if not silent:
        print("  - Starting server...", flush = True)
    from utils.paths import ensure_studio_directories

    # Local stdio MCP only on loopback binds, never on Colab, a hosted VM reachable through its proxy; read at request time.
    from utils.host_policy import apply_stdio_mcp_loopback_default

    apply_stdio_mcp_loopback_default(host, is_colab = _IS_COLAB)

    ensure_studio_directories()

    logger.info(
        "Ensured Unsloth directories in %.1fms",
        (time.perf_counter() - boot_started) * 1000,
    )

    original_port = port
    # `studio run` and the desktop app follow port fallback; only the bare launch refuses.
    if abort_if_own_studio is None:
        abort_if_own_studio = not api_only
    port = _resolve_port(host, port, avoid_own_studio = abort_if_own_studio)
    if managed_test.active() and port != original_port:
        raise RuntimeError("Private isolated PrismML managed test cannot use fallback port")
    if port != original_port:
        blocker = _get_pid_on_port(original_port)
        if not silent:
            print("")
            print("=" * 50)
            if blocker:
                pid, name = blocker
                print(f"Port {original_port} is already in use by {name} (PID {pid}).")
            else:
                print(f"Port {original_port} is already in use.")
            print(f"Unsloth Studio will use port {port} instead.")
            print(f"Open {_url_scheme}://localhost:{port} in your browser.")
            print("=" * 50)
            print("")

    _serve_frontend, _tunnel_only_frontend = _frontend_serving_mode(
        api_only = api_only,
        desktop_owned = _desktop_owner() is not None,
    )

    # desktop api-only serves its packaged SPA to remote callers only: tunnel or LAN, not loopback
    _frontend_mounted = False
    if frontend_path and _serve_frontend:
        chosen, attempted = _resolve_frontend_path(Path(frontend_path))
        if chosen is not None and setup_frontend(app, chosen, tunnel_only = _tunnel_only_frontend):
            _frontend_mounted = True
            if not silent:
                # Resolve so logs show an absolute path for support.
                try:
                    display = chosen.resolve()
                except OSError:
                    display = chosen
                print(f"[OK] Frontend loaded from {display}")
        elif not _missing_frontend_is_fatal(tunnel_only = _tunnel_only_frontend):
            # No frontend: Remote serves nothing, the local API still comes up; the tunnel gate 404s the rest.
            logger.warning(
                "No frontend build found, so Remote and LAN access will not serve the web UI. "
                "Tried: %s",
                ", ".join(str(p) for p in attempted) or "(none)",
            )
        else:
            # Windows $STUDIO_HOME/bin/unsloth.exe; Linux/macOS $STUDIO_HOME/unsloth_studio/bin/unsloth.
            home = _studio_root()
            if sys.platform == "win32":
                installer_bin = home / "bin" / "unsloth.exe"
                if not installer_bin.is_file():
                    # Only the .cmd where Smart App Control is on, see install.ps1.
                    installer_bin = installer_bin.with_suffix(".cmd")
            else:
                installer_bin = home / "unsloth_studio" / "bin" / "unsloth"
            tried_lines = "\n".join(f"  - {p}" for p in attempted) or "  (none)"
            raise SystemExit(
                "[ERROR] Unsloth frontend build not found.\n"
                f"Tried:\n{tried_lines}\n"
                "\n"
                "Likely cause: another 'unsloth' on PATH is shadowing the "
                "installer's binary and points at a site-packages tree with "
                "no built dist.\n"
                "\n"
                "Fix one of:\n"
                f"  - run the installer's binary directly: {installer_bin} studio\n"
                + (
                    # App Control can block the generated unsloth.exe while the signed interpreter still runs.
                    f"  - or through the interpreter: {sys.executable} -I -m unsloth_cli studio\n"
                    if sys.platform == "win32"
                    else ""
                )
                + "  - pass --frontend <path/to/studio/frontend/dist>\n"
                "  - pass --api-only to skip serving the web UI\n"
                "  - reinstall: curl -fsSL https://unsloth.ai/install.sh | sh"
            )

    display_host = display_host_result()
    _install_uvicorn_startup_log_rewrite(host)
    # LoggingMiddleware already logs these with tracebacks; avoid duplicates in tauri.log.
    install_uvicorn_duplicate_exception_filter()

    logger.info(
        "run_server pre-uvicorn setup completed in %.1fms",
        (time.perf_counter() - boot_started) * 1000,
    )

    ready_event = Event()
    startup_failed = Event()
    startup_errors = []

    class _ReadyServer(uvicorn.Server):
        loopback_http = None
        loopback_v6 = None
        open_request_grace = _OPEN_REQUEST_GRACE

        def __init__(self, config):
            super().__init__(config)
            self.cleanup_done = Event()

        async def startup(self, *args, **kwargs):
            await super().startup(*args, **kwargs)
            if tls is not None and getattr(self, "started", False) and not self.should_exit:
                await self._start_loopback_http()
            if tls is None and getattr(self, "started", False) and not self.should_exit:
                self.loopback_v6 = await _hold_ipv6_loopback(
                    self._protocol_factory(), self, self.config.host, self.config.backlog
                )
            if getattr(self, "started", False) and not self.should_exit:
                logger.info(
                    "Uvicorn startup hook completed in %.1fms",
                    (time.perf_counter() - boot_started) * 1000,
                )
                ready_event.set()

        def _protocol_factory(self):
            config = self.config

            def _protocol(_loop = None):
                return config.http_protocol_class(
                    config = config,
                    server_state = self.server_state,
                    app_state = self.lifespan.state,
                    _loop = _loop,
                )

            return _protocol

        async def _start_loopback_http(self):
            # Plain HTTP loopback for self-calls; not in self.servers, which port lookups read.
            self.loopback_http = await asyncio.get_running_loop().create_server(
                self._protocol_factory(), host = "127.0.0.1", port = 0, backlog = self.config.backlog
            )
            app.state.loopback_http_port = self.loopback_http.sockets[0].getsockname()[1]

        async def shutdown(self, *args, **kwargs):
            if self.loopback_http is not None:
                self.loopback_http.close()
            if self.loopback_v6 is not None:
                self.loopback_v6.close()
            cleanup = _clean_up_past_open_requests(self)
            try:
                await super().shutdown(*args, **kwargs)
            finally:
                cleanup.cancel()

    # server_header=False suppresses uvicorn's "Server: uvicorn"; SecurityHeadersMiddleware sets its own.
    # http=... is uvicorn's own h11 protocol unless we are on the plain-h11 path, where it becomes a subclass
    # that ignores socket reads delivered after the connection was already closed. Without it every clean
    # shutdown on Windows ends in an h11 LocalProtocolError traceback that reads as a crash; see
    # utils/uvicorn_h11_shutdown.py.
    from utils.uvicorn_h11_shutdown import uvicorn_http_protocol

    config_kwargs = dict(
        host = host,
        port = port,
        log_level = "info",
        access_log = False,
        server_header = False,
        http = uvicorn_http_protocol(),
    )
    # Proxy headers only where trusted, else any loopback peer picks request.client: utils/forwarded_headers.py
    from utils.forwarded_headers import uvicorn_forwarded_kwargs, wrap_direct_server

    config_kwargs.update(uvicorn_forwarded_kwargs(is_colab = _IS_COLAB))
    served_app = (
        app
        if config_kwargs["proxy_headers"]
        else wrap_direct_server(app, app.state, is_colab = _IS_COLAB)
    )
    if tls is not None:
        from utils.studio_tls import StudioTLSConfig
        config = StudioTLSConfig(served_app, tls = tls, **config_kwargs)
    else:
        config = uvicorn.Config(served_app, **config_kwargs)
    app.state.studio_tls = tls
    app.state.loopback_http_port = None
    _server = _ReadyServer(config)
    if _desktop_owner() is not None:
        _server.open_request_grace = _OPEN_REQUEST_GRACE_SHORT
    _shutdown_event = Event()

    # Real bound port for loopback URLs; unset for ephemeral binds (port==0).
    app.state.server_port = port if port and port > 0 else None
    app.state.server_request_host = None
    app.state.server_url = _direct_server_url(host, port)
    # raw bind address: the keyless exposure warning must tell loopback from a wildcard bind
    app.state.bind_host = host
    app.state.secure = secure
    app.state.llama_parallel_slots = llama_parallel_slots

    global _cloudflare_url, _cloudflare_requested, _cloudflare_flag
    _cloudflare_url = None
    _cloudflare_flag = cloudflare
    app.state.cloudflare_url = None
    from utils.remote_access_settings import configure_remote_access

    _launch_tunnel_managed = _cloudflare_tunnel_should_start(
        cloudflare = cloudflare,
        host = host,
        secure = secure,
        api_only = api_only,
        is_colab = _IS_COLAB,
    )
    configure_remote_access(
        app.state,
        port = port,
        intent = cloudflare_intent,
        is_colab = _IS_COLAB,
        launch_managed = _launch_tunnel_managed,
    )

    from utils.lan_access_settings import configure_lan_access

    configure_lan_access(
        app.state,
        port = port,
        bind_host = host,
        secure = secure,
        is_colab = _IS_COLAB,
        frontend_served = _serve_frontend and _frontend_mounted,
    )

    # Set the shutdown callable before serving so /api/shutdown is ready once readiness publishes.
    def _trigger_shutdown():
        _graceful_shutdown(_server)
        if _shutdown_event is not None:
            _shutdown_event.set()

    app.state.trigger_shutdown = _trigger_shutdown

    # Supplied --password/UNSLOTH_STUDIO_PASSWORD/stdin sets the admin password before the gate and bind.
    _apply_supplied_password(password)

    # Per launch: an embedded host may call run_server() again with different flags.
    app.state.api_only = api_only
    app.state.suppress_bootstrap_injection = False

    # Never publish with the seeded default password active; runs BEFORE the socket binds so no listener hands out the injected credential.
    _pw_proceed, _pw_drop_bootstrap = _terminal_password_gate(
        tunnel_will_start = _launch_tunnel_managed,
        host = host,
        secure = secure,
        api_only = api_only,
        frontend_served = bool(frontend_path) and not api_only,
        is_colab = _IS_COLAB,
    )
    if not _pw_proceed:
        # A raw bind passed neither flag, so naming them is a no-op for it.
        print(
            "Not starting Unsloth; set a new admin password first, or pass one "
            "non-interactively with --password / UNSLOTH_STUDIO_PASSWORD. "
            + (
                "Launch without --secure/--cloudflare to stay off the public internet."
                if _launch_tunnel_managed
                else "Launch with -H 127.0.0.1 to keep Unsloth off the network."
            ),
            file = sys.stderr,
            flush = True,
        )
        sys.exit(1)
    if _pw_drop_bootstrap:
        # Lifespan re-reads the bootstrap password after this, so only the flag (not a plain None) makes it skip; the default must not reach the HTML.
        app.state.suppress_bootstrap_injection = True
        app.state.bootstrap_password = None

    from cloudflare_tunnel import open_studio_tunnel_lifecycle

    open_studio_tunnel_lifecycle()

    # new_event_loop + run_until_complete, not asyncio.run, so nest_asyncio does not interfere.
    def _run():
        from utils.proactor_self_pipe import install_proactor_self_pipe_guard

        install_proactor_self_pipe_guard()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        # settings > LAN access adds its listener to this loop from a request thread
        app.state.lan_access_loop = loop
        try:
            loop.run_until_complete(_server.serve())
        except BaseException as exc:
            startup_errors.append(exc)
            startup_failed.set()
        finally:
            loop.close()
            if not ready_event.is_set():
                startup_failed.set()
            # Embedded hosts outlive the server thread and nothing else clears these records; remove them here, where the backend truly stops serving.
            _remove_startup_marker()
            _remove_pid_file()
            # Embedded hosts calling run_server again need this so the old listener no longer looks live.
            from lan_access import close_lan_listener_lifecycle as _close_lan_listener

            _close_lan_listener()

    # Embedded hosts (colab.py) may rerun run_server; clear the process-wide shutdown flags here,
    # after `from main import app` and before uvicorn serves.
    try:
        from routes.inference import _llama_cpp_backend, begin_load_lifecycle
        from utils.process_lifetime import begin_process_lifecycle

        if _llama_cpp_backend is not None:
            _llama_cpp_backend._begin_server_lifecycle()
        begin_process_lifecycle()
        begin_load_lifecycle()
    except Exception as e:
        logger.warning("Could not reset llama-server shutdown state: %s", e)

    thread = Thread(target = _run, daemon = True)
    _server_thread = thread
    thread.start()

    # No deadline: a slow but live startup stays in progress.
    try:
        while not ready_event.is_set():
            if startup_failed.is_set() or not thread.is_alive():
                if startup_errors:
                    raise RuntimeError(
                        "Uvicorn server failed before startup completed"
                    ) from startup_errors[0]
                raise RuntimeError("Uvicorn server exited before startup completed")
            ready_event.wait(timeout = 0.1)
    except KeyboardInterrupt:
        _graceful_shutdown(_server)
        _shutdown_event.set()
        raise

    logger.info(
        "run_server uvicorn ready after %.1fms",
        (time.perf_counter() - boot_started) * 1000,
    )

    # Here, not in a caller: `unsloth studio` and `unsloth studio run` wait in loops of their own.
    _install_windows_console_handler(_console_shutdown)

    port = _final_bound_port(_server, port)
    app.state.server_port = port
    app.state.server_request_host = _bound_request_host(_server)
    app.state.server_url = _direct_server_url(host, port)
    app.state.remote_access_port = port
    app.state.lan_access_port = port

    _write_pid_file(port, host)
    import atexit

    atexit.register(_remove_pid_file)
    from utils.process_lifetime import mark_process_shutting_down, terminate_all

    atexit.register(terminate_all)
    # LAST so it runs FIRST (atexit is LIFO): the sweep must see the shutdown latch set.
    atexit.register(mark_process_shutting_down)

    # Tauri port: print only after sockets bind and startup; headless run --api-only opts out.
    if api_only and emit_tauri_port:
        print(f"TAURI_PORT={port}", flush = True)
        # Desktop-owned backends only: headless --api-only must survive its terminal (nohup); the watchdog exits if the app dies without running cleanup.
        from main import _desktop_owner
        if _desktop_owner() is not None:
            from utils.parent_watchdog import start_parent_watchdog
            owner_pid = os.environ.pop("UNSLOTH_STUDIO_DESKTOP_OWNER_PID", "")
            start_parent_watchdog(
                _trigger_shutdown,
                parent_pid = int(owner_pid) if owner_pid.isdigit() else None,
            )

    from cloudflare_tunnel import (
        set_studio_tunnel_runtime_callback,
        set_studio_tunnel_url_callback,
    )
    from utils.host_policy import set_remote_connector_active

    set_studio_tunnel_runtime_callback(set_remote_connector_active)
    set_studio_tunnel_url_callback(lambda url: _publish_cloudflare_url(app.state, url))
    app.state.remote_access_ready = True
    app.state.lan_access_ready = True

    # Started even when silent so the CLI banner can read app.state.cloudflare_url.
    _cloudflare_enabled = _launch_tunnel_managed
    _cloudflare_requested = _cloudflare_enabled

    if _cloudflare_enabled:
        try:  # best-effort: any failure must not block startup
            from cloudflare_tunnel import start_studio_tunnel
            start_studio_tunnel(
                port,
                managed_by = "launch",
                origin_host = app.state.server_request_host,
            )
        except Exception as e:
            logger.debug("Cloudflare tunnel skipped: %s", e)

    # Backstop for both launch- and settings-managed tunnels on abnormal exits.
    from cloudflare_tunnel import close_studio_tunnel_lifecycle

    atexit.register(close_studio_tunnel_lifecycle)

    # --secure fails closed: no tunnel, no raw-port fallback.
    if secure and not _cloudflare_url:
        print(
            "A secure Cloudflare link is not allowed, use --no-secure which provides a 0.0.0.0 link",
            file = sys.stderr,
            flush = True,
        )
        _graceful_shutdown(_server)
        sys.exit(1)

    # Shut down a freshly exposed web UI if the seeded password is unchanged by the deadline (default 1h); UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0 disables it.
    try:
        from auth import storage as _auth_storage
        from auth.bootstrap_timeout import (
            arm_bootstrap_timeout,
            bootstrap_timeout_seconds,
            should_arm_bootstrap_timeout,
        )

        _bootstrap_timeout = bootstrap_timeout_seconds()
        if should_arm_bootstrap_timeout(
            host = host,
            secure = secure,
            api_only = api_only,
            frontend_served = bool(frontend_path) and not api_only,
            is_colab = _IS_COLAB,
            requires_change = _auth_storage.requires_password_change(
                _auth_storage.DEFAULT_ADMIN_USERNAME
            ),
            timeout_seconds = _bootstrap_timeout,
        ):
            arm_bootstrap_timeout(
                _auth_storage,
                _trigger_shutdown,
                timeout_seconds = _bootstrap_timeout,
                logger = logger,
            )
            logger.info(
                "Unsloth will shut down in %ds unless the default admin password is changed.",
                _bootstrap_timeout,
            )
    except Exception as e:  # best-effort: never block startup on the timeout
        logger.warning("Bootstrap timeout not armed: %s", e)

    from utils.remote_access_settings import maybe_auto_start_remote_access

    remote_access_starting = maybe_auto_start_remote_access(app.state)
    if remote_access_starting:
        logger.info("Remote access auto-start scheduled")

    from lan_access import close_lan_listener_lifecycle, lan_listener_status
    from utils.lan_access_settings import maybe_auto_start_lan_access

    atexit.register(close_lan_listener_lifecycle)
    if maybe_auto_start_lan_access(app):
        logger.info("LAN access auto-started")

    if not silent:
        _emit_startup_output(
            host,
            port,
            display_host,
            secure = secure,
            enable_tools = enable_tools,
            lan_addresses = tuple(lan_listener_status()["addresses"]),
            remote_access_starting = remote_access_starting,
        )

    return app


def _build_arg_parser():
    """Build the backend CLI argument parser, extracted from the __main__ block so the flag wiring
    (notably the --secure/--no-secure polarity and its --not-secure alias) stays unit-testable."""
    import argparse

    parser = argparse.ArgumentParser(description = "Run Unsloth UI Backend server")
    parser.add_argument(
        "--host",
        default = "127.0.0.1",
        help = "Host to bind to (default: 127.0.0.1; use 0.0.0.0 for network/cloud access). "
        "On a shared host, set UNSLOTH_STUDIO_BLOCK_PRIVATE_PROVIDER_URLS=1 to stop external "
        "provider connections from targeting private addresses.",
    )
    parser.add_argument(
        "--password",
        default = None,
        help = "Set the INITIAL admin password non-interactively (headless), only when "
        "none is set yet. Also reads UNSLOTH_STUDIO_PASSWORD, or --password - for stdin. "
        "A literal value is visible in the process list. Rotate later via "
        "`unsloth studio reset-password`.",
    )
    parser.add_argument("--port", type = int, default = 8888, help = "Port to bind to")
    parser.add_argument(
        "--frontend",
        type = str,
        default = _DEFAULT_FRONTEND_PATH,
        help = "Path to frontend build",
    )
    parser.add_argument("--silent", action = "store_true", help = "Suppress output")
    parser.add_argument(
        "--api-only",
        action = "store_true",
        help = "API server only, no frontend (for Tauri)",
    )
    parser.add_argument(
        "--cloudflare",
        action = argparse.BooleanOptionalAction,
        default = None,
        help = "Expose Unsloth on a PUBLIC internet URL via a free Cloudflare HTTPS "
        "tunnel, for non-api-only wildcard binds (0.0.0.0 or ::). Off by default; "
        "pass --cloudflare to enable it (--secure implies it). The Remote access "
        "'Start automatically' setting also starts one on every launch, on any host. "
        "--no-cloudflare forces both off. It does not change a raw wildcard bind. If the admin "
        "password was never changed, Unsloth asks for a new one in the terminal "
        "before publishing the URL.",
    )
    parser.add_argument(
        "--secure",
        action = argparse.BooleanOptionalAction,
        default = False,
        help = "Expose ONLY a Cloudflare HTTPS link: bind localhost and fail closed "
        "if the tunnel can't start. Without it, --no-secure also serves the raw "
        "0.0.0.0 port, which is reachable from anywhere on the network. If the "
        "admin password was never changed, Unsloth asks for a new one in the "
        "terminal before publishing the URL.",
    )
    # Back-compat: accept --not-secure as a hidden alias for --no-secure.
    parser.add_argument(
        "--not-secure",
        dest = "secure",
        action = "store_false",
        default = argparse.SUPPRESS,
        help = argparse.SUPPRESS,
    )
    # None = tools default on and a request's enable_tools: false is honored.
    parser.add_argument(
        "--enable-tools",
        dest = "enable_tools",
        action = "store_true",
        default = None,
        help = "Force server-side tools (web search, code execution) on for "
        "every request. Default: no server-wide policy, so each request's own "
        "enable_tools decides (`unsloth studio run` is the launcher that defaults "
        "them on). "
        "/v1/messages takes the on direction per request (enable_tools) because it has "
        "no confirmation channel; the off direction still applies everywhere.",
    )
    parser.add_argument(
        "--disable-tools",
        dest = "enable_tools",
        action = "store_false",
        default = None,
        help = "Force server-side tools off for every request.",
    )
    parser.add_argument(
        "--disable-dns-pinning",
        action = "store_true",
        help = "Send the hostname (not the validated IP) in web fetches that go through an "
        "explicitly configured HTTP(S)_PROXY, so the proxy can apply hostname policy and "
        "TLS interception, and let them go on when the name doesn't resolve locally. The "
        "browser panel's fetches always do. Direct fetches stay pinned to the validated IP.",
    )
    parser.add_argument(
        "--parallel",
        "--n-parallel",
        type = int,
        default = _PARALLEL_DEFAULT_PLAIN,
        help = (
            f"llama-server parallel decode slots ({_PARALLEL_MIN}..{_PARALLEL_MAX}). "
            f"Default {_PARALLEL_DEFAULT_PLAIN}. The Unsloth run settings "
            "(Parallel Slots) override it per load."
        ),
    )
    parser.add_argument(
        "--ssl-certfile",
        default = None,
        help = "Serve HTTPS with this certificate (PEM, full chain). Needs --ssl-keyfile.",
    )
    parser.add_argument(
        "--ssl-keyfile",
        default = None,
        help = "Private key (PEM) for --ssl-certfile.",
    )
    return parser


# For direct execution (also invoked by CLI via os.execvp / subprocess).
if __name__ == "__main__":
    # Before torch is imported: re-execs once on Linux so torch's bundled CUDA libs win.
    _maybe_reexec_for_cuda_ld_path()

    import signal
    import traceback

    # Ensure stderr handles Unicode on Windows (non-ASCII path tracebacks).
    if sys.platform == "win32" and hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding = "utf-8", errors = "replace")
        except Exception:
            pass

    parser = _build_arg_parser()
    args = parser.parse_args()
    if not _PARALLEL_MIN <= args.parallel <= _PARALLEL_MAX:
        parser.error(f"--parallel must be between {_PARALLEL_MIN} and {_PARALLEL_MAX}")
    if args.secure and args.cloudflare is False:
        parser.error(
            "--secure requires the Cloudflare tunnel; do not combine it with --no-cloudflare"
        )
    if args.disable_dns_pinning:
        os.environ["UNSLOTH_STUDIO_DISABLE_DNS_PINNING"] = "1"
    else:
        os.environ.setdefault("UNSLOTH_STUDIO_DISABLE_DNS_PINNING", "0")

    kwargs = dict(
        host = args.host,
        port = args.port,
        silent = args.silent,
        api_only = args.api_only,
        llama_parallel_slots = args.parallel,
        cloudflare = args.cloudflare,
        secure = args.secure,
        enable_tools = args.enable_tools,
        password = args.password,
        ssl_certfile = args.ssl_certfile,
        ssl_keyfile = args.ssl_keyfile,
    )
    if args.frontend is not None:
        kwargs["frontend_path"] = Path(args.frontend)

    try:
        run_server(**kwargs)
    except Exception:
        sys.stderr.write("\n")
        sys.stderr.write("=" * 60 + "\n")
        sys.stderr.write("ERROR: Unsloth Studio failed to start.\n")
        sys.stderr.write("=" * 60 + "\n")
        traceback.print_exc(file = sys.stderr)
        sys.stderr.write("\n")
        sys.stderr.write("If a package is missing, try re-running: unsloth studio setup\n")
        sys.stderr.flush()
        sys.exit(1)

    def _signal_handler(signum, frame):
        # Restore defaults so a second signal force-quits if shutdown stalls.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.SIG_DFL)
        _note_quit_signal()
        _graceful_shutdown(_server)
        _shutdown_event.set()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    _forget_running_models_on_hangup()

    # On Windows, some terminals send SIGBREAK for Ctrl+C / Ctrl+Break.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _signal_handler)

    # A timeout-less Event.wait() blocks SIGINT delivery on Linux.
    while not _shutdown_event.is_set():
        _shutdown_event.wait(timeout = 1)
    _wait_for_server_shutdown()
    _exit_without_finalizing()
