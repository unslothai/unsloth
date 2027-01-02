import ctypes, os, shutil, socket, subprocess, sys, threading, time
from pathlib import Path

import httpx
import pytest

WIN = sys.platform == "win32"
ROWS = []


SERVER = r"""
import ctypes, socket, struct, sys, threading, time
port, mb, mode, lock = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
WIN = sys.platform == "win32"
body = bytearray((b"RIFF" + bytes(range(1, 253)) * 1) * ((mb << 20) // 256)); body = memoryview(body); n = len(body)
if WIN and lock:
    k = ctypes.WinDLL("kernel32", use_last_error = True); k.VirtualAlloc.restype = ctypes.c_void_p; k.GetCurrentProcess.restype = ctypes.c_void_p
    a = k.SetProcessWorkingSetSize(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((lock + 512) << 20), ctypes.c_size_t((lock + 1024) << 20)); got = 0
    while got < lock:
        q = k.VirtualAlloc(None, ctypes.c_size_t(256 << 20), 0x3000, 4)
        if not q or not k.VirtualLock(ctypes.c_void_p(q), ctypes.c_size_t(256 << 20)): break
        got += 256
    print("LOCKED", got, "of", lock, "set", a, "err", ctypes.get_last_error(), flush = True)
if WIN and mode in ("crash", "abort", "ended", "closed", "crash at once"): HELD = [bytearray(b"\\1" * (256 << 20)) for _ in range(28)]
L = socket.socket(); L.bind(("127.0.0.1", port)); L.listen(8)
def serve(c):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sec = 300 if mode == "timeout" else 5      # the engine's HTTP library sets both on every accepted socket
    val = struct.pack("i", sec * 1000) if WIN else struct.pack("ll", sec, 0)
    c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, val)
    f = b""
    while True:
        try: d = c.recv(65536)
        except OSError: return
        if not d: return
        f += d
        if b"\r\n\r\n" not in f: continue
        media = b"/media" in f.split(b"\r\n")[0]; f = b""
        data = body if media else memoryview(b"{}")
        c.send(b"HTTP/1.1 200 OK\r\nContent-Type: video/x-msvideo\r\nContent-Length: %d\r\n\r\n" % len(data))
        at, t0 = 0, time.monotonic()
        if media and mode in ("crash", "abort", "ended", "closed", "crash at once"):
            if mode != "crash at once": c.send(data[:8 << 20])
            if mode == "closed":
                c.shutdown(socket.SHUT_RDWR); c.close(); return
            if mode.startswith("crash"): ctypes.string_at(1)
            if mode == "abort": import os; os.abort()
            if mode == "ended": k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.TerminateProcess(ctypes.c_void_p(k.GetCurrentProcess()), 1)
        while at < len(data):
            t = time.monotonic()
            try: at += c.send(data[at:at + (1 << 20)] if mode == "piece" else data[at:])
            except OSError as e:
                print(f"SEND FAILED at {at} of {len(data)}: {e!r} after {time.monotonic() - t:.2f} s", flush = True)
                c.shutdown(socket.SHUT_RDWR); c.close(); return
        if media: print(f"SENT in {time.monotonic() - t0:.2f} s", flush = True)
print("READY", flush = True)
while True: threading.Thread(target = serve, args = (L.accept()[0],), daemon = True).start()
"""


class Mem(ctypes.Structure):
    _fields_ = [("l", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(n, ctypes.c_uint64) for n in ("total", "avail", "ctotal", "cavail", "v", "va", "x")]


def avail_mb():
    if not WIN:
        return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) >> 10
    m = Mem(); m.l = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail >> 20


FILL = """import sys, time, random
n = int(sys.argv[1]); B = []
try:
    for _ in range(n // 64): B.append(bytearray(b"\\1" * (64 << 20)))
except MemoryError: pass
print("TOOK", len(B) * 64, flush = True)
while True:
    for b in random.sample(B, len(B)):
        for i in range(0, len(b), 4096): b[i] = (b[i] + 1) & 255
"""


def one(exe, name, mb, mode, rate = 0, lock = 0, full = False):
    from core.inference.sd_cpp_server import SdCppServer
    import httpcore._backends.sync as sync

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-c", SERVER, str(port), str(mb), mode, str(lock)], stdout = subprocess.PIPE, text = True)
    lines = []; ready = threading.Event()
    def read():
        for l in p.stdout:
            lines.append(l.strip())
            if "READY" in l: ready.set()
    threading.Thread(target = read, daemon = True).start()
    assert ready.wait(240), lines
    hog = None
    srv = SdCppServer(str(exe)); srv.port = port; srv._process = p
    real = sync.SyncStream.read
    try:
        if full:
            hog = [subprocess.Popen([sys.executable, "-c", FILL, str(full // 4)], stdout = subprocess.PIPE, text = True) for _ in range(4)]
            lines.append(" ".join(g.stdout.readline().strip() for g in hog) + f" free {avail_mb()}")
            h = ctypes.windll.kernel32.OpenProcess(0x1F0FFF, False, p.pid); ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(h)); time.sleep(3)
        for _ in range(40):
            try: srv._client.get(f"{srv.base_url}/job", timeout = 30); break
            except httpx.TransportError: time.sleep(.2)
        if rate:
            def slow(self, max_bytes, timeout = None):
                b = real(self, max_bytes, timeout); time.sleep(0) ; slow.n += len(b)
                ahead = slow.n / (rate * 1e6) - (time.monotonic() - slow.t)
                if ahead > .02: time.sleep(ahead)
                return b
            slow.n = 0; slow.t = time.monotonic(); sync.SyncStream.read = slow
        t = time.monotonic()
        try:
            killer = threading.Timer(90, p.kill); killer.daemon = True; killer.start()
            b = srv._fetch_video({"result": {"media_url": "/sdcpp/v1/jobs/j1/media", "media_size": mb << 20}})
            out = f"OK {len(b) >> 20} MB"
        except Exception as exc:  # noqa: BLE001
            alive_then, t_end = p.poll() is None, time.monotonic()
            while p.poll() is None and time.monotonic() - t_end < 20: time.sleep(.02)
            lines.append(f"ALIVE WHEN IT FAILED {alive_then}, exit {p.poll()} after {time.monotonic() - t_end:.2f} s")
            out = f"FAILED {type(exc.__cause__).__name__}: {str(exc)[:150]}"
        killer.cancel(); ROWS.append(f"{sys.platform} | {name} | {mb} MB | engine {mode} | {time.monotonic() - t:.2f} s | {out} | alive {p.poll() is None} | {[l for l in lines if 'READY' not in l and 'SEN' not in l]}")
        time.sleep(.3); ROWS[-1] += f" {[l for l in lines if 'SEN' in l]}"
    finally:
        sync.SyncStream.read = real
        for g in hog or []: g.kill(); g.wait()
        p.kill()


FREE = avail_mb()
CASES = [(f"held 7 GB, run {n}", 180, mode) for mode in ("closed", "crash", "crash at once", "abort", "ended") for n in (1, 2)] if WIN else [("closed", 180, "closed")]


@pytest.mark.parametrize("case", CASES, ids = [f"{c[0]}-{c[2]}".replace(" ", "_") for c in CASES])
def test_probe(case, capfd):
    try: one("engine", *case)
    except Exception as exc:  # noqa: BLE001
        ROWS.append(f"{case}: {exc!r}"[:300])
    with capfd.disabled(): print("\nROW", FREE, "|", ROWS[-1], flush = True)
