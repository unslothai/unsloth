import ctypes as C, hashlib, json, socket, struct, logging, os, subprocess, sys, threading, time, zipfile
from pathlib import Path

import httpx
import pytest

WIN = sys.platform == "win32"
G, SZ = 2**30, C.c_size_t
ENGINE = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-ufd67052/sd-master-982-0518b34-ufd67052-bin-win-cpu-x64.zip"
FILES = {
    "wan.gguf": "https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF/resolve/main/Wan2.1-T2V-1.3B-Q3_K_S.gguf",
    "umt5.gguf": "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q3_K_S.gguf",
    "tae.safetensors": "https://raw.githubusercontent.com/madebyollin/taehv/main/safetensors/taew2_1.safetensors",
}
pytestmark = pytest.mark.skipif(not WIN, reason = "the Windows engine")
if WIN:
    import ctypes.wintypes as WT

    K = C.WinDLL("kernel32", use_last_error = True)

    class Basic(C.Structure):
        _fields_ = [("t1", C.c_int64), ("t2", C.c_int64), ("flags", WT.DWORD), ("minws", SZ), ("maxws", SZ), ("active", WT.DWORD), ("affinity", SZ), ("priority", WT.DWORD), ("sched", WT.DWORD)]

    class Ext(C.Structure):
        _fields_ = [("basic", Basic), ("io", C.c_uint64 * 6), ("process", SZ), ("job", SZ), ("peak_process", SZ), ("peak_job", SZ)]

    class Counters(C.Structure):
        _fields_ = [("cb", WT.DWORD), ("faults", WT.DWORD)] + [(n, SZ) for n in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_commit", "commit")]

    K.CreateJobObjectW.restype = WT.HANDLE
    K.CreateJobObjectW.argtypes = [C.c_void_p, C.c_wchar_p]
    K.AssignProcessToJobObject.argtypes = [WT.HANDLE, WT.HANDLE]
    K.SetInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD]
    K.K32GetProcessMemoryInfo.argtypes = [WT.HANDLE, C.c_void_p, WT.DWORD]
    K.SetProcessWorkingSetSizeEx.argtypes = [WT.HANDLE, SZ, SZ, WT.DWORD]


def memory(p):
    m = Counters(); m.cb = C.sizeof(m)
    return dict(commit = m.commit, peak = m.peak_commit, ram = m.ws) if K.K32GetProcessMemoryInfo(int(p._handle), C.byref(m), m.cb) else None


def gb(m):
    return m and {k: round(v / G, 2) for k, v in m.items()}


def commit_limit(p, limit):
    """Above it every new allocation of this process fails."""
    if not hasattr(p, "job"):
        p.job = K.CreateJobObjectW(None, None); assert K.AssignProcessToJobObject(p.job, int(p._handle)), C.get_last_error()
    e = Ext(); e.basic.flags = 0x2000 | (0x100 if limit else 0); e.process = int(limit)
    return bool(K.SetInformationJobObject(p.job, 9, C.byref(e), C.sizeof(e)))


@pytest.fixture(scope = "module")
def kit(tmp_path_factory):
    d = tmp_path_factory.mktemp("engine")
    for name, url in {"engine.zip": ENGINE, **FILES}.items():
        t = time.time(); subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", str(d / name), url], check = True)
        print("FETCHED", name, (d / name).stat().st_size >> 20, "MB", round(time.time() - t), "s")
    zipfile.ZipFile(d / "engine.zip").extractall(d / "bin")
    return d, next((d / "bin").rglob("sd-server.exe"))


class Engine:
    def __init__(self, kit, port, limit = 0):
        d, exe = kit; self.url = f"http://127.0.0.1:{port}"; self.lines = []; self.top = 0
        cmd = [str(exe), "--diffusion-model", str(d / "wan.gguf"), "--t5xxl", str(d / "umt5.gguf"), "--tae", str(d / "tae.safetensors"), "--listen-ip", "127.0.0.1", "--listen-port", str(port), "-v"]
        self.p = subprocess.Popen(cmd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", cwd = exe.parent)
        assert commit_limit(self.p, limit)
        threading.Thread(target = lambda: [self.lines.append(l.rstrip()) for l in self.p.stdout], daemon = True).start()
        self.c = httpx.Client(timeout = 60, trust_env = False)

    def ready(self):
        for _ in range(600):
            if self.p.poll() is not None: return False
            try:
                if self.c.get(self.url + "/v1/models", timeout = 2).status_code == 200: return True
            except httpx.TransportError: pass
            time.sleep(0.5)
        return False

    def clip(self, limit_s = 1200, size = (480, 272), frames = 33):
        r = self.c.post(self.url + "/sdcpp/v1/vid_gen", json = {"prompt": "a red fox in the snow", "width": size[0], "height": size[1], "video_frames": frames, "fps": 16, "seed": 7, "output_format": "avi_raw", "sample_params": {"sample_steps": 1, "guidance": {"txt_cfg": 1.0}}})
        assert r.status_code in (200, 202), r.text[:400]
        job, t = r.json()["id"], time.time()
        while time.time() - t < limit_s:
            try: j = self.c.get(f"{self.url}/sdcpp/v1/jobs/{job}", timeout = 20).json()
            except httpx.TransportError as e:
                if self.p.poll() is None: time.sleep(0.5)
                if self.p.poll() is not None: return dict(where = "before the clip was ready", error = repr(e)[:160], exit = hex(self.p.returncode & 0xFFFFFFFF), s = round(time.time() - t, 1))
                continue
            if j["status"] in ("completed", "failed", "cancelled"): return dict(status = j["status"], error = j.get("error"), s = round(time.time() - t, 1), **{k: v for k, v in (j.get("result") or {}).items() if k in ("media_url", "media_size", "frame_count")})
            time.sleep(0.3)
        return dict(status = "too slow")

    def fetch(self, job):
        t = time.time(); row = {}
        try: row["got"] = len(self.c.get(self.url + job["media_url"], timeout = 120).content); row["whole"] = row["got"] == job["media_size"]
        except httpx.HTTPError as e:
            row["lost"] = f"{type(e).__name__}: {e}"[:200]; row["alive"] = self.p.poll() is None; t1 = time.time()
            while self.p.poll() is None and time.time() - t1 < 15: time.sleep(0.02)
            row["exit"] = None if self.p.poll() is None else hex(self.p.returncode & 0xFFFFFFFF); row["exit_after_s"] = round(time.time() - t1, 2)
        return {**row, "s": round(time.time() - t, 2)}

    def close(self):
        self.p.kill(); self.p.wait(); self.c.close()


class Status(C.Structure):
    _fields_ = [("n", C.c_uint32), ("load", C.c_uint32)] + [(n, C.c_uint64) for n in ("ram", "ram_free", "commit_limit", "commit_free", "v", "vf", "x")]


def pc():
    m = Status(); m.n = C.sizeof(m); K.GlobalMemoryStatusEx(C.byref(m))
    return {k: round(getattr(m, k) / 2**20) for k in ("ram_free", "commit_limit", "commit_free")}


# Keeps the whole PC short until it is ended. commit: takes commit that it never touches, until nothing more is given. ram: writes and rewrites
# memory until no RAM is free, and leaves 1.5 GB of commit. both: writes and rewrites until nothing more is given.
FILL = """
import ctypes as C, sys, threading
how = sys.argv[1]; left = 1500 if how == "ram" else 0
class S(C.Structure): _fields_ = [("n", C.c_uint32), ("l", C.c_uint32)] + [(k, C.c_uint64) for k in "abcdefg"]
K = C.WinDLL("kernel32"); K.VirtualAlloc.restype = C.c_void_p; K.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint32]; K.Sleep.argtypes = [C.c_uint32]; K.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32]
m = S(); m.n = C.sizeof(m); got = 0; said = False; held = []; turn = 0; workers = []
def now(): K.GlobalMemoryStatusEx(C.byref(m)); return m.d >> 20, m.b >> 20
while True:
    full = True
    for size in (64, 16, 4, 1):
        while now()[0] > left + (size if left else 0) and not (how == "ram" and now()[1] < 40 and said):
            q = K.VirtualAlloc(None, size << 20, 0x3000, 4)
            if not q: break
            got += size; full = False
            if how != "commit": C.memset(q, 1, size << 20); held.append((q, size << 20))
            if how == "ram" and now()[1] < 40: full = True; break
        if how == "ram" and now()[1] < 40: full = True; break
    if full and not said and how == "thrash":      # the page file has grown to its full size: give 700 MB of commit back, so that the client can hold a clip
        back = 0
        while held and back < 1600 << 20: q, n = held.pop(); K.VirtualFree(q, 0, 0x8000); back += n; got -= n >> 20
        left = 1600
    if full and not said: said = True; print("FULL", got, "MB taken, commit and RAM free", *now(), flush = True)
    if how == "thrash" and said and not workers:      # four writers, so that the page file is always busy
        def write(k):
            i = 0
            while True: q, n = held[(k + 4 * i) % len(held)]; C.memset(q, i & 255, n); i += 1
        workers += [threading.Thread(target = write, args = (k,), daemon = True) for k in range(4)]; [w.start() for w in workers]
    if workers: K.Sleep(50)
    elif held: turn = (turn + 1) % len(held); C.memset(*[held[turn][0], turn & 255, held[turn][1]])
    else: K.Sleep(10)
"""


def show(capfd, *a):
    with capfd.disabled(): print("\nROW", *(x if isinstance(x, str) else json.dumps(x) for x in a), flush = True)


def studio(cls, e, exe):
    """Studio's own client, attached to the running engine."""
    s = cls(str(exe)); s.port = int(e.url.rsplit(":", 1)[1]); s._process = e.p
    assert s.base_url == e.url and s.is_alive()
    return s


def filler(how):
    f = subprocess.Popen([sys.executable, "-c", FILL, how], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True); said = []
    r = threading.Thread(target = lambda: said.append(f.stdout.readline().strip()), daemon = True); r.start(); r.join(60)
    return f, said


def relay(port, cut):
    """Between Studio and the engine: a whole download is cut with a real reset (RST) after about 1 MB, everything else passes."""
    L = socket.socket(); L.bind(("127.0.0.1", 0)); L.listen(16)
    def serve(c):
        head = b""
        try:
            while b"\r\n\r\n" not in head:
                d = c.recv(65536)
                if not d: return c.close()
                head += d
            e = socket.create_connection(("127.0.0.1", port)); e.sendall(head); whole = b"/media" in head.split(b"\r\n")[0] and b"\r\nrange:" not in head.lower(); n = 0
            while d := e.recv(65536):
                c.sendall(d); n += len(d)
                if whole and n > 1 << 20: cut.append(n); c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0)); break
            e.close()
        except OSError: pass
        c.close()
    def loop():
        while True: threading.Thread(target = serve, args = (L.accept()[0],), daemon = True).start()
    threading.Thread(target = loop, daemon = True).start(); return L.getsockname()[1]


@pytest.mark.timeout(5700, func_only = True)
def test_fetches_while_the_pc_has_no_ram(kit, capfd):
    """Studio with and without asking again, in turn, against the same engine and clip."""
    from core.inference import sd_cpp_server as new, sd_cpp_server_before as old

    assert hasattr(new.SdCppServer, "_fetch_lost_video") and not hasattr(old.SdCppServer, "_fetch_lost_video")
    e = f = None; rows = []
    try:
        for port, size, frames, limit in ((18480, (640, 384), 33, 900), (18481, (480, 272), 33, 600)):
            e = Engine(kit, port); ok = e.ready(); job = e.clip(limit, size, frames) if ok else {}; show(capfd, "clip", size, frames, ok, job, "engine", gb(memory(e.p)), "pc", pc())
            if job.get("media_url"): break
            e.close()
        assert job.get("media_url"), e.lines[-25:]
        K.GetCurrentProcess.restype = WT.HANDLE; K.K32EmptyWorkingSet.argtypes = [WT.HANDLE]
        show(capfd, "own RAM kept", bool(K.SetProcessWorkingSetSizeEx(K.GetCurrentProcess(), 500 << 20, 1000 << 20, 0x1 | 0x8)))
        whole = e.c.get(e.url + job["media_url"]).content; sha = hashlib.sha256(whole).hexdigest(); assert len(whole) == job["media_size"]; del whole
        sides = {}; cut = []
        for name, m in (("before", old), ("again", new)):
            s = sides[name] = studio(m.SdCppServer, e, kit[1]); s.seen = []; s.port = relay(port, cut)
            def spy(s = s, get = s._client.get):
                def g(u, **k):
                    t = time.time()
                    try: r = get(u, **k); s.seen.append(("whole GET", "ok", round(time.time() - t, 1))); return r
                    except Exception as x: s.seen.append(("whole GET", f"{type(x).__name__}: {x}"[:90], round(time.time() - t, 1))); raise
                return g
            s._client.get = spy()
        s = sides["again"]; real = s._fetch_piece
        def piece(u, a, n):
            t = time.time(); b = real(u, a, n); s.pieces.append((len(b) >> 10, round(time.time() - t, 1))); return b
        s._fetch_piece = piece
        f, said = filler("thrash"); t = time.time()
        while time.time() - t < 120 or (not said and time.time() - t < 500): time.sleep(2)
        show(capfd, "RAM taken", said, pc(), f"{time.time() - t:.0f} s"); assert said; start = time.time(); n = 0
        while n < 24 and time.time() - start < 2400 and e.p.poll() is None:
            if f.poll() is not None: f, said = filler("thrash"); show(capfd, "RAM taken again", said, pc())
            name = ("before", "again", "again", "before")[n % 4]; s = sides[name]; s.seen.clear(); s.pieces = []; cut.clear(); n += 1
            K.K32EmptyWorkingSet(int(e.p._handle)); time.sleep(6); free = pc(); t = time.time()
            try: b = s._fetch_video({"result": job}); end = "home" if hashlib.sha256(b).hexdigest() == sha else "WRONG BYTES"; del b
            except Exception as x: end = f"LOST {type(x).__name__}: {x}"[:170]      # noqa: BLE001
            row = dict(n = n, side = name, cut = len(cut), end = end, s = round(time.time() - t, 1), first = s.seen[:1], second_way = bool(s.pieces) or len(s.seen) > 1, pieces = len(s.pieces), empty = sum(not k for k, _ in s.pieces), slowest = max([x for _, x in s.pieces], default = 0), ram_free = free["ram_free"], commit_free = free["commit_free"], alive = e.p.poll() is None)
            rows.append(row); show(capfd, row)
    finally:
        if f: f.kill(); f.wait()
        if e: show(capfd, "engine at the end", "alive" if e.p.poll() is None else hex(e.p.returncode & 0xFFFFFFFF), e.lines[-5:]); e.close()
        for name in ("before", "again"):
            r = [x for x in rows if x["side"] == name]; show(capfd, "SUM", name, dict(fetches = len(r), first_lost = sum("ok" not in str(x["first"]) for x in r), home = sum(x["end"] == "home" for x in r), slowest = max([x["s"] for x in r], default = 0)))
