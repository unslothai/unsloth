import ctypes as C, hashlib, json, logging, os, subprocess, sys, threading, time, zipfile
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

    def clip(self, limit_s = 1200, size = (480, 272)):
        r = self.c.post(self.url + "/sdcpp/v1/vid_gen", json = {"prompt": "a red fox in the snow", "width": size[0], "height": size[1], "video_frames": 33, "fps": 16, "seed": 7, "output_format": "avi_raw", "sample_params": {"sample_steps": 1, "guidance": {"txt_cfg": 1.0}}})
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


def show(capfd, *a):
    with capfd.disabled(): print("\nROW", *(x if isinstance(x, str) else json.dumps(x) for x in a), flush = True)


def studio(cls, e, exe):
    """Studio's own client, attached to the running engine."""
    s = cls(str(exe)); s.port = int(e.url.rsplit(":", 1)[1]); s._process = e.p
    assert s.base_url == e.url and s.is_alive()
    return s


@pytest.mark.timeout(900, func_only = True)
def test_pieces_are_the_whole_clip(kit, capfd):
    from core.inference import sd_cpp_server as S

    e = Engine(kit, 18470)
    try:
        ok = e.ready(); job = e.clip() if ok else {}; show(capfd, "clip", ok, job); assert job.get("media_url"), e.lines[-25:]
        srv = studio(S.SdCppServer, e, kit[1]); url, size = e.url + job["media_url"], job["media_size"]; sha = lambda b: hashlib.sha256(b).hexdigest()
        whole = srv._client.get(url, timeout = 60).content; assert len(whole) == size and whole[:4] == b"RIFF"
        for a, b in ((0, 99), (4 << 20, (4 << 20) + 999), (size - 1000, size - 1)):      # what the engine answers to one Range
            with httpx.stream("GET", url, headers = {"Range": f"bytes={a}-{b}"}, timeout = 20) as r:
                head, got, end = dict(r.headers), b"", "complete"
                try:
                    for x in r.iter_raw(): got += x
                except httpx.HTTPError as x: end = repr(x)[:120]
            show(capfd, f"range {a}-{b}", dict(status = r.status_code, length = head.get("content-length"), content_range = head.get("content-range"), sent = len(got), right = got[: b - a + 1] == whole[a : b + 1], end = end))
        asked = []; real = srv._fetch_piece
        def piece(u, start, n):
            b = real(u, start, n); asked.append((start, len(b), b == whole[start : start + len(b)])); return b
        srv._fetch_piece = piece
        for mib in (4, 1, 3):
            S._CLIP_PIECE_BYTES = mib << 20; asked.clear(); t = time.time(); again = srv._fetch_lost_video(url, size, RuntimeError("test"))
            show(capfd, f"pieces of {mib} MiB", dict(same = again == whole, whole = sha(whole)[:16], pieces = again and sha(again)[:16], requests = len(asked), empty = sum(not n for _, n, _ in asked), wrong = sum(not r for *_, r in asked), s = round(time.time() - t, 2)))
            assert again == whole
        S._CLIP_PIECE_BYTES = 4 << 20; get = srv._client.get; n = []
        def lost_once(u, **k):
            if u == url and not n: n.append(1); raise httpx.ReadError("[WinError 10054] forced by the test")
            return get(u, **k)
        srv._client.get = lost_once; home = srv._fetch_video({"result": job}); show(capfd, "_fetch_video after one lost connection", dict(same = home == whole, lost = len(n)))
        assert home == whole and n
        srv._client.get = get; assert srv._fetch_video({"result": job}) == whole; show(capfd, "whole again", True, "engine alive", e.p.poll() is None)
    finally: e.close()
