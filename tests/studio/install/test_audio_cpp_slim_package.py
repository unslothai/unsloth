# SPDX-License-Identifier: AGPL-3.0-only
# The slim audio.cpp package: the server without ggml, on the ggml libraries of the installed llama.cpp. It may only
# replace the full package once it ran here, and the full one stays reachable for the models it cannot run.

import json
import zipfile

import pytest

from test_install_audio_cpp_prebuilt_logic import (  # noqa: F401 - _isolated_env is autouse
    CPU_ZIP,
    FORK,
    FORK_TAG,
    M,
    OLDER_TAG,
    _isolated_env,
    _release,
    _sha,
    _stub_install_io,
    _tree_digest,
)

W = M._whisper()
TREE = "678ce19d17afffbb20abce2c5fe042a8cb8c6987"
OTHER_TREE = "1111111111111111111111111111111111111111"
SLIM_TAG = f"{FORK_TAG}-slim-{TREE[:12]}"
LIBS = ("libggml-base.so.1", "libggml.so.1", "libggml-cpu-x64.so", "libggml-vulkan.so")
BACKENDS = "audio.cpp test\nbackends: cpu, cuda, vulkan"


class Host:
    """A Linux PC with an AMD card, a managed Vulkan llama.cpp, and the releases that exist."""

    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch, self.tmp_path = monkeypatch, tmp_path
        self.root = tmp_path / "audio.cpp"
        self.releases, self.asked, self.downloads = {}, [], []
        self.latest = FORK_TAG
        self.tree = TREE
        self.version = BACKENDS
        self.llama = tmp_path / "llama.cpp" / "bin"
        self.llama.mkdir(parents = True)
        for name in LIBS:
            (self.llama / name).write_bytes(name.encode())
        _stub_install_io(monkeypatch)
        monkeypatch.setattr(M.platform, "system", lambda: "Linux")
        monkeypatch.setattr(M.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(M, "_amd_gpu_present", lambda: True)
        monkeypatch.setattr(M, "_NO_SLIM_RELEASE", set())
        monkeypatch.setattr(M, "_glibc_below", lambda minimum: None)
        monkeypatch.setattr(M, "_latest_tag_via_download_host", lambda repo: self.latest)
        monkeypatch.setattr(M, "_download", self._download)
        monkeypatch.setattr(M, "smoke_test_staged_server", self._self_test)
        monkeypatch.setattr(M, "_release_index", self._index)
        monkeypatch.setattr(M.core, "download_bytes", self._manifest)
        monkeypatch.setattr(M, "resolve", self._resolve)
        monkeypatch.setattr(W, "installed_llama_ggml_tree", lambda *a: self.tree)
        monkeypatch.setattr(W, "installed_llama_runtime", lambda *a: (self.llama, "b13656", None))
        monkeypatch.setattr(W, "installed_llama_tree_repo", lambda *a: "unslothai/llama.cpp")
        monkeypatch.setattr(
            W,
            "detect_host",
            lambda: W.HostInfo("Linux", "x86_64", "linux", "x64", ".tar.gz", False, False, False),
        )
        self.releases[FORK_TAG] = _release(tmp_path, CPU_ZIP)

    def _download(self, url, dest):
        self.downloads.append(url)
        dest.write_bytes(open(url, "rb").read())

    def _self_test(self, server, **kw):
        if isinstance(self.version, Exception):
            raise self.version
        return self.version

    def _index(self, repo, tag, **kw):
        return self.releases.get(tag)

    def _manifest(self, ops, url, **kw):
        tag = url.split("/")[-2]
        self.asked.append(tag)
        if tag not in self.releases:
            raise OSError("404")
        return b"{}"

    def _resolve(
        self,
        accel,
        token,
        tag = None,
    ):
        release = self.releases[tag or self.latest]
        return FORK, release, release["assets"][0]["name"]

    def publish_full(self, tag):
        self.releases[tag] = _release(
            self.tmp_path, f"audio-{tag}-bin-windows-x64-cpu-portable.zip", tag = tag
        )
        self.latest = tag

    def publish_slim(
        self,
        full_tag = FORK_TAG,
        tree = TREE,
        where = "ubuntu-x64",
        sonames = LIBS[:2],
    ):
        tag = f"{full_tag}-slim-{tree[:12]}"
        name = f"audio-{tag}-bin-{where}-slim.zip"
        archive = self.tmp_path / "src" / name
        archive.parent.mkdir(exist_ok = True)
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(M.SERVER_NAME, b"slim " + tag.encode())
        artifact = {
            "asset": name,
            "install_kind": "slim",
            "requires_llama_tag": "b13656",
            "requires_ggml_tree": tree,
            "requires_ggml_sonames": list(sonames),
        }
        self.releases[tag] = {
            "tag_name": tag,
            "assets": [
                {
                    "name": name,
                    "browser_download_url": str(archive),
                    "manifest_sha256": _sha(archive),
                    "min_os": None,
                    "artifact": artifact,
                }
            ],
            "checksums": {name: _sha(archive)},
        }
        return tag

    def install(
        self,
        accelerator = "vulkan",
        **kw,
    ):
        # Every run is its own process.
        self.monkeypatch.setattr(M, "_NO_SLIM_RELEASE", set())
        self.monkeypatch.setattr(M, "_REFUSED_SLIM", {})
        self.asked.clear()
        self.downloads.clear()
        return M.install(install_dir = self.root, accelerator = accelerator, **kw)

    def record(self, sub = "."):
        return json.loads((self.root / sub / M.INSTALL_RECORD).read_text())


@pytest.fixture
def host(monkeypatch, tmp_path):
    return Host(monkeypatch, tmp_path)


def test_without_a_slim_release_the_full_package_stays_as_it_is(host):
    host.install()
    before = _tree_digest(host.root)
    assert "install_kind" not in host.record()
    host.install()
    assert _tree_digest(host.root) == before
    assert host.asked == [SLIM_TAG], "one request per run, no more"
    assert host.downloads == []


def test_the_slim_package_replaces_the_full_one_and_keeps_it_beside(host, capsys):
    full = host.install()
    full_server = _sha(full)
    host.publish_slim()
    server = host.install()
    record = host.record()
    assert record["install_kind"] == "slim"
    # Every version check goes by the full release.
    assert (record["release_tag"], record["slim_release_tag"]) == (FORK_TAG, SLIM_TAG)
    assert record["requires_ggml_tree"] == TREE
    assert record["linked_libraries"] == sorted(LIBS)
    for name in LIBS:
        assert (server.parent / name).samefile(host.llama / name)
    beside = host.record(M.FULL_DIR)
    assert beside["asset"] == CPU_ZIP
    assert _sha(host.root / M.FULL_DIR / beside["server_relpath"]) == full_server

    before = _tree_digest(host.root)
    capsys.readouterr()
    assert host.install() == server
    assert "already matches" in capsys.readouterr().out
    assert _tree_digest(host.root) == before and host.downloads == [] and host.asked == []


@pytest.mark.parametrize(
    "system, accel, amd, slim",
    [
        ("Linux", "cuda", False, True),
        ("Linux", "vulkan", True, True),
        ("Linux", "vulkan", False, False),  # asked for by hand on an Intel or NVIDIA card
        ("Linux", "cpu", False, False),
        ("Windows", "cuda", False, True),
        ("Windows", "vulkan", True, True),
        ("Windows", "vulkan", False, False),
        ("Windows", "cpu", True, False),
        ("Darwin", "metal", False, False),
        ("Darwin", "cpu", False, False),
    ],
)
def test_who_gets_the_slim_package(monkeypatch, system, accel, amd, slim):
    monkeypatch.setattr(M.platform, "system", lambda: system)
    monkeypatch.setattr(M, "_amd_gpu_present", lambda: amd)
    assert M.slim_fits(accel) is slim


@pytest.mark.parametrize("accel", ["cuda", "vulkan"])
@pytest.mark.parametrize(
    "system, machine, where",
    [
        ("Linux", "x86_64", "ubuntu-x64"),
        ("Linux", "aarch64", "ubuntu-arm64"),
        ("Windows", "AMD64", "windows-x64"),
        ("Windows", "ARM64", "windows-arm64"),
    ],
)
def test_every_system_picks_its_own_slim_package(host, monkeypatch, system, machine, where, accel):
    windows = system == "Windows"
    os_key, arch = ("windows" if windows else "linux"), where.rsplit("-", 1)[1]
    libs = [f"ggml{n}.dll" for n in ("-base", "", "-cpu", f"-{accel}")]
    if not windows:
        libs = ["libggml-base.so.1", "libggml.so.1", "libggml-cpu.so", f"libggml-{accel}.so"]
    for old in host.llama.iterdir():
        old.unlink()
    for name in libs:
        (host.llama / name).write_bytes(name.encode())
    monkeypatch.setattr(M.platform, "system", lambda: system)
    monkeypatch.setattr(M.platform, "machine", lambda: machine)
    monkeypatch.setattr(M, "_llama_cpp_install", lambda: (13, host.llama))
    monkeypatch.setattr(M, "_linux_cuda_runtime_available", lambda *a, **k: True)
    monkeypatch.setattr(M, "torch_provides_cuda_runtime", lambda *a, **k: True)
    info = W.HostInfo(system, machine, os_key, arch, ".zip", windows, False, False)
    monkeypatch.setattr(W, "detect_host", lambda: info)
    host.publish_slim(where = where, sonames = libs[:2])
    server = host.install(accel)
    assert host.record()["asset"].endswith(f"-bin-{where}-slim.zip")
    assert host.record()["backend"] == accel
    assert all((server.parent / name).is_file() for name in libs)


@pytest.mark.parametrize("module", ["libggml-hip.so", None])
def test_a_llama_without_vulkan_keeps_the_full_package_on_amd(host, module):
    """ROCm packages of llama.cpp have no Vulkan, and a CPU one has no card at all."""
    (host.llama / "libggml-vulkan.so").unlink()
    if module:
        (host.llama / module).write_bytes(b"hip")
    host.publish_slim()
    host.install()
    assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()


@pytest.fixture
def rocm(host, monkeypatch):
    """A headless AMD server: llama.cpp on ROCm, no Vulkan driver."""
    (host.llama / "libggml-vulkan.so").unlink()
    (host.llama / "libggml-hip.so").write_bytes(b"hip")
    catalog = host.llama / "rocblas" / "library"
    catalog.mkdir(parents = True)
    (catalog / "TensileLibrary.dat").write_bytes(b"kernels")
    host.kfd, host.device, host.vulkan = True, True, False
    host.version = "audio.cpp test\nbackends: cpu, hip"

    def self_test(
        server,
        *,
        backend,
        extra_dirs = (),
        require_vulkan_device = False,
    ):
        host.tested.append(backend)
        if require_vulkan_device and not host.vulkan:
            raise M.NoVulkanDevice("no Vulkan GPU")
        return host.version

    def resolve(
        accel,
        token,
        tag = None,
    ):
        full = host.releases[tag or host.latest]
        if accel == "vulkan":
            tag = full["tag_name"]
            full = _release(
                host.tmp_path / "vk" / tag, f"audio-{tag}-bin-windows-x64-vulkan.zip", tag = tag
            )
        return FORK, full, full["assets"][0]["name"]

    host.tested = []
    monkeypatch.setattr(M, "resolve", resolve)
    access = M.os.access
    monkeypatch.setattr(
        M.os, "access", lambda path, mode: host.kfd if path == "/dev/kfd" else access(path, mode)
    )
    monkeypatch.setattr(M, "smoke_test_staged_server", self_test)
    monkeypatch.setattr(M, "detect_accelerator", lambda: "vulkan")
    monkeypatch.setattr(M, "_rocm_lists_gpu", lambda server: host.device)
    monkeypatch.setattr(M, "_vulkan_host_state", lambda: ["found" if host.vulkan else "missing"])
    return host


def _on(host):
    record = host.record()
    return record.get("install_kind"), record["accelerator"], record["backend"]


def test_amd_without_vulkan_runs_on_the_rocm_of_llama(rocm, capsys):
    rocm.publish_slim()
    server = rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip")
    assert (server.parent / "libggml-hip.so").is_file()
    assert (server.parent / "rocblas" / "library" / "TensileLibrary.dat").is_file()
    assert "audio runs on the CPU" not in capsys.readouterr().out
    rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip") and rocm.downloads == []


def test_an_install_that_fell_back_to_the_cpu_moves_to_rocm(rocm):
    rocm.install("auto")
    assert _on(rocm) == (None, "cpu", "cpu")
    rocm.publish_slim()
    rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip")


@pytest.mark.parametrize(
    "why", ["no access to the card", "no card listed", "llama.cpp has no ROCm"]
)
def test_amd_without_vulkan_and_without_rocm_stays_on_the_cpu(rocm, capsys, why):
    if why == "no access to the card":
        rocm.kfd = False
    elif why == "no card listed":
        rocm.device = False
    else:
        (rocm.llama / "libggml-hip.so").unlink()
    rocm.publish_slim()
    rocm.install("auto")
    assert rocm.record()["accelerator"] == "cpu" and "install_kind" not in rocm.record()
    assert "audio runs on the CPU" in capsys.readouterr().out
    rocm.install("auto")
    assert rocm.downloads == []


def test_working_vulkan_stays_as_it_is_beside_rocm(rocm):
    rocm.vulkan = True
    rocm.publish_slim()
    rocm.install("auto")
    assert _on(rocm) == (None, "vulkan", "vulkan") and "hip" not in rocm.tested


def test_a_new_release_before_its_slim_package_stays_on_rocm(rocm):
    rocm.publish_slim()
    rocm.install("auto")
    newer = "v9.9.9-unsloth.1"
    rocm.publish_full(newer)
    rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip") and rocm.record()["release_tag"] == FORK_TAG
    rocm.publish_slim(full_tag = newer)
    rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip") and rocm.record()["release_tag"] == newer


def test_the_full_package_can_be_asked_for_on_rocm(rocm, monkeypatch):
    rocm.publish_slim()
    rocm.install("auto")
    monkeypatch.setenv("UNSLOTH_AUDIO_CPP_PACKAGE", "full")
    rocm.install("auto")
    assert _on(rocm) == (None, "cpu", "cpu")


def test_rocm_is_tried_again_once_the_account_may_open_the_card(rocm, monkeypatch):
    nodes = []
    real = M.glob.glob
    monkeypatch.setattr(
        M.glob, "glob", lambda p, **kw: nodes if p.startswith("/dev/dri/") else real(p, **kw)
    )
    access = M.os.access
    monkeypatch.setattr(M.os, "access", lambda p, mode: p in nodes or access(p, mode))
    rocm.publish_slim()
    rocm.device = False
    rocm.install("auto")
    assert _on(rocm) == (None, "cpu", "cpu")
    rocm.device = True
    nodes.append("/dev/dri/renderD128")
    rocm.install("auto")
    assert _on(rocm) == ("slim", "hip", "hip")


def test_an_nvidia_card_added_later_leaves_rocm(rocm, monkeypatch):
    rocm.publish_slim()
    rocm.install("auto")
    monkeypatch.setattr(M, "detect_accelerator", lambda: "cuda")
    assert M._slim_accel("cuda", rocm.record(), "cuda") == "cuda"
    assert not M._record_fits_request(rocm.record(), "auto", "cuda")


def test_a_machine_without_an_accelerator_keeps_the_full_package(host):
    host.publish_slim()
    for _ in range(2):
        host.install("cpu")
        assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()
        assert host.asked == []
    host.install("vulkan")
    assert host.record()["install_kind"] == "slim"
    host.install("cpu")
    assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()


def test_a_fresh_install_takes_the_slim_package_alone(host):
    host.publish_slim()
    host.install()
    assert host.record()["install_kind"] == "slim"
    assert not (host.root / M.FULL_DIR).exists()
    assert len(host.downloads) == 1


@pytest.mark.parametrize(
    "why", ["no llama.cpp", "other ggml", "library missing", "opted out", "pinned release"]
)
def test_the_full_package_when_nothing_pairs(host, monkeypatch, why):
    host.publish_slim()
    if why == "no llama.cpp":
        host.tree = None
    elif why == "other ggml":
        host.tree = OTHER_TREE
    elif why == "library missing":
        (host.llama / LIBS[0]).unlink()
    elif why == "opted out":
        monkeypatch.setenv("UNSLOTH_AUDIO_CPP_PACKAGE", "full")
    else:
        monkeypatch.setenv("UNSLOTH_AUDIO_CPP_TAG", FORK_TAG)
    host.install()
    assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()


def test_a_manifest_for_another_ggml_is_refused(host):
    tag = host.publish_slim()
    host.releases[tag]["assets"][0]["artifact"]["requires_ggml_tree"] = OTHER_TREE
    host.install()
    assert host.record()["asset"] == CPU_ZIP


@pytest.mark.parametrize("answer", [RuntimeError("does not start"), "x\nbackends: cpu"])
def test_a_failed_self_test_leaves_the_full_package_and_is_not_repeated(host, answer):
    """It does not start, or starts without the backend this machine needs."""
    host.install()
    server = _tree_digest(host.root / "bin")
    host.publish_slim()
    host.version = answer
    host.install()
    assert _tree_digest(host.root / "bin") == server
    assert host.record()["slim_refused"] == SLIM_TAG and "install_kind" not in host.record()
    assert len(host.downloads) == 1
    host.version = BACKENDS
    host.install()
    assert host.downloads == [] and host.asked == []
    # Another llama.cpp brings another slim package, which gets its own chance.
    host.tree = OTHER_TREE
    tag = host.publish_slim(tree = OTHER_TREE)
    host.install()
    assert host.record()["slim_release_tag"] == tag


@pytest.mark.parametrize("step", ["the old folder", "the new folder"])
def test_a_folder_windows_does_not_let_move_leaves_the_full_package(host, monkeypatch, step):
    host.install()
    before = _tree_digest(host.root)
    host.publish_slim()
    replace, refused = M.os.replace, []

    def locked(src, dst):
        moved = src if step == "the old folder" else dst
        if M.Path(moved) == host.root and not refused:
            refused.append(src)
            raise PermissionError(13, "Access is denied")
        return replace(src, dst)

    monkeypatch.setattr(M.os, "replace", locked)
    host.install()
    assert refused and _tree_digest(host.root) == before
    host.install()
    assert host.record()["install_kind"] == "slim" and (host.root / "full").is_dir()


def test_a_slim_install_does_not_download_a_refused_newer_one_again(host):
    host.publish_slim()
    host.install()
    server = _tree_digest(host.root)
    host.tree = OTHER_TREE
    host.publish_slim(tree = OTHER_TREE)
    host.version = RuntimeError("does not start")
    host.install()
    assert len(host.downloads) == 1 and host.record()["slim_release_tag"] == SLIM_TAG
    host.install()
    assert host.downloads == []
    assert {k: v for k, v in _tree_digest(host.root).items() if "INFO" not in str(k)} == {
        k: v for k, v in server.items() if "INFO" not in str(k)
    }


def test_a_running_server_is_never_replaced(host, monkeypatch):
    host.install()
    host.publish_slim()
    monkeypatch.setattr(M, "_server_in_use", lambda server: server is not None)
    host.install()
    assert host.record()["asset"] == CPU_ZIP
    assert host.downloads == []


def test_a_new_llama_without_its_slim_release_keeps_the_working_slim_package(host):
    host.publish_slim()
    host.install()
    before = _tree_digest(host.root)
    host.tree = OTHER_TREE
    host.install()
    assert _tree_digest(host.root) == before and host.downloads == []
    tag = host.publish_slim(tree = OTHER_TREE)
    host.install()
    assert host.record()["slim_release_tag"] == tag


def test_a_llama_update_leaves_the_slim_package_whole(host):
    """llama.cpp's folder is swapped for another ggml: the slim package holds its own links to the old files."""
    host.publish_slim()
    server = host.install()
    before = {name: (server.parent / name).read_bytes() for name in LIBS}
    old = host.llama.with_name("old")
    host.llama.rename(old)
    host.llama.mkdir()
    for name in LIBS:
        (old / name).unlink()
        (host.llama / name).write_bytes(b"new " + name.encode())
    host.tree = OTHER_TREE
    assert host.install() == server
    assert {name: (server.parent / name).read_bytes() for name in LIBS} == before


def test_a_new_release_before_its_slim_package_takes_the_full_one_until_then(host):
    host.latest = OLDER_TAG
    host.publish_full(OLDER_TAG)
    host.publish_slim(OLDER_TAG)
    host.install()
    assert host.record()["install_kind"] == "slim"
    host.latest = FORK_TAG
    host.install()
    assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()
    host.publish_slim(FORK_TAG)
    host.install()
    assert host.record()["slim_release_tag"] == SLIM_TAG
    assert host.record(M.FULL_DIR)["asset"] == CPU_ZIP


def test_offline_the_slim_package_and_its_full_one_stay(host, monkeypatch):
    host.install()
    host.publish_slim()
    server = host.install()
    before = _tree_digest(host.root)

    def offline(*a, **k):
        raise M.ReleaseLookupUnavailable("no network")

    monkeypatch.setattr(M, "resolve", offline)
    host.latest = None
    assert host.install() == server
    assert _tree_digest(host.root) == before and host.downloads == []
    # A refused model needs no network either.
    assert M.main(["--install-dir", str(host.root), "--full-beside"]) == M.EXIT_OK
    assert host.downloads == []


def test_a_slim_download_that_breaks_off_leaves_the_working_full_package(host, monkeypatch):
    host.install()
    before = _tree_digest(host.root / "bin")
    host.publish_slim()

    def broken(url, dest):
        raise OSError("connection reset")

    monkeypatch.setattr(M, "_download", broken)
    host.install()
    assert _tree_digest(host.root / "bin") == before
    assert "slim_refused" not in host.record(), "the next run tries again"


def test_the_full_package_can_be_asked_for_on_a_slim_install(host, monkeypatch):
    host.publish_slim()
    host.install()
    monkeypatch.setenv("UNSLOTH_AUDIO_CPP_PACKAGE", "full")
    for _ in range(2):
        host.install()
        assert host.record()["asset"] == CPU_ZIP and "install_kind" not in host.record()
    assert host.downloads == []
    monkeypatch.delenv("UNSLOTH_AUDIO_CPP_PACKAGE")
    host.install()
    assert host.record()["install_kind"] == "slim"


def test_a_used_full_package_stays_when_its_update_fails(host, monkeypatch):
    host.latest = OLDER_TAG
    host.publish_full(OLDER_TAG)
    host.install()
    host.publish_slim(OLDER_TAG)
    host.install()
    (host.root / M.FULL_DIR / M.FULL_USED_MARKER).touch()
    host.latest = FORK_TAG
    host.publish_slim(FORK_TAG)
    real = host._download

    def only_slim(url, dest):
        if "-slim" not in url:
            raise OSError("connection reset")
        real(url, dest)

    monkeypatch.setattr(M, "_download", only_slim)
    host.install()
    assert host.record()["slim_release_tag"] == SLIM_TAG
    assert host.record(M.FULL_DIR)["release_tag"] == OLDER_TAG


@pytest.mark.parametrize("used", [False, True])
def test_the_next_release_updates_a_used_full_package_and_drops_an_unused_one(host, used):
    host.latest = OLDER_TAG
    host.publish_full(OLDER_TAG)
    host.install()
    host.publish_slim(OLDER_TAG)
    host.install()
    if used:
        (host.root / M.FULL_DIR / M.FULL_USED_MARKER).touch()
    host.latest = FORK_TAG
    host.publish_slim(FORK_TAG)
    host.install()
    assert host.record()["slim_release_tag"] == SLIM_TAG
    assert (host.root / M.FULL_DIR).is_dir() is used
    if used:
        assert host.record(M.FULL_DIR)["release_tag"] == FORK_TAG
        assert (host.root / M.FULL_DIR / M.FULL_USED_MARKER).is_file()


def test_full_beside_downloads_the_full_package_of_the_same_release_once(host):
    host.publish_slim()
    host.install()
    slim = _sha(host.root / M.SERVER_NAME)
    host.latest = "v9.9.9-unsloth.1"  # newer than the installed one: the pair stays one release
    host.downloads.clear()
    assert M.main(["--install-dir", str(host.root), "--full-beside"]) == M.EXIT_OK
    assert host.record(M.FULL_DIR)["asset"] == CPU_ZIP
    assert host.record()["install_kind"] == "slim" and _sha(host.root / M.SERVER_NAME) == slim
    assert len(host.downloads) == 1
    assert M.main(["--install-dir", str(host.root), "--full-beside"]) == M.EXIT_OK
    assert len(host.downloads) == 1


def test_full_beside_on_a_full_install_changes_nothing(host):
    host.install()
    before = _tree_digest(host.root)
    assert M.main(["--install-dir", str(host.root), "--full-beside"]) == M.EXIT_OK
    assert _tree_digest(host.root) == before


def test_a_damaged_slim_package_is_repaired(host):
    host.publish_slim()
    server = host.install()
    (server.parent / LIBS[2]).unlink()
    host.install()
    assert (server.parent / LIBS[2]).is_file() and host.record()["install_kind"] == "slim"
