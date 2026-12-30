# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A GGUF push asks the Hub before it converts, and a failed upload does not throw the finished files away."""

import os
import re
import shutil
import tempfile
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest

import unsloth.save as S

REPO = "me/My-Model"


def _refusal(status):
    request = httpx.Request("POST", "https://huggingface.co/api/repos/create")
    response = httpx.Response(status, request = request)
    error = huggingface_hub.errors.HfHubHTTPError.__new__(huggingface_hub.errors.HfHubHTTPError)
    Exception.__init__(error, f"{status} from the Hub")
    error.response = response
    return error


class _Hub:
    """The calls of one push, in order, and the folders they would publish."""

    def __init__(self):
        self.calls, self.fails, self.public, self.published = [], {}, False, None
        self.exists = False
        self.files = [".gitattributes"]
        hub = self

        class Api:
            def __init__(self, *args, **kwargs):
                pass

            def __getattr__(self, name):
                return lambda *args, **kwargs: hub.answer(name, *args, **kwargs)

        self.Api = Api

    def answer(self, name, *args, **kwargs):
        self.calls.append(name)
        if name in self.fails:
            raise self.fails[name]
        if name == "whoami":
            return {"name": "me"}
        if name == "repo_info":
            files = [SimpleNamespace(rfilename = file) for file in self.files]
            return SimpleNamespace(private = not self.public, siblings = files)
        if name == "file_exists":
            return args[1] in self.files
        if name == "repo_exists":
            return self.exists
        if name == "create_commit":
            self.published = {
                item.path_in_repo: _bytes(item.path_or_fileobj) for item in kwargs["operations"]
            }
        if name == "upload_folder":
            self.published = _read(kwargs["folder_path"])
        return SimpleNamespace(pr_url = None)


def _bytes(source):
    return source if isinstance(source, bytes) else open(source, "rb").read()


def _read(folder):
    return {name: _bytes(os.path.join(folder, name)) for name in os.listdir(folder)}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    hub = _Hub()
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.Api)
    monkeypatch.setattr(S, "HfApi", hub.Api)
    monkeypatch.setattr(S, "_in_ram", lambda path: False)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.chdir(tmp_path)
    hub.temp, hub.during = temp, lambda: None

    def convert(save_directory, **kwargs):
        hub.calls.append("convert")
        output = f"{save_directory}_gguf"
        os.makedirs(output)
        os.makedirs(save_directory, exist_ok = True)
        files = {
            f"{save_directory}/model.safetensors": b"the 16 bit merge",
            f"{save_directory}/config.json": b"{}",
            f"{output}/base.Q8_0.gguf": b"GGUF q8",
            f"{output}/base.Q4_K_M.gguf": b"GGUF q4",
            f"{output}/Modelfile": b"FROM base.Q8_0.gguf",
        }
        for path, data in files.items():
            with open(path, "wb") as file:
                file.write(data)
        hub.during()
        return {
            "gguf_files": [f"{output}/base.Q8_0.gguf", f"{output}/base.Q4_K_M.gguf"],
            "modelfile_location": f"{output}/Modelfile",
            "want_full_precision": False,
            "is_vlm": False,
            "fix_bos_token": False,
            "save_directory": save_directory,
        }

    monkeypatch.setattr(S, "unsloth_save_pretrained_gguf", convert)
    return hub


def _push(repo = REPO, **kwargs):
    return S.unsloth_push_to_hub_gguf(object(), repo, tokenizer = object(), token = "x", **kwargs)


def _kept(hub, message):
    folder = re.search(r"kept in (.+)", message).group(1)
    assert os.path.realpath(folder).startswith(os.path.realpath(hub.temp) + os.sep)
    return folder


@pytest.mark.parametrize(
    "call, status", [("create_repo", 401), ("create_repo", 403), ("whoami", 401)]
)
@pytest.mark.parametrize("use_temp_dir", [None, False])
def test_a_refused_token_or_owner_is_reported_before_the_conversion(
    hub, call, status, use_temp_dir
):
    hub.fails[call] = _refusal(status)
    with pytest.raises(RuntimeError, match = f"Failed to upload to Hugging Face Hub.*{status}"):
        _push("My-Model" if call == "whoami" else REPO, use_temp_dir = use_temp_dir)
    assert "convert" not in hub.calls and os.listdir(hub.temp) == []


def test_a_private_push_into_a_public_repo_is_refused_before_the_conversion(hub):
    hub.public = True
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        _push(private = True)
    assert "convert" not in hub.calls and hub.published is None


def test_a_branch_that_cannot_be_made_is_reported_before_the_conversion(hub):
    hub.fails["create_branch"] = _refusal(403)
    with pytest.raises(RuntimeError, match = "403"):
        _push(revision = "dev")
    assert "convert" not in hub.calls
    _push(revision = "dev", create_pr = True)  # a pull request needs no branch of its own
    assert hub.published is not None


def test_an_unknown_type_does_not_make_a_repo(hub):
    with pytest.raises(RuntimeError, match = "q9_9"):
        _push(quantization_method = "q9_9")
    assert hub.calls == []


@pytest.mark.parametrize("private", [None, False, True])
@pytest.mark.parametrize("repo", [REPO, "My-Model"])
def test_a_push_asks_the_hub_as_often_as_before(hub, private, repo):
    assert _push(repo, private = private) == REPO
    before = ["whoami"] * (repo != REPO) + ["create_repo"] + ["repo_info"] * bool(private)
    # Second answer of a private push: still private, and has a card or not.
    after = ["repo_info" if private else "file_exists", "create_commit"]
    assert hub.calls == before + ["convert"] + after
    names = {"base.Q8_0.gguf", "base.Q4_K_M.gguf", "Modelfile", "config.json", "README.md"}
    assert set(hub.published) == names and os.listdir(hub.temp) == []


@pytest.mark.parametrize("private", [None, True])
def test_a_card_on_the_hub_is_kept(hub, capsys, private):
    hub.files.append("README.md")
    _push(private = private)
    assert "README.md" not in hub.published
    assert "already has a model card" in capsys.readouterr().out


def test_a_repo_made_public_during_the_export_gets_no_private_weights(hub):
    hub.during = lambda: setattr(hub, "public", True)
    with pytest.raises(RuntimeError, match = "already exists and is public") as error:
        _push(private = True)
    assert hub.published is None and "create_commit" not in hub.calls
    # The files stay, but nobody is told to put them into the public repo.
    assert "upload_folder" not in str(error.value)
    assert _read(_kept(hub, str(error.value)))["base.Q8_0.gguf"] == b"GGUF q8"


@pytest.mark.parametrize(
    "where", [{}, {"revision": "dev"}, {"create_pr": True}, {"private": True}, {"card": True}]
)
def test_a_dropped_upload_keeps_exactly_what_it_would_have_published(hub, where):
    where = dict(where)
    if where.pop("card", False):
        hub.files.append("README.md")
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError, match = "the line dropped") as error:
        _push(**where)
    message = str(error.value)
    folder = _kept(hub, message)
    assert ("still private" in message) == ("private" in where)
    assert "'x'" not in message  # the token
    # Not the 16-bit merge.
    (left,) = os.listdir(hub.temp)
    assert sorted(os.listdir(hub.temp / left)) == [".repo_id", "My-Model"]
    # The printed command publishes what the push would have.
    command = next(line for line in message.splitlines() if "upload_folder(" in line)
    exec(command.strip(), {"HfApi": hub.Api})
    by_hand = hub.published
    hub.fails.clear()
    _push(**where)
    assert by_hand == hub.published
    # The next push took the place of the kept files.
    assert not os.path.exists(folder) and os.listdir(hub.temp) == []


def test_failed_pushes_do_not_pile_up(hub):
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    folders = []
    for repo in (REPO, REPO, "me/other"):
        with pytest.raises(RuntimeError) as error:
            _push(repo)
        folders.append(_kept(hub, str(error.value)))
    assert [os.path.isdir(folder) for folder in folders] == [False, True, True]
    # Nothing is removed while the Hub does not take a new push.
    hub.fails["create_repo"] = ConnectionError("away")
    with pytest.raises(RuntimeError, match = "away"):
        _push()
    assert os.path.isdir(folders[1])


@pytest.mark.parametrize("step", ["convert", "create_commit"])
def test_a_stopped_push_leaves_nothing(hub, step):
    def stop():
        raise KeyboardInterrupt

    if step == "convert":
        hub.during = stop
    else:
        hub.fails[step] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        _push()
    assert os.listdir(hub.temp) == []


def test_a_push_from_the_current_folder_says_where_its_files_are(hub):
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError, match = "GGUF files are in My-Model_gguf"):
        _push(use_temp_dir = False)
    assert "base.Q8_0.gguf" in os.listdir("My-Model_gguf") and os.listdir(hub.temp) == []


def test_a_config_from_the_checkpoint_of_the_user_is_copied(hub, monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("mine")
    convert = S.unsloth_save_pretrained_gguf
    monkeypatch.setattr(
        S,
        "unsloth_save_pretrained_gguf",
        lambda **kwargs: {**convert(**kwargs), "save_directory": str(tmp_path)},
    )
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError) as error:
        _push()
    assert _read(_kept(hub, str(error.value)))["config.json"] == b"mine"
    assert (tmp_path / "config.json").read_text() == "mine"


@pytest.mark.parametrize("copy", [True, False])
def test_files_that_cannot_be_moved_are_copied_or_named(hub, monkeypatch, copy):
    def refuse(*args):
        raise PermissionError("open in another program")

    monkeypatch.setattr(S.os, "replace", refuse)
    if not copy:
        monkeypatch.setattr(S.shutil, "copyfile", refuse)
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError, match = "the line dropped") as error:
        _push()
    assert isinstance(error.value.__cause__, ConnectionError)
    if copy:
        assert _read(_kept(hub, str(error.value)))["base.Q8_0.gguf"] == b"GGUF q8"
    else:
        assert "could not be kept" in str(error.value) and os.listdir(hub.temp) == []


def test_a_file_that_is_still_open_is_kept(hub):
    held = []
    hub.during = lambda: held.append(open(next(hub.temp.rglob("base.Q8_0.gguf")), "rb"))
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    try:
        with pytest.raises(RuntimeError) as error:
            _push()
        assert _read(_kept(hub, str(error.value)))["base.Q8_0.gguf"] == b"GGUF q8"
    finally:
        held[0].close()


def test_nothing_is_kept_in_ram(hub, monkeypatch):
    monkeypatch.setattr(S, "_in_ram", lambda path: True)
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError, match = "(?s)the line dropped.*is in RAM.*TMPDIR"):
        _push()
    assert os.listdir(hub.temp) == []


def test_only_the_folder_of_a_failed_push_is_removed(hub):
    hub.fails["create_commit"] = ConnectionError("the line dropped")
    with pytest.raises(RuntimeError) as error:
        _push()
    ours = os.path.dirname(_kept(hub, str(error.value)))
    shutil.copytree(ours, hub.temp / "unsloth_kept_upload_my_copy")
    (hub.temp / "unsloth_kept_upload_notes").mkdir()
    (hub.temp / "unsloth_kept_upload_file").write_text("mine")
    os.rename(_kept(hub, str(error.value)), hub.temp / "moved")
    S._drop_kept_upload(REPO)
    left = {"unsloth_kept_upload_my_copy", "unsloth_kept_upload_notes", "unsloth_kept_upload_file"}
    assert set(os.listdir(hub.temp)) == left | {"moved"}


@pytest.mark.parametrize("public", [False, True])
def test_a_revision_the_hub_cannot_show_still_tells_whether_the_repo_is_private(hub, public):
    def repo_info(revision = None, **kwargs):
        if revision is not None:
            raise _refusal(404)
        return SimpleNamespace(private = not public, siblings = [])

    api = SimpleNamespace(repo_info = repo_info, file_exists = lambda *args, **kwargs: True)
    asked = S._AskedOnce(api, "refs/pr/3")
    if public:
        with pytest.raises(RuntimeError, match = "already exists and is public"):
            S._refuse_private_push_to_public_repo(REPO, True, api = asked)
    else:
        S._refuse_private_push_to_public_repo(REPO, True, api = asked)
    assert asked.file_exists(REPO, "README.md", revision = "refs/pr/3")


@pytest.mark.parametrize("fails", [False, True, "public"])
def test_an_openvino_push_keeps_its_files_too(hub, monkeypatch, capsys, fails):
    import unsloth.models.quantized_base_export as Q

    def export(cmd, env = None):
        os.makedirs(cmd[-1])
        for name in ("openvino_model.xml", "openvino_tokenizer.xml"):
            with open(os.path.join(cmd[-1], name), "wb") as file:
                file.write(b"ir")
        hub.public = fails == "public"

    monkeypatch.setattr(S, "unsloth_generic_save", lambda **kwargs: None)
    monkeypatch.setattr(S.subprocess, "check_call", export)
    monkeypatch.setattr(S, "_openvino_export_args", lambda kind, options: [])
    monkeypatch.setattr(S, "_openvino_cli_parser", lambda: None)
    monkeypatch.setattr(S, "_source_tokenizer_class", lambda *args, **kwargs: None)
    monkeypatch.setattr(Q, "refuse_packed_merge", lambda *args: None)
    monkeypatch.setitem(__import__("sys").modules, "openvino", SimpleNamespace())
    model = SimpleNamespace(config = SimpleNamespace(model_type = None))
    if fails is True:
        hub.fails["upload_folder"] = ConnectionError("the line dropped")
    try:
        S._unsloth_save_openvino(
            model, REPO, None, push_to_hub = True, private = True, token = "x", task = "t"
        )
    except (ConnectionError, RuntimeError) as error:
        assert fails and ("is public" in str(error)) == (fails == "public")
        said = capsys.readouterr().out
        assert ("upload_folder(" in said) == (fails is True) and hub.published is None
        folder = _kept(hub, said)
        assert sorted(_read(folder)) == ["openvino_model.xml", "openvino_tokenizer.xml"]
        S._drop_kept_upload(REPO)
    else:
        assert not fails and "openvino_model.xml" in hub.published
    assert os.listdir(hub.temp) == []


@pytest.mark.parametrize("entry", ["_push_to_hub_gguf", "_upload_sentence_model"])
@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize(
    "error", [_refusal(401), _refusal(403), _refusal(404), ConnectionError("a short break")]
)
def test_an_embedding_push_stops_when_the_hub_refuses_it(hub, monkeypatch, entry, error, exists):
    st = pytest.importorskip("unsloth.models.sentence_transformer")
    monkeypatch.setattr(st, "HfApi", hub.Api)
    hub.fails["create_repo"], hub.exists = error, exists
    converted = []

    def convert(self, **kwargs):
        converted.append(1)
        return {"gguf_files": []}

    monkeypatch.setattr(st, "_save_pretrained_gguf", convert)
    write = (lambda folder: converted.append(1),) if entry == "_upload_sentence_model" else ()
    model = [SimpleNamespace(auto_model = object())]
    monkeypatch.setattr(st, "_encoder_dir", lambda *args: "", raising = False)
    push = lambda: getattr(st, entry)(model, REPO, *write, token = "x")
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is None or (status == 404 and exists):
        push()  # the Hub may be back after the export, and a mirror may not know create_repo
        assert converted
    else:
        with pytest.raises(type(error)):
            push()
        assert converted == []
