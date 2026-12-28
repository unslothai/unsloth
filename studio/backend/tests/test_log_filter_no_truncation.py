# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Long strings with commas or slashes pass through unmodified, while lease redaction still fires."""

from loggers.handlers import filter_sensitive_data


def _run(event_dict):
    return filter_sensitive_data(logger = None, method_name = "info", event_dict = event_dict)


class TestNoTruncation:
    def test_gguf_size_summary_survives(self):
        event = (
            "GGUF size: 232.9 GB, est. KV cache: 87.0 GB, context: 259072, "
            "GPUs free: [(0, 80000), (1, 80000)], selected: [0, 1], --fit: off"
        )
        out = _run({"event": event})
        assert out["event"] == event
        assert "..." not in out["event"]

    def test_mmproj_path_survives(self):
        event = (
            "Using mmproj for vision: "
            "/home/user/.cache/unsloth/models/some-vision-model-uncensored-r1-distill/mmproj-F16.gguf"
        )
        out = _run({"event": event})
        assert out["event"] == event

    def test_llama_server_command_survives(self):
        event = (
            "Starting llama-server: /home/user/.unsloth/studio/llama.cpp/build/bin/llama-server "
            "-m /home/user/.cache/unsloth/models/foo.gguf --port 8090 -c 259072 --parallel 1 "
            "--flash-attn on --mmproj /home/user/.cache/unsloth/models/mmproj-F16.gguf"
        )
        out = _run({"event": event})
        assert out["event"] == event

    def test_traceback_with_paths_survives(self):
        traceback_str = (
            "Traceback (most recent call last):\n"
            '  File "/home/user/.unsloth/studio/unsloth_studio/lib/python3.11/site-packages/'
            'studio/backend/core/inference/llama_cpp.py", line 2312, in start\n'
            '    raise RuntimeError("llama-server crashed: bad alloc, /dev/shm full")\n'
            "RuntimeError: llama-server crashed: bad alloc, /dev/shm full"
        )
        out = _run({"event": "llama-server crashed", "exception": traceback_str})
        assert out["exception"] == traceback_str
        assert "..." not in out["exception"]

    def test_nested_long_string_in_dict_survives(self):
        long_value = (
            "/very/long/path/with,many,commas,and/slashes/that/used/to/get/"
            "chopped/to/twenty/chars/file.gguf"
        )
        out = _run({"event": "load", "details": {"path": long_value}})
        assert out["details"]["path"] == long_value


class TestUrlLoginRedaction:
    def test_password_holding_an_at_sign_is_masked_whole(self):
        out = _run({"event": "No vLLM version from http://dan:pa@ss99word@gpu.local:8000/v1"})
        assert out["event"] == "No vLLM version from http://<redacted>@gpu.local:8000/v1"

    def test_an_at_sign_in_the_query_does_not_hide_the_host(self):
        out = _run({"event": "GET http://dan:pa@ss99word@gpu.local?m=a@b"})
        assert out["event"] == "GET http://<redacted>@gpu.local?m=a@b"

    def test_query_and_fragment_without_a_login(self):
        event = "http://host?m=a@b http://host:8000#m@b http://[::1]?m=a@b"
        assert _run({"event": event})["event"] == event


class TestNativePathLeaseRedactionStillWorks:
    """Guards PR #5246's redaction from being lost alongside the truncation block."""

    def test_inline_native_path_lease_value_redacted(self):
        event = (
            "rejected request: native_path_lease=AAAAAA.BBBBBB extra context "
            "with /some/path,values"
        )
        out = _run({"event": event})
        assert "AAAAAA.BBBBBB" not in out["event"]
        assert "<redacted native path lease>" in out["event"]

    def test_camelcase_native_path_lease_dict_key_redacted(self):
        out = _run({"event": "load", "nativePathLease": "AAAAAA.BBBBBB"})
        assert out["nativePathLease"] == "<redacted native path lease>"

    def test_snakecase_native_path_lease_dict_key_redacted(self):
        out = _run({"event": "load", "native_path_lease": "AAAAAA.BBBBBB"})
        assert out["native_path_lease"] == "<redacted native path lease>"

    def test_nested_native_path_lease_key_redacted(self):
        out = _run({"event": "load", "payload": {"nativePathLease": "AAAAAA.BBBBBB"}})
        assert out["payload"]["nativePathLease"] == "<redacted native path lease>"

    def test_url_credentials_redacted_in_strings_args_and_exceptions(self):
        url = "http://bob:hunter2@127.0.0.1:9/v1/models"
        out = _run(
            {
                "event": f"Failed to list models: {url}",
                "positional_args": ("custom", url),
                "exc": ValueError(f"Client error for url '{url}'"),
            }
        )
        assert "hunter2" not in repr(out)
        assert "http://<redacted>@127.0.0.1:9/v1/models" in out["event"]

    def test_url_credentials_and_adjacent_fields_survive_export_safely(self):
        import json

        from utils.debug_log_export import _redact_record

        expected = "http://<redacted>@127.0.0.1:8000/v1"
        for password in ('s3"cret', '1234"!hidden42', '1234",hidden42', '1234","hidden42'):
            url = f"http://user:{password}@127.0.0.1:8000/v1"
            assert _run({"event": url})["event"] == expected
            assert _redact_record(url.encode()) == expected
            assert json.loads(_redact_record(json.dumps(url).encode())) == expected
        for password in (
            "s3',cret",
            "123',token=private42",
            "123',secret=private42",
        ):
            error = f"Client error for url 'https://user:{password}@host/v1'"
            expected = "Client error for url 'https://<redacted>@host/v1'"
            assert _run({"event": error})["event"] == expected
            assert json.loads(_redact_record(json.dumps(error).encode())) == expected
        plain = "Client(url='http://host:8000',api_key=front@remaining123)"
        assert _run({"event": plain})["event"] == plain
        assert "remaining123" not in _redact_record(plain.encode())
        for login in (
            "alice:123,secret=hunter2",
            "user,token=service:password123",
            "user;token=private42",
        ):
            ambiguous = f"http://{login}@host/v1"
            expected = "http://<redacted>/v1"
            assert _run({"event": ambiguous})["event"] == expected
            assert json.loads(_redact_record(json.dumps(ambiguous).encode())) == expected
        for password in ("123','role':'private42", "123',token='private42"):
            error = f"Client error for url 'http://user:{password}@host/v1'"
            expected = "Client error for url 'http://<redacted>/v1'"
            assert _run({"event": error})["event"] == expected
            assert json.loads(_redact_record(json.dumps(error).encode())) == expected
        for key in ("api_key", "client.api_key", "x-auth-token", "OPENAI_API_KEY"):
            quoted = f'url=http://u:p@host,"{key}":"front@remaining123"'
            assert _redact_record(_run({"event": quoted})["event"].encode()) == (
                f'url=http://<redacted>@host,"{key}":"<redacted>"'
            )
        for key in ("cookie", "set-cookie"):
            line = f"url=http://u:p@host,{key}=session=front@remaining123"
            assert _redact_record(_run({"event": line})["event"].encode()) == (
                f"url=http://<redacted>@host,{key}=<redacted>"
            )
        for key in ("api_key", "token", "X-Amz-Signature"):
            plain = f"https://gateway/proxy?target=http://host&{key}=front@remaining123"
            assert _redact_record(_run({"event": plain})["event"].encode()) == plain.replace(
                "front@remaining123", "<redacted>"
            )
            line = f"https://gateway/proxy?target=http://u:p@host&{key}=front@remaining123"
            expected = f"https://gateway/proxy?target=http://<redacted>@host&{key}=<redacted>"
            assert _redact_record(line.encode()) == expected
            filtered = _run({"event": line})
            assert json.loads(_redact_record(json.dumps(filtered).encode()))["event"] == expected
        for sep in (",", ";", "|", ",model=demo,"):
            bare = f"url=http://user:password@host{sep}api_key=front@remaining123"
            masked = f"url=http://<redacted>@host{sep}api_key=<redacted>"
            assert _redact_record(bare.encode()) == masked
            assert _redact_record(_run({"event": bare})["event"].encode()) == masked
            failed = f"Failed for 'http://user:password@host'{sep}api_key='front@remaining123'"
            record = _redact_record(json.dumps(_run({"event": failed})).encode())
            assert (
                json.loads(record)["event"]
                == f"Failed for 'http://<redacted>@host'{sep}api_key='<redacted>'"
            )
        for address in ("'http://host'", "URL('http://host:8000')", "'http://user:s3\"cret@host'"):
            line = f"Client(url={address},api_key='front@remaining123')"
            filtered = _run({"event": line})["event"]
            assert 's3"cret' not in filtered
            assert _redact_record(filtered.encode()).endswith(",api_key='<redacted>')")
        for value, expected in (
            ("http://host:8000", "http://host:8000"),
            ("GET http://host:8000", "GET http://host:8000"),
            ('Model "demo" at http://host:8000', 'Model "demo" at http://host:8000'),
            ("Failed for 'http://u:p@host'", "Failed for 'http://<redacted>@host'"),
            (["http://host", None], ["http://host", None]),
            ("http://alice',role=admin:s3cret42@127.0.0.1", "http://<redacted>@127.0.0.1"),
        ):
            line = json.dumps(
                {"urls": value, "api_key": "front@remaining123"}, separators = (",", ":")
            )
            nested = json.dumps(_run({"event": line}))
            record = _redact_record(_run({"event": nested})["event"].encode())
            assert json.loads(json.loads(record)["event"]) == {
                "urls": expected,
                "api_key": "<redacted>",
            }

    def test_url_credential_scan_stays_linear_on_long_unbroken_text(self):
        import json
        import time

        start = time.perf_counter()
        text = "http://user:pass@host" + ")" * 10000 + "@tail " + "a." * 50000
        out = _run({"event": text + " s3://key:secret@bucket/k"})
        assert time.perf_counter() - start < 1.0
        assert out["event"].endswith(" s3://<redacted>@bucket/k")
        message = json.dumps({"event": 'http://u:p"q@host/x ' * 4000})
        start = time.perf_counter()
        assert _run({"event": message})["event"].count("<redacted>") == 4000
        assert time.perf_counter() - start < 1.0
