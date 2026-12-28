# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import time

import pytest

from core.inference import mcp_client, mcp_project_page, mcp_start_help
from models.mcp_servers import McpPasteRequest

README = """# Demo
Install it first: `pip install demo`

```json
{"mcpServers": {"demo": {"command": "docker", "args": ["run", "-i", "demo"]}}}
```

  ```json
  {
    "mcpServers": {
      "demo": {"command": "npx", "args": ["-y", "demo-mcp"], "env": {"DEMO_KEY": "${AWS_SECRET}"}}
    }
  }
  ```

```bash
claude mcp add demo -- npx -y demo-mcp
```
"""


@pytest.fixture(autouse = True)
def everything_is_installed(monkeypatch):
    monkeypatch.setattr(mcp_client, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setattr(mcp_start_help.shutil, "which", lambda *a, **k: "/bin/x")


@pytest.mark.parametrize(
    "text,name",
    [
        ("https://github.com/a/b", "a/b"),
        ("github.com/a/b.git", "a/b"),
        ("https://github.com/a/b/tree/main/src/git#readme", "a/b"),
        ("https://github.com.evil.example/a/b", None),
        ("uvx --from git+https://github.com/a/b x", None),
    ],
)
def test_only_a_github_project_is_looked_up(text, name):
    link = mcp_project_page.project(text)
    assert (link and f"{link.owner}/{link.repository}") == name


def test_a_branch_with_slashes_is_found_and_a_busy_github_is_not_a_missing_project(monkeypatch):
    import httpx

    asked, real = [], httpx.Client

    def answer(request):
        asked.append(request.url.path)
        return httpx.Response(200 if "/feature/x/src/README.md" in asked[-1] else status, text = "hi")

    monkeypatch.setattr(
        httpx, "Client", lambda **k: real(transport = httpx.MockTransport(answer), **k)
    )
    link = mcp_project_page.project("https://github.com/a/b/tree/feature/x/src")
    status = 404
    assert mcp_project_page._readme(link) == "hi" and asked[0] == "/a/b/feature/x/src/README.md"
    link = mcp_project_page.project("https://github.com/a/b/tree/feature/x")
    assert mcp_project_page._readme(link) is None
    assert "/a/b/feature/x/README.md" in asked and "/a/b/feature/README.md" in asked
    status = 429
    assert "HTTP 429" in mcp_project_page.read(link)[1]


def test_the_setup_that_asks_least_of_the_reader_wins(monkeypatch):
    assert "npx" in mcp_project_page.setup_in(README)
    assert "npx" in mcp_project_page.setup_in(README.replace("\n", "\r\n"))
    monkeypatch.setattr(
        mcp_start_help,
        "cannot_start",
        lambda url, env: ("no", None) if "npx" in url else (None, None),
    )
    assert "docker" in mcp_project_page.setup_in(README)


def test_a_line_that_adds_it_elsewhere_is_enough_and_other_code_is_not():
    readme = "```sh\nnpx demo setup\n```\n```sh\nclaude mcp add demo \\\n  -- npx -y demo\n```\n"
    assert mcp_project_page.setup_in(readme).split()[:4] == ["claude", "mcp", "add", "demo"]
    assert mcp_project_page.setup_in("```sh\nnpx demo setup\n```") is None
    assert (
        mcp_project_page.setup_in(
            '```json\n{"mcpServers": {"a": {"url": "http://127.0.0.1:1/mcp"}}}\n```'
        )
        is None
    )


@pytest.mark.parametrize(
    "text",
    [
        "```a\n" * 60_000,
        '```\n{"command": ' + '"\\' * 60_000 + "\n```",
        '```\n{"command": 1}' + " ".join(f"${{A{n}}}" for n in range(20_000)) + "\n```",
        '```\n{"command": "npx", "args": ["a"], "env": {"A": "' + "a" * 120_000 + '"}}\n```',
        '```\n{"command": 1}x' + "\n" * 60_000 + "x\n```",
    ],
    ids = ["fences", "quotes", "names", "value", "lines"],
)
def test_a_hostile_guide_cannot_hang_studio(text):
    started = time.process_time()
    mcp_project_page.setup_in(text)
    assert time.process_time() - started < 3


def test_a_longer_fence_closes_and_a_shorter_one_does_not():
    blocks = list(mcp_project_page._blocks("````md\n```\na\n```\n`````\n~~~\nb\n~~~\nc"))
    assert blocks == ["```\na\n```", "b"]


def test_a_readme_is_never_filled_in_from_this_computer(monkeypatch):
    from routes import mcp_servers as routes_mcp

    monkeypatch.setenv("AWS_SECRET", "private")
    monkeypatch.setattr(routes_mcp.mcp_servers_db, "list_servers", lambda: [])
    monkeypatch.setattr(routes_mcp, "_may_read_this_computer", lambda *a: True)
    asked = []
    monkeypatch.setattr(mcp_project_page, "_readme", lambda link: asked.append(link) or README)

    def parse(**kwargs):
        payload = McpPasteRequest(text = "https://github.com/a/b")
        return routes_mcp.parse_pasted_text(payload, current_subject = "u", **kwargs)

    result = parse()
    assert result.servers[0].missing == ["DEMO_KEY"] and "private" not in result.model_dump_json()
    assert "demo-mcp" in result.text and len(asked) == 1
    parse(via_api_key = True)
    assert len(asked) == 1
