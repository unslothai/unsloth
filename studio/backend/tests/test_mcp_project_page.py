# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
        ("https://github.com/a", None),
        ("https://github.com.evil.example/a/b", None),
        ("https://api.githubcopilot.com/mcp/", None),
        ("uvx --from git+https://github.com/a/b x", None),
    ],
)
def test_only_a_github_project_is_looked_up(text, name):
    link = mcp_project_page.project(text)
    assert (link and f"{link.owner}/{link.repository}") == name


def test_the_setup_that_asks_least_of_the_reader_wins(monkeypatch):
    assert "npx" in mcp_project_page.setup_in(README)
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
    # The text is read again once blanks are typed; the page is not.
    assert "demo-mcp" in result.text and len(asked) == 1
    parse(via_api_key = True)
    assert len(asked) == 1


def test_a_project_without_a_setup_says_where_to_look(monkeypatch):
    monkeypatch.setattr(mcp_project_page, "_readme", lambda link: "# Nothing here")
    text, problem = mcp_project_page.read(mcp_project_page.project("https://github.com/a/b"))
    assert text is None and "The guide for a/b has no MCP setup" in problem
