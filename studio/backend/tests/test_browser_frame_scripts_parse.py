# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Each inline script of the browser panel parses as served: pieces that parse alone can clash (`const` / `let route`)."""

import os
import re
import shutil
import subprocess

import pytest

import routes.browser as browser_mod
import routes.inference as inference_mod

_SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.S | re.I)


def _node():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is not on PATH; this check must not skip in CI")
        pytest.skip("node is not installed")
    return node


def _served_pages():
    return {
        "browser frame": browser_mod._FRAME_HTML,
        "browser print": browser_mod._PRINT_HTML,
        "artifact preview frame": inference_mod._artifact_preview_frame_html(),
    }


def _inline_scripts(html):
    scripts = []
    for match in _SCRIPT.finditer(html):
        attrs = match.group("attrs")
        if "src=" in attrs:
            continue
        assert "module" not in attrs, "a module script would need --input-type=module"
        scripts.append(match.group("body"))
    return scripts


def _parse_error(node, source, tmp_path, name):
    path = tmp_path / f"{re.sub(r'[^a-z0-9]+', '_', name)}.js"
    path.write_text(source, encoding = "utf-8")
    result = subprocess.run(
        [node, "--check", str(path)], capture_output = True, text = True, timeout = 60
    )
    return None if result.returncode == 0 else result.stderr.strip()


@pytest.mark.parametrize("page", sorted(_served_pages()))
def test_every_inline_script_parses_as_served(page, tmp_path):
    node = _node()
    scripts = _inline_scripts(_served_pages()[page])
    assert scripts, f"{page}: no inline script found, so the pattern no longer matches the template"
    for i, source in enumerate(scripts):
        error = _parse_error(node, source, tmp_path, f"{page} {i}")
        assert error is None, f"{page} script {i} does not parse:\n{error}"


def test_the_frame_check_catches_a_name_two_pasted_pieces_both_declare(tmp_path):
    node = _node()
    frame = browser_mod._FRAME_HTML
    assert "let route = 0;" in frame
    network = browser_mod.BROWSER_NETWORK_JS.strip()
    assert network in frame
    broken = frame.replace(network, network + "\nconst route = () => {};", 1)
    errors = [
        _parse_error(node, s, tmp_path, f"broken {i}")
        for i, s in enumerate(_inline_scripts(broken))
    ]
    assert any(e and "route" in e for e in errors), errors


def test_a_url_vue_router_builds_from_location_maps_to_the_pages_site():
    frame = browser_mod._FRAME_HTML
    to_page = frame[frame.index("const toPage = ") : frame.index("// Routers resolve paths")]
    script = (
        """
const cfg = { url: "https://example.com/" }, shellOrigin = null, pageUrl = "https://example.com/news?p=2";
%s
const urls = ["about:///", "about:///doc/1?a=b#c", "about:////other.example/x", "about:blank", "https://other.example/x"];
console.log(urls.map((url) => toPage(new URL(url))).join("\\n"));
"""
        % to_page
    )
    result = subprocess.run([_node(), "-e", script], capture_output = True, text = True, timeout = 60)
    assert result.stdout.split() == [
        "https://example.com/",
        "https://example.com/doc/1?a=b#c",
        "https://example.com//other.example/x",
        "about:blank",
        "https://other.example/x",
    ], result.stderr


def test_the_base_returns_when_a_page_empties_the_document():
    # React 18 replaces <html> when it can't hydrate a page; React 19 empties <head> (checked in Chrome).
    frame = browser_mod._FRAME_HTML
    keep_base = frame[frame.index("const shellBase = ") : frame.index("let scrollTimer = ")]
    script = (
        """
let changed, watched = [];
class MutationObserver { constructor(callback) { changed = callback; } observe(node) { watched.push(node); } }
const element = () => ({ children: [], prepend(node) { this.children.unshift(node); } });
const base = { get isConnected() { return document.head?.children.includes(base) ?? false; } };
const document = { querySelector: () => base, documentElement: element(), head: element() };
document.head.prepend(base);
%s
changed();
const untouched = document.head.children.length === 1;
document.head.children = ["title"];
changed();
const emptied = document.head.children[0] === base;
document.documentElement = document.head = null;
changed();
document.documentElement = element();
document.head = element();
changed();
const replaced = document.head.children[0] === base;
console.log(untouched, emptied, replaced, watched.includes(document.head));
"""
        % keep_base
    )
    result = subprocess.run([_node(), "-e", script], capture_output = True, text = True, timeout = 60)
    assert result.stdout.split() == ["true"] * 4, result.stderr
