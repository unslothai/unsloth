# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exercise the built Studio composer with deterministic chat and tool events.

Run npm run build in studio/frontend, then run this script with Python Playwright.
PW_BROWSER selects chromium, firefox, or webkit. PW_CHANNEL can select Chrome.
"""

from __future__ import annotations

import functools
import json
import os
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

FRONTEND = Path(__file__).resolve().parents[2] / "studio" / "frontend"
MODEL = "unsloth/Qwen3-8B-GGUF"
TEST_TOKEN = "composer-tool-status-fixture"
DONE = "[DONE]"
HISTORY = "\n\n".join(
    f"History line {index:02}: Earlier results compare training loss across available checkpoints."
    for index in range(1, 61)
)


class ToolRun:
    def __init__(self, body = None):
        self.body = body or {}
        self.frames = Queue()

    def send(self, *frames):
        self.frames.put(frames)

    def status(self, content):
        self.send({"type": "tool_status", "content": content})

    def reply(
        self,
        text,
        *,
        finish_reason = None,
    ):
        self.send(
            {
                "id": "status-fixture",
                "object": "chat.completion.chunk",
                "model": MODEL,
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}
                ],
            }
        )

    def finish(self, text):
        self.reply(text, finish_reason = "stop")
        self.send(DONE)
        self.frames.put(None)


class FixtureServer(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self):
        self.runs = Queue()
        self.approvals = Queue()
        self.cancellations = Queue()
        self.threads = {}
        self.open_runs = []
        self.sandbox_checked = threading.Event()
        super().__init__(("127.0.0.1", 0), functools.partial(Handler, directory = FRONTEND / "dist"))


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def json_response(
        self,
        body,
        status = 200,
    ):
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith(("/api/", "/v1/")):
            return self.api(path)
        if "." not in path.rsplit("/", 1)[-1]:
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        self.api(urlsplit(self.path).path)

    do_PATCH = do_POST
    do_PUT = do_POST

    def api(self, path):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if path == "/api/health":
            return self.json_response({"status": "ok"})
        if path == "/api/auth/status":
            return self.json_response(
                {
                    "initialized": True,
                    "requires_password_change": False,
                    "login_mode": "single",
                    "full_access": True,
                }
            )
        if path in ("/api/auth/login", "/api/auth/refresh"):
            return self.json_response(
                {
                    "access_token": TEST_TOKEN,
                    "refresh_token": TEST_TOKEN,
                    "account_id": "owner",
                    "must_change_password": False,
                }
            )
        if path == "/api/inference/status":
            return self.json_response(
                {
                    "active_model": MODEL,
                    "model_identifier": MODEL,
                    "loaded": [MODEL],
                    "is_gguf": True,
                    "gguf_variant": "Q4_K_M",
                    "context_length": 4096,
                    "supports_tools": True,
                }
            )
        if path == "/v1/models":
            return self.json_response({"data": [{"id": MODEL, "object": "model"}]})
        if path == "/v1/chat/completions":
            if not body.get("stream"):
                return self.json_response({"choices": [{"message": {"content": "Status fixture"}}]})
            run = ToolRun(body)
            self.server.open_runs.append(run)
            self.server.runs.put(run)
            return self.stream(run)
        if path == "/api/sandbox/capability":
            self.server.sandbox_checked.wait(60)
            return self.json_response(
                {
                    "platform": "win32",
                    "python_os_isolated": True,
                    "terminal_os_isolated": True,
                    "backend": "mxc-processcontainer",
                    "reason": "",
                }
            )
        if path == "/api/inference/tool-confirm":
            self.server.approvals.put(body)
            return self.json_response({"resolved": True})
        if path == "/api/inference/cancel":
            self.server.cancellations.put(body)
            return self.json_response({})
        if path == "/api/chat/threads":
            if self.command == "POST":
                self.server.threads[body["id"]] = body
                return self.json_response(body)
            return self.json_response(
                {"threads": list(self.server.threads.values()), "has_more": False}
            )
        if path == "/api/chat/sidebar/rows":
            return self.json_response({"threads": [], "rows": [], "has_more": False})
        if path == "/api/chat/projects":
            return self.json_response({"projects": []})
        if path == "/api/chat/settings":
            return self.json_response({"settings": {}})
        thread = re.fullmatch(r"/api/chat/threads/([^/]+)(/messages(?:/[^/]+)?)?", path)
        if thread:
            thread_id, messages = thread.groups()
            if messages:
                return self.json_response({"messages": [], "has_more": False})
            current = self.server.threads.get(thread_id)
            if current is not None:
                current.update(body)
                return self.json_response(current)
        if path == "/api/models/list":
            return self.json_response({"models": [], "default_models": []})
        return self.json_response({"detail": "Unimplemented fixture route"}, 404)

    def stream(self, run):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while (frames := run.frames.get(timeout = 60)) is not None:
                payloads = [value if value == DONE else json.dumps(value) for value in frames]
                self.wfile.write("".join(f"data: {payload}\n\n" for payload in payloads).encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, Empty):
            pass


def composer(page):
    return page.get_by_role("textbox", name = "Message input").first


def open_chat(page, server):
    page.goto(f"http://127.0.0.1:{server.server_port}/chat", wait_until = "domcontentloaded")
    password = page.get_by_label("Password", exact = True)
    expect(composer(page).or_(password).first).to_be_visible(timeout = 15_000)
    if password.is_visible():
        password.fill("fixture-password")
        page.get_by_role("button", name = "Login", exact = True).click()
    expect(composer(page)).to_be_editable(timeout = 15_000)


def start(page, server, prompt):
    expect(page.get_by_role("button", name = "Stop generating", exact = True)).to_have_count(0)
    composer(page).fill(prompt)
    composer(page).press("Enter")
    try:
        return server.runs.get(timeout = 15)
    except Empty as error:
        raise AssertionError(
            f"Studio did not send {prompt!r}\n{page.locator('body').inner_text()[-1400:]}"
        ) from error


def status_row(page):
    return page.get_by_test_id("composer-tool-status")


def inactive(page):
    expect(status_row(page)).to_have_count(0)
    expect(page.locator(".aui-thread-viewport[data-tool-status-overlay]")).to_have_count(0)


def geometry(page):
    return status_row(page).evaluate("""(row) => {
      const children = row.firstElementChild;
      const shell = row.parentElement.querySelector(':scope > .unsloth-composer-surface');
      const queue = row.parentElement.querySelector(':scope > [data-queue-frame]');
      const queueBounds = queue?.getBoundingClientRect();
      const handle = queue?.querySelector('[data-queue-item-id] button[aria-describedby] svg');
      const icon = children.querySelector('svg');
      const rtl = getComputedStyle(row).direction === 'rtl';
      const start = (svg) => svg.getBoundingClientRect()[rtl ? 'right' : 'left'];
      const viewport = document.querySelector('.aui-thread-viewport');
      const status = row.getBoundingClientRect();
      const input = shell.getBoundingClientRect();
      const [label, timer] = children.querySelectorAll('span');
      return {
        above: status.bottom <= input.top,
        aboveQueue: queueBounds ? status.bottom <= queueBounds.top : null,
        queueGap: queueBounds ? input.top - queueBounds.bottom : null,
        clips: label.scrollWidth > label.clientWidth,
        singleLine: label.getBoundingClientRect().height <= parseFloat(getComputedStyle(label).lineHeight) + 1,
        timerFits: timer.getBoundingClientRect().left >= input.left && timer.getBoundingClientRect().right <= input.right,
        iconWidth: icon.getBoundingClientRect().width,
        queueIconOffset: handle ? start(icon) - start(handle) : null,
        clip: parseFloat(viewport.style.getPropertyValue('--thread-tool-status-clip')),
        expectedClip: viewport.getBoundingClientRect().bottom - status.top,
        mask: getComputedStyle(viewport).maskImage,
      };
    }""")


def show(
    page,
    run,
    raw,
    label,
    glyph = None,
):
    run.status(raw)
    row = status_row(page)
    expect(row.get_by_text(label, exact = True)).to_be_visible()
    expect(row.get_by_text(label, exact = True)).to_have_attribute("title", raw)
    expect(page.locator(".aui-thread-viewport[data-tool-status-overlay]")).to_have_count(1)
    if glyph:
        expect(row.locator(glyph)).to_have_count(1)


def sandbox_check(page, server):
    """The first check of a slow PC holds the reply back: the chat says so until it ends."""
    checking = "Checking the sandbox on this computer…"
    run = start(page, server, "Is the sandbox ready?")
    assert "terminal" in (run.body.get("enabled_tools") or []), run.body
    expect(status_row(page).get_by_text(checking, exact = True)).to_be_visible()
    show(page, run, "Running Python: print(42)", "Running Python")
    server.sandbox_checked.set()
    page.wait_for_timeout(350)
    expect(status_row(page).get_by_text("Running Python", exact = True)).to_be_visible()
    run.finish("The first check is over.")
    expect(page.get_by_text("The first check is over.", exact = True)).to_be_visible()
    inactive(page)

    server.sandbox_checked.clear()
    page.reload(wait_until = "domcontentloaded")
    expect(composer(page)).to_be_editable(timeout = 15_000)
    run = start(page, server, "Is it ready after a restart?")
    expect(status_row(page).get_by_text(checking, exact = True)).to_be_visible()
    server.sandbox_checked.set()
    inactive(page)
    run.finish("It is ready.")
    expect(page.get_by_text("It is ready.", exact = True)).to_be_visible()
    inactive(page)
    print("PASS a slow sandbox check is named, and never over a tool's own status", flush = True)


def layout_and_labels(page, server):
    inactive(page)
    first = start(page, server, "Summarize previous model evaluations.")
    first.finish(HISTORY)
    expect(page.get_by_text("History line 60", exact = False).first).to_be_visible()
    inactive(page)

    run = start(page, server, "Try the tools in this conversation.")
    page.evaluate("""() => {
      window.statusFlashed = false;
      new MutationObserver(() => {
        if (document.querySelector('[data-slot="composer-tool-status"]')) window.statusFlashed = true;
      }).observe(document.querySelector('.aui-thread-composer-dock'), { childList: true, subtree: true });
    }""")
    run.send(
        {"type": "tool_status", "content": "Calling: fast_lookup"},
        {"type": "tool_status", "content": ""},
    )
    page.wait_for_timeout(350)  # The negative assertion spans the 300 ms debounce.
    inactive(page)
    assert not page.evaluate("window.statusFlashed")

    globe = 'svg circle[cx="12"][cy="12"][r="10"]'
    wrench = 'svg path[d^="M21.764 7.035"]'
    terminal = 'svg path[d="M11.5 12.5H15.5"]'
    for raw, label, glyph in [
        ("Searching: cabin reviews", "Searching: cabin reviews", globe),
        ("Running a script on the page", "Running a script on the page", globe),
        ("Running Python: report_path = data_path", "Running Python", terminal),
        ("Running: python summarize.py", "Running command", terminal),
        ("Editing: report.py", "Editing: report.py", terminal),
        (
            "Generating image: cabin beside a lake",
            "Generating image",
            'svg circle[cx="7.5"][cy="7.5"][r="1.5"]',
        ),
        (
            "Calling: Unsloth · generate_image",
            "Generating image",
            'svg circle[cx="7.5"][cy="7.5"][r="1.5"]',
        ),
        (
            "Generating video: sunrise at the lake",
            "Generating video",
            'svg path[d^="M3.5 10.5H17.9118"]',
        ),
        ("Looking at the screen", "Looking at the screen", 'svg path[d^="M9.80282 4.62973"]'),
        ("Searching documents: report", "Searching documents: report", wrench),
        ("Calling: Weather · get_forecast", "Get forecast", wrench),
        ("Calling: read_skill", "Read skill", wrench),
        ("Calling: update_memory", "Update memory", wrench),
        ("Calling: render_html", "Render html", wrench),
        ("Typing: Example browser text", "Typing", wrench),
        ("An unknown tool status", "An unknown tool status", wrench),
        (
            "Nudging tool calls",
            "Nudging tool calls",
            'svg[role="status"][aria-label="Nudging tool calls"]',
        ),
    ]:
        show(page, run, raw, label, glyph)
    expect(status_row(page)).to_contain_text(re.compile(r"[1-9]s$"))
    run.status("")
    inactive(page)
    page.evaluate("window.statusFlashed = false")
    run.status("Calling: fast_lookup")
    page.wait_for_timeout(120)
    run.status("")
    page.wait_for_timeout(350)
    inactive(page)
    assert not page.evaluate(
        "window.statusFlashed"
    ), "A short second tool flashed after the first status cleared"
    show(page, run, "Searching: cabin reviews", "Searching: cabin reviews", globe)

    latest = "The model is still collecting the remaining measurements."
    run.reply(f"{latest}\n\n")
    expect(page.get_by_text(latest, exact = True)).to_be_visible()
    page.wait_for_function(
        """(latest) => {
          const row = document.querySelector('[data-slot="composer-tool-status"]');
          const viewport = document.querySelector('.aui-thread-viewport');
          const paragraph = [...viewport.querySelectorAll('p')].find(p => p.textContent === latest);
          return paragraph && paragraph.getBoundingClientRect().bottom <= row.getBoundingClientRect().top - 11;
        }""",
        arg = latest,
    )

    page.mouse.move(700, 380)
    page.mouse.wheel(0, -1050)
    page.wait_for_timeout(220)
    aligned = status_row(page).evaluate("""(row) => {
      const viewport = document.querySelector('.aui-thread-viewport');
      const label = row.querySelector('span').getBoundingClientRect();
      const paragraph = [...viewport.querySelectorAll('p')].find(p => p.textContent.startsWith('History line 34:'));
      viewport.scrollTo({
        top: viewport.scrollTop + paragraph.getBoundingClientRect().top - label.top,
        behavior: 'instant',
      });
      return Math.abs(paragraph.getBoundingClientRect().top - label.top) <= 2;
    }""")
    assert aligned
    facts = geometry(page)
    assert facts["above"] and facts["mask"] != "none", facts
    assert abs(facts["clip"] - facts["expectedClip"]) <= 1, facts
    for theme in ("macos", "wallpaper"):
        active_mask, idle_mask = page.locator(".aui-thread-viewport").first.evaluate(
            """(viewport, theme) => {
          const root = theme === 'macos' ? document.documentElement :
            viewport.closest('[data-chat-content-root], [data-wallpaper-workspace]');
          const name = theme === 'macos' ? 'data-glass' : 'data-wallpaper-ready';
          const old = root.getAttribute(name);
          root.setAttribute(name, theme === 'macos' ? 'macos' : '');
          const active = getComputedStyle(viewport).maskImage;
          viewport.removeAttribute('data-tool-status-overlay');
          const idle = getComputedStyle(viewport).maskImage;
          viewport.setAttribute('data-tool-status-overlay', '');
          if (old === null) root.removeAttribute(name);
          else root.setAttribute(name, old);
          return [active, idle];
        }""",
            theme,
        )
        assert active_mask != idle_mask, (theme, active_mask, idle_mask)

    # Resize while the tool is active, not before.
    long_status = "Searching: " + "training-results-" * 20
    show(page, run, long_status, long_status, globe)
    for width, height in [(930, 640), (390, 740), (320, 520), (1280, 800)]:
        page.set_viewport_size({"width": width, "height": height})
        expect(status_row(page)).to_be_visible()
        page.wait_for_function("""() => {
          const row = document.querySelector('[data-slot="composer-tool-status"]');
          const viewport = document.querySelector('.aui-thread-viewport');
          const measured = Number.parseFloat(viewport.style.getPropertyValue('--thread-tool-status-clip'));
          return Math.abs(measured - (viewport.getBoundingClientRect().bottom - row.getBoundingClientRect().top)) <= 1;
        }""")
        facts = geometry(page)
        assert facts["above"] and facts["singleLine"] and facts["timerFits"], facts
        assert facts["iconWidth"] >= 12, facts
        if width <= 390:
            assert facts["clips"], facts
    page.evaluate("document.documentElement.dir = 'rtl'")
    facts = geometry(page)
    assert facts["above"] and facts["singleLine"] and facts["timerFits"], facts
    page.evaluate("document.documentElement.removeAttribute('dir')")
    run.finish("Finished the tool checks.")
    expect(page.get_by_text("Finished the tool checks.", exact = True)).to_be_visible()
    inactive(page)
    print(
        "PASS idle, plain reply, debounce, tool families, scrolling, theme masks, resize, and completion",
        flush = True,
    )


def approval_and_stop(page, server):
    for decision in ("Allow", "Deny"):
        run = start(
            page, server, f"Ask for permission to run Python for the {decision.lower()} test."
        )
        raw = "Waiting for approval: Python"
        identity = {"tool_name": "python", "tool_call_id": f"python-{decision}"}
        run.send(
            {"type": "tool_status", "content": raw},
            {
                "type": "tool_start",
                "arguments": {"code": "print(42)"},
                "awaiting_confirmation": True,
                "approval_id": f"approval-{decision}",
                **identity,
            },
        )
        expect(status_row(page).get_by_text(raw, exact = True)).to_be_visible()
        button = page.get_by_role("button", name = decision, exact = True)
        expect(button).to_be_visible()
        button.click()
        assert server.approvals.get(timeout = 10)["decision"] == decision.lower()
        if decision == "Allow":
            show(page, run, "Running Python: print(42)", "Running Python")
        run.send(
            {"type": "tool_end", "result": "42" if decision == "Allow" else "Denied", **identity}
        )
        response = f"{decision} test finished."
        run.finish(response)
        expect(page.get_by_text(response, exact = True)).to_be_visible()
        inactive(page)

    run = start(page, server, "Keep a tool running until I stop it.")
    show(page, run, "Running: summarize", "Running command")
    page.get_by_role("button", name = "Stop generating", exact = True).click()
    server.cancellations.get(timeout = 10)
    run.frames.put(None)
    inactive(page)

    run = start(page, server, "Simulate a dropped stream.")
    show(page, run, "Calling: Weather · get_forecast", "Get forecast")
    run.frames.put(None)  # An EOF without a terminal frame.
    inactive(page)

    run = start(page, server, "Simulate an error frame during a tool call.")
    show(page, run, "Calling: Weather · get_forecast", "Get forecast")
    run.send({"error": {"message": "A simulated tool stream error."}})
    run.frames.put(None)
    expect(page.get_by_text("A simulated tool stream error.", exact = False).first).to_be_visible()
    inactive(page)
    print("PASS allow, deny, stopping, and stream error/interruption cleanup", flush = True)


def chat_switch(page, server):
    run = start(page, server, "Keep the first chat's tool running.")
    show(page, run, "Calling: Weather · get_forecast", "Get forecast")
    page.get_by_role("button", name = "New chat", exact = True).first.click()
    inactive(page)
    second = start(page, server, "Run a different tool in the new chat.")
    show(page, second, "Generating video: sunrise at the lake", "Generating video")
    run.finish("Background tool finished.")
    expect(status_row(page).get_by_text("Generating video", exact = True)).to_be_visible()
    second.finish("The second chat finished.")
    expect(page.get_by_text("The second chat finished.", exact = True)).to_be_visible()
    inactive(page)
    print("PASS concurrent chats keep separate status and mask lifecycles", flush = True)


def draft_and_queue(page, server):
    run = start(page, server, "Keep this tool active while I write the next message.")
    show(page, run, "Running Python: summarize_training()", "Running Python")
    original = geometry(page)
    composer(page).fill(
        "Review the results.\nCheck for outliers.\nPlot the loss.\nGive the final metric."
    )
    page.wait_for_function(
        """(originalClip) => {
          const row = document.querySelector('[data-slot="composer-tool-status"]');
          const viewport = document.querySelector('.aui-thread-viewport');
          const measured = Number.parseFloat(viewport.style.getPropertyValue('--thread-tool-status-clip'));
          const expected = viewport.getBoundingClientRect().bottom - row.getBoundingClientRect().top;
          return measured >= originalClip + 12 && Math.abs(measured - expected) <= 1;
        }""",
        arg = original["clip"],
    )
    show(page, run, "Opening: duckduckgo.com", "Opening: duckduckgo.com")
    queued_prompt = "Review the final metric when the current tool finishes."
    composer(page).fill(queued_prompt)
    page.get_by_role("button", name = "Queue message", exact = True).click()
    expect(page.get_by_text(queued_prompt, exact = True)).to_be_visible()
    expect(status_row(page).get_by_text("Opening: duckduckgo.com", exact = True)).to_be_visible()
    facts = geometry(page)
    assert facts["above"] and facts["aboveQueue"] and facts["mask"] != "none", facts
    assert facts["queueGap"] <= 1, facts
    assert abs(facts["clip"] - facts["expectedClip"]) <= 1, facts
    assert abs(facts["queueIconOffset"]) <= 0.5, facts
    old_viewport = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 740})
    page.evaluate("document.documentElement.dir = 'rtl'")
    facts = geometry(page)
    assert abs(facts["queueIconOffset"]) <= 0.5, facts
    page.evaluate("document.documentElement.removeAttribute('dir')")
    page.set_viewport_size(old_viewport)
    run.finish("The current tool finished.")
    next_run = server.runs.get(timeout = 15)
    inactive(page)
    show(page, next_run, "Searching: final metric", "Searching: final metric")
    next_run.finish("The queued response finished.")
    expect(page.get_by_text("The queued response finished.", exact = True)).to_be_visible()
    inactive(page)
    print("PASS typing a multi-line draft and queuing a follow-up during a tool call", flush = True)


def main():
    if not (FRONTEND / "dist" / "index.html").is_file():
        raise SystemExit("Build the Studio frontend with npm run build first.")
    with FixtureServer() as server:
        threading.Thread(target = server.serve_forever, daemon = True).start()
        try:
            with sync_playwright() as playwright:
                engine = getattr(playwright, os.environ.get("PW_BROWSER", "chromium"))
                options = (
                    {"channel": os.environ["PW_CHANNEL"]} if "PW_CHANNEL" in os.environ else {}
                )
                browser = engine.launch(timeout = 15_000, **options)
                context = browser.new_context(
                    viewport = {"width": 1280, "height": 800}, reduced_motion = "reduce"
                )
                page = context.new_page()
                page.set_default_timeout(7000)
                open_chat(page, server)
                sandbox_check(page, server)
                page.get_by_role("button", name = "New chat", exact = True).first.click()
                layout_and_labels(page, server)
                draft_and_queue(page, server)
                approval_and_stop(page, server)
                chat_switch(page, server)
        finally:
            server.sandbox_checked.set()
            for run in server.open_runs:
                run.frames.put(None)
            server.shutdown()


if __name__ == "__main__":
    main()
