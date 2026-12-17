# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""End-to-end check of the Claw window against the scripted Studio in claw_fake_studio.py.

Starts that Studio on a free port with a fresh home and a fake Telegram, then drives the window
in Chromium: Telegram setup and pairing, chat from the window, a Telegram message shown live,
approvals answered in the window and on Telegram, a job run and its report, memory editing with
a conflict, files in both directions, a window opened while an approval waits, the browser host,
Stop and Start, and a long conversation with megabytes of tool output. Needs a built frontend:

    cd studio/frontend && npx vite build --outDir /tmp/claw-dist
    python tests/studio/playwright_claw_window.py --frontend /tmp/claw-dist [--shots DIR]

The scripted Studio runs with STUDIO_PYTHON (default: this interpreter), which needs the Studio
backend's dependencies; this script needs Playwright.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "tests" / "studio" / "claw_fake_studio.py"
TOKEN = "123456789:FAKE_token_for_the_claw_window_harness_xx"
PASSWORD = "claw-window-Check-1"


class Studio:
    def __init__(self, frontend: str) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.home = tempfile.mkdtemp(prefix = "claw-window-home-")
        env = {
            **os.environ,
            "UNSLOTH_STUDIO_HOME": self.home,
            "CUDA_VISIBLE_DEVICES": "",
            "LANG": "en_US.UTF-8",
            "LANGUAGE": "en_US",
            "LC_ALL": "en_US.UTF-8",
        }
        python = os.environ.get("STUDIO_PYTHON", sys.executable)
        self.log = open(Path(self.home) / "studio.log", "w")
        self.process = subprocess.Popen(
            [python, str(HARNESS), "--port", str(self.port), "--frontend", frontend],
            env = env,
            stdout = self.log,
            stderr = subprocess.STDOUT,
        )
        self.token = ""
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                if self.http("GET", "/api/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError(f"Studio did not start; see {self.log.name}")

    def http(
        self,
        method: str,
        path: str,
        body = None,
        form = None,
    ):
        data, headers = None, {}
        if form is not None:
            data = urllib.parse.urlencode(form).encode()
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base + path, data, headers, method = method)
        try:
            with urllib.request.urlopen(request, timeout = 30) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            raw = error.read()
            return error.code, json.loads(raw) if raw[:1] in (b"{", b"[") else raw

    def sign_in(self) -> str:
        bootstrap = (Path(self.home) / "auth" / ".bootstrap_password").read_text().strip()
        _, body = self.http(
            "POST", "/api/auth/login", {"username": "unsloth", "password": bootstrap}
        )
        self.token = body["access_token"]
        _, body = self.http(
            "POST",
            "/api/auth/change-password",
            {"current_password": bootstrap, "new_password": PASSWORD},
        )
        self.token = body["access_token"]
        return body.get("refresh_token") or ""

    def script(self, steps: list[dict]) -> None:
        self.http("POST", "/__test__/claw/script", {"steps": steps})

    def telegram(self, **body):
        return self.http("POST", "/__test__/claw/telegram", body)

    def sent(self, after: int = 0) -> list[dict]:
        return self.http("GET", f"/__test__/claw/telegram/sent?after={after}")[1]["sent"]

    def status(self) -> dict:
        return self.http("GET", "/api/claw/status")[1]

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout = 20)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


def _png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A plain one-colour PNG, without an imaging library."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = zlib.compress(row * height)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


def wait_for(
    check,
    what: str,
    timeout: float = 30,
):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.3)
    raise AssertionError(f"timed out waiting for {what}")


def prompts(studio: Studio, after: int) -> list[dict]:
    return [m for m in studio.sent(after) if "inline_keyboard" in str(m.get("reply_markup"))]


def edits(studio: Studio, after: int) -> list[str]:
    return [m.get("text", "") for m in studio.sent(after) if m["method"] == "editMessageText"]


def send(page: Page, text: str) -> None:
    box = page.locator(".aui-composer-input").first
    box.click()
    box.fill(text)
    page.keyboard.press("Enter")


# Each frame from now on: whether a prompt queue shows, and whether `text` is in the conversation
# (as the window's own copy of a send, or as the saved message).
WATCH_FRAMES = """(text) => {
  const frames = [];
  let on = true;
  window.__clawSentAt = null;
  document.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && window.__clawSentAt === null) {
      window.__clawSentAt = performance.now();
    }
  }, { capture: true, once: true });
  const tick = (at) => {
    if (!on) return;
    const rows = document.querySelectorAll("[data-claw-answering], [data-role=user]");
    frames.push({
      at,
      queue: document.querySelector("[data-queue-frame], [data-queue-item-id]") !== null,
      shown: [...rows].some((row) => row.innerText.includes(text)),
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  window.__clawStopFrames = () => { on = false; return { sentAt: window.__clawSentAt, frames }; };
}"""


def queued_row(page: Page, text: str):
    return page.locator("[data-queue-frame] [data-queue-item-id]", has_text = text)


def to_bottom(page: Page) -> None:
    page.evaluate(
        "() => document.querySelectorAll('.aui-thread-viewport')"
        ".forEach((v) => { v.scrollTop = v.scrollHeight; })"
    )


def dismiss_notices(page: Page) -> None:
    """Studio's own update notices can sit over the composer's corner."""
    later = page.get_by_role("button", name = "Later")
    for index in range(later.count()):
        if later.nth(index).is_visible():
            later.nth(index).click()


# Each frame from now on, where things are: every "Working..." and every bubble holding `text`
# (the window's copy or the saved message), the reply (`reply` in an assistant message), the
# queue and its loading row, and the viewport's scroll.
RECORD_FRAMES = """({ text, reply }) => {
  const frames = [];
  let on = true;
  window.__sentAt = null;
  document.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && window.__sentAt === null) window.__sentAt = performance.now();
  }, { capture: true });
  const top = (el) => Math.round(el.getBoundingClientRect().top * 10) / 10;
  const shown = (el) => el.getClientRects().length > 0;
  const tick = (at) => {
    if (!on) return;
    const viewport = document.querySelector(".aui-thread-viewport");
    const replyRoot = [...document.querySelectorAll(".aui-assistant-message-root")]
      .find((el) => el.innerText.includes(reply));
    const queue = document.querySelector("[data-queue-frame]");
    frames.push({
      at,
      working: [...document.querySelectorAll(".generating-glint")].filter(shown).map(top),
      bubbles: [...document.querySelectorAll(".aui-user-message-content")]
        .filter((el) => shown(el) && el.innerText.trim() === text).map(top),
      reply: replyRoot ? top(replyRoot) : null,
      replyBottom: replyRoot ? Math.round(replyRoot.getBoundingClientRect().bottom) : null,
      queueTop: queue ? top(queue) : null,
      queueHeight: queue ? Math.round(queue.getBoundingClientRect().height) : 0,
      loadingRow: [...document.querySelectorAll("[role=status]")]
        .some((el) => shown(el) && el.textContent.includes("Loading queued prompts")),
      scrollHeight: viewport ? viewport.scrollHeight : 0,
    });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  window.__stopFrames = () => { on = false; return { sentAt: window.__sentAt, frames }; };
}"""


def check_pending_turn(page: Page, studio: Studio, label: str, shot) -> None:
    """Send a message and follow every frame to the end of the reply: the message and "Working..."
    show at once and stay put until the first token, never leave the page for a frame, and the
    page only moves to follow the growing reply (up, as Chat does)."""
    # The first streamed word is the reply's mark: no earlier message holds it.
    first = f"Quokka{label.replace('-', '')}"
    studio.script(
        [{"sleep": 2}, {"text": first + " arrives first and more words follow " + "more " * 40}]
    )
    to_bottom(page)
    page.mouse.move(1, 1)
    text = f"Hi {label}"
    page.evaluate(RECORD_FRAMES, {"text": text, "reply": first})
    send(page, text)
    page.wait_for_timeout(900)
    shot(f"pending-turn-{label}")
    page.locator(".aui-assistant-message-root", has_text = first).get_by_text(
        "more more more"
    ).wait_for(timeout = 30_000)
    page.wait_for_timeout(1500)
    data = page.evaluate("window.__stopFrames()")
    frames = [frame for frame in data["frames"] if frame["at"] >= data["sentAt"]]
    assert len(frames) > 60, f"{label}: too few frames watched: {len(frames)}"
    first_bubble = next(i for i, frame in enumerate(frames) if frame["bubbles"])
    first_working = next(i for i, frame in enumerate(frames) if frame["working"])
    token = next(i for i, frame in enumerate(frames) if frame["reply"] is not None)
    assert first_bubble <= 2 and first_working <= 2, (label, first_bubble, first_working)
    for frame in frames[first_bubble:]:
        assert len(frame["bubbles"]) == 1, f"{label}: {len(frame['bubbles'])} copies of the message"
    for frame in frames[first_working:token]:
        assert len(frame["working"]) == 1, f"{label}: Working... left for a frame before the reply"
    for frame in frames[first_working:]:
        assert frame["working"] or frame["reply"] is not None, f"{label}: a frame with neither"
    bubbles = [frame["bubbles"][0] for frame in frames[first_bubble : token + 1]]
    working = [frame["working"][0] for frame in frames[first_working:token]]
    assert (
        max(bubbles) - min(bubbles) <= 1
    ), f"{label}: the message moved before the reply: {bubbles}"
    assert max(working) - min(working) <= 1, f"{label}: Working... moved: {sorted(set(working))}"
    follows_growth(frames[token:], "bubbles", label)


def follows_growth(frames: list[dict], key: str, label: str) -> None:
    """Between these frames the conversation never moves down, and moves up no more than the
    reply grew (following its new lines, as Chat does)."""

    def position(frame):
        value = frame[key]
        return value[0] if isinstance(value, list) else value

    for before, after in zip(frames, frames[1:]):
        move = position(after) - position(before)
        assert move <= 1, f"{label}: the conversation moved down {move:.1f}px"
    rise = position(frames[0]) - position(frames[-1])
    growth = (frames[-1]["replyBottom"] - frames[-1]["reply"]) - (
        frames[0]["replyBottom"] - frames[0]["reply"]
    )
    assert rise <= max(0, growth) + 1, f"{label}: moved up {rise:.1f}px, reply grew {growth}px"


def check_queue_steady(page: Page, studio: Studio, label: str, shot) -> None:
    """A prompt queued behind a reply that holds still, then removed: the queue shows at its
    height at once, the conversation makes room for it in one step (up, never more than the
    queue's height), and removing it moves nothing, then or when the reply goes on."""
    first = f"Steady{label.replace('-', '')} reply starts"
    studio.script([{"text": first + " and pauses."}, {"sleep": 7}, {"text": " Steady reply ends."}])
    send(page, f"Hold still {label}")
    page.locator(".aui-assistant-message-root", has_text = first).last.get_by_text(
        "and pauses."
    ).wait_for(timeout = 20_000)
    page.wait_for_timeout(400)
    dismiss_notices(page)
    to_bottom(page)
    page.mouse.move(1, 1)
    page.evaluate(RECORD_FRAMES, {"text": f"Hold still {label}", "reply": first})
    send(page, "Queued then removed")
    row = queued_row(page, "Queued then removed")
    row.wait_for(timeout = 10_000)
    page.wait_for_timeout(1200)
    shot(f"queue-shown-{label}")
    page.mouse.move(1, 1)
    removed_at = page.evaluate("performance.now()")
    row.get_by_role("button", name = re.compile("Remove queued prompt")).click()
    row.wait_for(state = "detached", timeout = 10_000)
    page.wait_for_timeout(600)
    shot(f"queue-removed-{label}")
    page.locator(".aui-assistant-message-root", has_text = first).get_by_text(
        "Steady reply ends."
    ).wait_for(timeout = 20_000)
    page.wait_for_timeout(1000)
    data = page.evaluate("window.__stopFrames()")
    frames = [frame for frame in data["frames"] if frame["at"] >= data["sentAt"]]
    assert not any(frame["loadingRow"] for frame in frames), f"{label}: the queue's loading row"
    tops = [frame["reply"] for frame in frames]
    assert all(value is not None for value in tops), f"{label}: the reply left the page"
    shown = [frame for frame in frames if frame["queueTop"] is not None]
    assert shown, f"{label}: the queue never showed"
    queue_height = max(frame["queueHeight"] for frame in shown)
    before_removal = [frame for frame in frames if frame["at"] < removed_at]
    moves = [
        after["reply"] - before["reply"]
        for before, after in zip(before_removal, before_removal[1:])
        if abs(after["reply"] - before["reply"]) > 1
    ]
    assert len(moves) <= 1 and all(move < 0 for move in moves), f"{label}: queue moves {moves}"
    assert sum(-move for move in moves) <= queue_height, (label, moves, queue_height)
    last = shown[-1]
    assert last["replyBottom"] <= last["queueTop"] + 1, f"{label}: the queue covers the reply"
    after_removal = [frame for frame in frames if frame["at"] >= removed_at]
    still = [frame["reply"] for frame in after_removal if frame["at"] < removed_at + 3_000]
    assert (
        max(still) - min(still) <= 1
    ), f"{label}: removing the queued prompt moved the conversation: {sorted(set(still))}"
    # Nor later, when the reply goes on: no bounce back beyond its own growth.
    follows_growth(after_removal, "reply", label)


def check_settings_link(page: Page, link: str, section: str, label: str, shot) -> None:
    """A status-strip link opens Settings scrolled to its section, below the header, with the
    section's heading highlighted for a moment."""
    page.locator(f"[data-claw-status-link={link}]").click()
    target = page.locator(f"[data-claw-settings-section={section}]")
    target.wait_for(timeout = 20_000)
    page.wait_for_function(
        """(section) => {
          const el = document.querySelector(`[data-claw-settings-section="${section}"]`);
          const header = document.querySelector("[data-claw-header]");
          if (!el || !header) return false;
          const top = el.getBoundingClientRect().top;
          return top >= header.getBoundingClientRect().bottom - 2 && top < innerHeight * 0.6;
        }""",
        arg = section,
        timeout = 10_000,
    )
    assert (
        target.locator("[data-claw-settings-heading].settings-search-hit").count() == 1
    ), f"{label}: the {section} heading is not highlighted"
    shot(f"settings-link-{label}")
    page.locator("[data-claw-settings-heading].settings-search-hit").wait_for(
        state = "detached", timeout = 5_000
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--frontend", required = True, help = "a built Studio frontend")
    parser.add_argument("--shots", default = None, help = "save screenshots here")
    args = parser.parse_args()
    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents = True, exist_ok = True)
    studio = Studio(args.frontend)
    try:
        refresh = studio.sign_in()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            context = browser.new_context(
                viewport = {"width": 1440, "height": 900},
                locale = "en-US",
            )
            page = context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(studio.base + "/login")
            page.evaluate(
                "([t, r]) => { localStorage.setItem('unsloth_auth_token', t);"
                " if (r) localStorage.setItem('unsloth_refresh_token', r); }",
                [studio.token, refresh],
            )

            def shot(name: str) -> None:
                if shots:
                    page.evaluate("() => document.activeElement && document.activeElement.blur()")
                    page.mouse.move(1, 1)
                    page.screenshot(path = str(shots / f"{name}.png"))

            run(studio, page, shot)
            assert not errors, f"page errors: {errors[:5]}"
            browser.close()
        print("Claw window check passed.")
    finally:
        studio.stop()


def run(studio: Studio, page: Page, shot) -> None:
    # Telegram setup and pairing, all from the window.
    assert studio.http("POST", "/api/claw/start", {})[0] == 200
    page.goto(studio.base + "/claw?pane=settings")
    page.locator("[data-claw-token]").fill(TOKEN)
    page.locator("[data-claw-token]").press("Enter")
    page.wait_for_selector("[data-claw-pairing=waiting]", timeout = 20_000)
    code = studio.http("GET", "/api/claw/telegram/pairing")[1]["code"]
    studio.telegram(text = f"/start {code}")
    page.wait_for_selector("[data-claw-pairing=paired]", timeout = 30_000)
    shot("settings-paired")

    # Chat from the window, then a Telegram message shown live with its badge. Nothing runs, so
    # the message goes straight to the conversation: no queue in any frame, and once shown it
    # stays until the reply, as a sent prompt does in Chat.
    page.goto(studio.base + "/claw")
    page.wait_for_selector("[data-claw-stage=chat]")
    studio.script([{"sleep": 1}, {"text": "Hello from the claw."}])
    page.evaluate(WATCH_FRAMES, "Hi!")
    send(page, "Hi!")
    page.get_by_text("Hello from the claw.").wait_for(timeout = 20_000)
    watched = page.evaluate("window.__clawStopFrames()")
    after = [frame for frame in watched["frames"] if frame["at"] >= watched["sentAt"]]
    assert len(after) > 30, f"too few frames watched: {len(after)}"
    assert not any(
        frame["queue"] for frame in watched["frames"]
    ), "a queue showed with nothing running"
    assert after[0]["shown"], "the sent message was not in the conversation in the next frame"
    assert all(
        frame["shown"] for frame in after
    ), "the sent message left the conversation for a frame"
    studio.script([{"text": "391"}])
    mark = len(studio.sent())
    studio.telegram(text = "What is 17 times 23?")
    page.get_by_text("What is 17 times 23?").wait_for(timeout = 20_000)
    page.locator("[data-claw-channel=telegram]").first.wait_for(timeout = 20_000)
    wait_for(
        lambda: any(m.get("text") == "391" for m in studio.sent(mark)), "the reply on Telegram"
    )
    shot("chat")

    # A Telegram message while the window is open: the owner's message, then a pending state,
    # never an error, both when the run starts at once and when it waits for the model.
    page.evaluate(
        """() => {
          window.__clawErrorSeen = false;
          new MutationObserver(() => {
            const text = document.body.innerText;
            if (text.includes("An error occurred")) window.__clawErrorSeen = true;
          }).observe(document.body, { childList: true, subtree: true, characterData: true });
        }"""
    )
    for delay, question in ((0, "Quick one?"), (4, "Slow one?")):
        studio.http("POST", "/__test__/claw/model", {"state": "ready", "turn_delay": delay})
        studio.script([{"sleep": 3}, {"text": f"Answer to {question}"}])
        studio.telegram(text = question)
        page.get_by_text(question, exact = True).wait_for(timeout = 10_000)
        if delay:
            page.locator("[data-claw-preparing]").wait_for(timeout = 5_000)
            shot("telegram-preparing")
        page.get_by_text(f"Answer to {question}").wait_for(timeout = 30_000)
        assert not page.evaluate("window.__clawErrorSeen"), f"an error showed for {question!r}"
    studio.http("POST", "/__test__/claw/model", {"state": "ready", "turn_delay": 0})

    # Messages sent from the window while a reply runs wait in Chat's prompt queue, then are
    # answered together.
    studio.script([{"sleep": 4}, {"text": "Long reply done."}])
    studio.script([{"text": "Both follow-ups answered."}])
    send(page, "Start something long")
    wait_for(lambda: studio.status()["turn"]["active"], "the long window turn")
    send(page, "Then this")
    send(page, "And this")
    queued_row(page, "Then this").wait_for(timeout = 10_000)
    queued_row(page, "And this").wait_for(timeout = 10_000)
    shot("queue-window")
    page.get_by_text("Both follow-ups answered.").wait_for(timeout = 30_000)
    page.locator("[data-queue-frame]").wait_for(state = "detached", timeout = 10_000)

    # A message waiting behind a turn can be withdrawn, whichever channel sent it; on a narrow
    # window too.
    page.set_viewport_size({"width": 390, "height": 844})
    studio.script([{"sleep": 5}, {"text": "Done with the long one."}])
    studio.telegram(text = "Long one")
    wait_for(lambda: studio.status()["turn"]["active"], "the long turn")
    mark = len(studio.sent())
    studio.telegram(text = "Never mind")
    send(page, "Not this either")
    row = queued_row(page, "Never mind")
    row.wait_for(timeout = 10_000)
    assert row.get_by_label("Sent from Telegram").count() == 1, "no Telegram mark on its row"
    queued_row(page, "Not this either").wait_for(timeout = 10_000)
    shot("queue-narrow")
    for text in ("Never mind", "Not this either"):
        queued_row(page, text).get_by_role(
            "button", name = re.compile("Remove queued prompt")
        ).click()
        queued_row(page, text).wait_for(state = "detached", timeout = 10_000)
    page.locator("[data-queue-frame]").wait_for(state = "detached", timeout = 10_000)
    page.get_by_text("Done with the long one.").wait_for(timeout = 20_000)
    time.sleep(2)
    assert not studio.status()["turn"]["active"], "the withdrawn message was answered"
    replies = [m.get("text") for m in studio.sent(mark) if m["method"] == "sendMessage"]
    assert replies == ["Done with the long one."], replies
    page.set_viewport_size({"width": 1440, "height": 900})

    # From Send to the end of the reply nothing leaves the page or moves but to follow the reply,
    # and a prompt queued then removed moves nothing: checked on every frame, wide and narrow.
    dismiss_notices(page)
    for label, size in (("wide", (1440, 900)), ("narrow", (390, 844))):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        wait_for(lambda: not studio.status()["turn"]["active"], "an idle claw")
        check_pending_turn(page, studio, label, shot)
        wait_for(lambda: not studio.status()["turn"]["active"], "an idle claw")
        check_queue_steady(page, studio, label, shot)
    page.set_viewport_size({"width": 1440, "height": 900})

    # Status-strip links open Settings at their section: Telegram and access, wide; access with
    # full access on a phone (where the strip shows only what needs attention).
    check_settings_link(page, "telegram", "telegram", "telegram-wide", shot)
    page.goto(studio.base + "/claw")
    page.wait_for_selector("[data-claw-stage=chat]")
    check_settings_link(page, "approvals", "approvals", "access-wide", shot)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(studio.base + "/claw")
    assert studio.http("PATCH", "/api/claw/settings", {"access": "full"})[0] == 200
    page.locator("[data-claw-status-link=approvals]", has_text = "Full access").wait_for(
        timeout = 10_000
    )
    check_settings_link(page, "approvals", "approvals", "access-narrow", shot)
    assert studio.http("PATCH", "/api/claw/settings", {"access": "sandbox"})[0] == 200
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(studio.base + "/claw")
    page.wait_for_selector("[data-claw-stage=chat]")

    # The header keeps clear of a docked browser panel, wide and narrow.
    header = page.locator("[data-claw-header]")
    header.get_by_role("button", name = "Browser panel (Claw browses here)").click()
    chrome = page.locator(".browser-chrome").first
    for width in (1440, 820):
        page.set_viewport_size({"width": width, "height": 900})
        chrome.wait_for(timeout = 10_000)
        page.wait_for_timeout(500)
        panel = chrome.bounding_box()
        assert panel and panel["x"] < width - 200, f"no docked panel at {width}px"
        for button in header.get_by_role("button").all():
            if not button.is_visible():
                continue
            box = button.bounding_box()
            assert (
                box["x"] + box["width"] <= panel["x"] + 1
            ), f"{button.get_attribute('aria-label')} runs under the browser panel at {width}px"
        shot(f"browser-panel-{width}")
    page.get_by_role("button", name = "Close browser").first.click()
    page.set_viewport_size({"width": 1440, "height": 900})

    # Approvals: allowed in the window (Telegram's prompt is edited), denied on Telegram.
    studio.http("PATCH", "/api/claw/settings", {"approvals": {"mode": "all"}})
    studio.script(
        [
            {"tool": "terminal", "args": {"command": "rm -rf out/old"}, "result": "removed"},
            {"text": "Removed."},
        ]
    )
    mark = len(studio.sent())
    studio.telegram(text = "Clean out/old")
    wait_for(lambda: prompts(studio, mark), "the Telegram approval prompt")
    page.get_by_role("button", name = "Allow", exact = True).first.click(timeout = 20_000)
    edited = wait_for(lambda: edits(studio, mark), "the edited Telegram prompt")
    assert edited[0].startswith("Allowed in Studio"), edited
    page.get_by_text("Removed.").wait_for(timeout = 20_000)
    studio.script(
        [
            {"tool": "terminal", "args": {"command": "git push --force"}, "result": "pushed"},
            {"text": "Not pushed."},
        ]
    )
    mark = len(studio.sent())
    studio.telegram(text = "Force push")
    ask = wait_for(lambda: prompts(studio, mark), "the second approval prompt")[0]
    deny = [b for b in ask["reply_markup"]["inline_keyboard"][0] if "Deny" in b["text"]][0]
    studio.telegram(press = {"message_id": ask["message_id"], "data": deny["callback_data"]})
    page.get_by_text("Not pushed.").wait_for(timeout = 20_000)
    assert page.get_by_role("button", name = "Allow", exact = True).count() == 0
    studio.http("PATCH", "/api/claw/settings", {"approvals": {"mode": "risky"}})

    # A job: added by the claw, run from the Jobs tab, its report in the conversation and on
    # Telegram.
    studio.script(
        [
            {
                "call": "job",
                "args": {
                    "action": "add",
                    "name": "gguf-watch",
                    "schedule": "weekdays 09:00",
                    "goal": "List new GGUF uploads; notify when there are new ones.",
                },
            },
            {"text": "Job added."},
        ]
    )
    send(page, "Watch for new GGUF uploads on weekdays at 9.")
    page.get_by_text("Job added.").wait_for(timeout = 20_000)
    page.goto(studio.base + "/claw?pane=jobs")
    row = page.locator("[data-claw-job=gguf-watch]")
    row.wait_for(timeout = 20_000)
    studio.script([{"job_done": {"notify": True, "message": "2 new GGUF uploads.", "state": "x"}}])
    mark = len(studio.sent())
    row.get_by_role("button", name = "Run now").click()
    wait_for(
        lambda: any("2 new GGUF uploads." in (m.get("text") or "") for m in studio.sent(mark)),
        "the job report on Telegram",
    )
    shot("jobs")
    page.goto(studio.base + "/claw")
    page.locator("[data-claw-delivery]").first.wait_for(timeout = 20_000)

    # Memory: a save, then a conflict with a change made meanwhile.
    page.goto(studio.base + "/claw?pane=memory")
    editor = page.locator("[data-claw-editor]")
    editor.wait_for(timeout = 20_000)
    editor.fill("# User\n\n- Name: Ana\n")
    page.get_by_role("button", name = "Save", exact = True).first.click()
    wait_for(
        lambda: "Ana" in studio.http("GET", "/api/claw/files/USER.md")[1]["text"],
        "the saved memory file",
    )
    editor.fill("# User\n\n- Name: Ana Silva\n")
    current = studio.http("GET", "/api/claw/files/USER.md")[1]
    studio.http(
        "PUT",
        "/api/claw/files/USER.md",
        {"text": current["text"] + "- Pets: a cat\n", "etag": current["etag"]},
    )
    page.get_by_role("button", name = "Save", exact = True).first.click()
    page.wait_for_selector("[data-claw-conflict]", timeout = 10_000)
    shot("memory-conflict")

    # Files both ways.
    image = Path(tempfile.mkdtemp(prefix = "claw-window-file-")) / "sample.png"
    image.write_bytes(_png(320, 200, (225, 29, 72)))
    page.goto(studio.base + "/claw")
    page.wait_for_selector("[data-claw-stage=chat]")
    studio.script(
        [
            {"write": "out/plot.png", "image": [320, 200, "#2563eb"]},
            {"send_file": "out/plot.png", "caption": "The plot"},
            {"text": "Here it is."},
        ]
    )
    with page.expect_file_chooser() as chooser:
        page.get_by_role("button", name = "Add photos & files").first.click()
    chooser.value.set_files(str(image))
    send(page, "Plot this.")
    page.get_by_text("Here it is.").wait_for(timeout = 20_000)
    page.locator("[data-claw-files=sent-by-claw]").first.wait_for(timeout = 20_000)
    page.locator("[data-claw-files=sent-by-owner]").first.wait_for(timeout = 20_000)
    to_bottom(page)
    shot("files")

    # A long conversation: the header's meter shows what the model took in at the last reply
    # (as /context reports it), never an estimate of the whole thread beyond the window.
    long_report = " ".join(f"Line {i} of a very long tool report." for i in range(40_000))
    studio.script(
        [
            {
                "tool": "web_search",
                "args": {"query": "report"},
                "result": long_report,
                "seconds": 0,
            },
            {"text": "Report read."},
        ]
    )
    send(page, "Read the whole report.")
    page.get_by_text("Report read.").wait_for(timeout = 30_000)
    meter = page.locator("[data-claw-context]")
    meter.wait_for(timeout = 20_000)
    status = studio.status()
    used, window = status["context_tokens"], status["model"]["context"]
    assert used <= window, (used, window)
    assert (
        meter.inner_text().strip() == f"{used / 1000:.1f}k / {window / 1000:.1f}k"
    ), meter.inner_text()
    shot("context-meter")

    # A failed turn offers Retry, which answers in place of the failed reply.
    studio.script([{"text": "Starting."}, {"fail": "model_error", "message": "connection closed"}])
    send(page, "Summarize the notes.")
    page.get_by_role("button", name = "Retry").wait_for(timeout = 20_000)
    studio.script([{"text": "The summary, on the second try."}])
    page.get_by_role("button", name = "Retry").click()
    page.get_by_text("The summary, on the second try.").wait_for(timeout = 20_000)
    assert page.get_by_text("Starting.", exact = True).count() == 0, "the failed reply stayed"

    # A window opened while an approval waits shows that turn.
    studio.http("PATCH", "/api/claw/settings", {"approvals": {"mode": "all"}})
    studio.script(
        [
            {"text": "Waiting on you."},
            {"tool": "terminal", "args": {"command": "ls"}, "result": "a"},
        ]
    )
    studio.http("POST", "/api/claw/messages", form = {"client_id": uuid.uuid4().hex, "text": "ls"})
    wait_for(lambda: studio.status()["approvals"], "the approval request")
    page.reload()
    page.get_by_text("Waiting on you.").wait_for(timeout = 20_000)
    key = studio.status()["approvals"][0]["key"]
    studio.http("POST", f"/api/claw/approvals/{key}", {"decision": "deny"})
    wait_for(lambda: not studio.status()["turn"]["active"], "the denied turn to end")
    studio.http("PATCH", "/api/claw/settings", {"approvals": {"mode": "risky"}})

    # The open window hosts the claw's browser.
    wait_for(lambda: studio.status()["browser"]["host_live"], "the browser host")

    # Stop and Start from the header.
    header = page.locator("[data-claw-header]")
    header.get_by_role("button", name = "Stop Claw", exact = True).click()
    wait_for(lambda: not studio.status()["running"], "the claw to stop")
    page.get_by_text("Claw is stopped", exact = True).wait_for(timeout = 10_000)
    shot("stopped")
    header.get_by_role("button", name = "Start Claw", exact = True).click()
    wait_for(lambda: studio.status()["running"], "the claw to start")

    # A configured model nothing serves starts loading when the claw starts: the strip shows it
    # loading, then ready, then (after Studio unloads it) neutral "loads when needed"; the amber
    # "No model loaded" is only for nothing configured and nothing loaded.
    strip = page.locator("[data-claw-status-strip]")
    configured = "org/Configured-Model-GGUF:Q8_0"
    header.get_by_role("button", name = "Stop Claw", exact = True).click()
    wait_for(lambda: not studio.status()["running"], "the claw to stop")
    studio.http("PATCH", "/api/claw/settings", {"model": configured})
    studio.http("POST", "/__test__/claw/model", {"state": "none", "load_seconds": 4})
    header.get_by_role("button", name = "Start Claw", exact = True).click()
    strip.get_by_text("Loading Configured-Model…").wait_for(timeout = 10_000)
    shot("model-loading-at-start")
    page.wait_for_timeout(5_000)
    page.reload()
    strip.get_by_text("Configured-Model ready").wait_for(timeout = 20_000)
    shot("model-ready")
    studio.http("POST", "/__test__/claw/model", {"state": "none"})
    page.reload()
    strip.get_by_text("Configured-Model · loads when needed").wait_for(timeout = 20_000)
    assert strip.get_by_text("No model loaded").count() == 0
    shot("model-idle")
    studio.http("PATCH", "/api/claw/settings", {"model": None})
    page.reload()
    strip.get_by_text("No model loaded · Choose one").wait_for(timeout = 20_000)
    shot("model-none")
    check_settings_link(page, "claw", "claw", "model-wide", shot)
    page.goto(studio.base + "/claw")
    studio.http("POST", "/__test__/claw/model", {"state": "ready"})

    # In an empty conversation too, the first message and its "Working..." stay put.
    assert studio.http("POST", "/api/claw/new", {})[0] == 200
    page.goto(studio.base + "/claw")
    page.wait_for_selector("[data-claw-empty]", timeout = 20_000)
    check_pending_turn(page, studio, "empty", shot)

    owner_shaped_open(studio, page, shot)
    long_history(studio, page, shot)


def owner_shaped_open(studio: Studio, page: Page, shot) -> None:
    """A conversation shaped like a long real one (400 messages with branches, 905 tool calls,
    about 45 MB stored, view_image results with images) opened in a new tab while Studio reports
    a loaded model: the latest turn shows from one small read, nothing reads the whole thread or
    counts its tokens, and a reply re-reads only what changed."""
    assert studio.http("POST", "/api/claw/new", {})[0] == 200
    studio.http("POST", "/__test__/claw/model", {"state": "ready", "studio_loaded": True})
    seed = studio.http("POST", "/__test__/claw/seed", {"shape": "owner"})[1]
    thread = seed["clawThread"]
    assert seed["messages"] == 400 and seed["toolCalls"] == 905, seed
    assert seed["contentBytes"][thread] > 40_000_000, seed
    reads: list[tuple[str, str, int]] = []

    def finished(request) -> None:
        path = urllib.parse.urlparse(request.url).path
        if f"/api/chat/threads/{thread}" in path or "count_tokens" in path:
            reads.append((request.method, path, request.sizes()["responseBodySize"]))

    tab = page.context.new_page()
    tab.on("requestfinished", finished)
    try:
        started = time.time()
        tab.goto(studio.base + "/claw")
        tab.get_by_text(seed["lastTurn"] + ":").first.wait_for(timeout = 30_000)
        shown_after = time.time() - started
        tab.wait_for_timeout(5_000)
        full = [read for read in reads if read[0] == "GET" and read[1].endswith("/messages")]
        assert not full, f"a whole-thread read at open: {full}"
        assert not [read for read in reads if "count_tokens" in read[1]], reads
        deltas = [read for read in reads if read[1].endswith("/messages:delta")]
        assert len(deltas) == 1 and deltas[0][2] < 1_500_000, deltas
        assert sum(read[2] for read in reads) < 2_000_000, reads
        assert shown_after < 20, f"the latest turn took {shown_after:.1f}s"
        shot("owner-shaped-open")
        mark = len(reads)
        studio.script([{"text": "A reply over the owner-shaped history."}])
        send(tab, "One more over a long history")
        tab.get_by_text("A reply over the owner-shaped history.").wait_for(timeout = 20_000)
        tab.wait_for_timeout(6_000)
        later = reads[mark:]
        assert later and not [
            read for read in later if read[0] == "GET" and read[1].endswith("/messages")
        ], later
        assert all(size < 100_000 for _, path, size in later if path.endswith(":delta")), later
        assert not [read for read in later if "count_tokens" in read[1]], later
        # The server answers a reader that holds every message with ids only.
        status, answer = studio.http(
            "POST", f"/api/chat/threads/{thread}/messages:delta", {"view": "display", "known": {}}
        )
        status, again = studio.http(
            "POST",
            f"/api/chat/threads/{thread}/messages:delta",
            {"view": "display", "known": answer["digests"]},
        )
        assert status == 200 and again["messages"] == [] and len(again["ids"]) == 402, again["ids"][
            :3
        ]
    finally:
        tab.close()
        studio.http("POST", "/__test__/claw/model", {"state": "ready", "studio_loaded": False})


def long_history(studio: Studio, page: Page, shot) -> None:
    """A long conversation with megabytes of tool output opens from one small read: long results
    come as previews, an opened card loads its result whole (and says so while it cannot), and a
    new reply re-reads only what changed."""
    assert studio.http("POST", "/api/claw/new", {})[0] == 200
    seed = studio.http(
        "POST",
        "/__test__/claw/seed",
        {"turns": 40, "toolCalls": 160, "smallBytes": 6000, "big": [3.0, 2.0, 1.5]},
    )[1]
    stored = seed["contentBytes"][seed["clawThread"]]
    reads: list[tuple[str, int]] = []

    def finished(request) -> None:
        path = urllib.parse.urlparse(request.url).path
        if path.startswith("/api/chat/threads/") and path.endswith(
            ("/messages", "/messages:delta")
        ):
            reads.append((path, request.sizes()["responseBodySize"]))

    page.on("requestfinished", finished)
    # Full results cannot load until the retry below, whichever cards open on their own.
    page.route("**/tool-results/**", lambda route: route.abort())
    try:
        page.goto(studio.base + "/claw")
        page.locator("text=Turn 40:").first.wait_for(timeout = 30_000)
        page.wait_for_timeout(2_000)
        # One read at open, and a small one: the stored tool output stays on the server.
        assert len(reads) == 1, reads
        assert reads[0][0].endswith("/messages:delta"), reads
        assert stored > 6_000_000 and reads[0][1] < 600_000, (stored, reads)
        shot("long-history")

        # A result that cannot load keeps its preview, says so, and offers to try again.
        group = page.locator("[data-slot=tool-group-trigger]").last
        group.scroll_into_view_if_needed()
        if group.get_attribute("aria-expanded") != "true":
            group.click()
        card = page.locator("[data-slot=tool-group-root]").last
        trigger = card.locator("[data-slot=tool-fallback-trigger]", has_text = "run-39-0")
        if trigger.get_attribute("aria-expanded") != "true":
            trigger.click()
        failed = card.locator("[data-tool-result-trimmed=failed]")
        failed.wait_for(timeout = 20_000)
        assert "did not load" in failed.inner_text()
        shot("tool-result-preview")
        page.unroute("**/tool-results/**")
        with page.expect_response(lambda response: "/tool-results/" in response.url) as whole:
            failed.get_by_role("button", name = "Try again").click()
        assert whole.value.ok
        card.locator("[data-tool-result-trimmed]").first.wait_for(state = "detached", timeout = 20_000)
        # The terminal card shows the tail of the whole output, which the preview never held.
        card.get_by_text("earlier lines hidden").first.wait_for(timeout = 20_000)
        shot("tool-result-full")

        mark = len(reads)
        studio.script([{"text": "A reply after the long history."}])
        send(page, "One more question")
        page.get_by_text("A reply after the long history.").wait_for(timeout = 20_000)
        page.wait_for_timeout(6_000)
        later = reads[mark:]
        assert later and all(path.endswith("/messages:delta") for path, _ in later), later
        assert all(size < 50_000 for _, size in later), later
    finally:
        page.unroute("**/tool-results/**")
        page.remove_listener("requestfinished", finished)


if __name__ == "__main__":
    main()
