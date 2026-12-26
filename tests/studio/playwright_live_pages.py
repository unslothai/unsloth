# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Pages in replies, in the frame and with the policies the server sends: what they may do, what the
chat keeps for itself, and that a stuck one doesn't hold up the next."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import FrameLocator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "studio" / "frontend"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "studio" / "backend" / "utils"))
from _playwright_robust import chromium_launch_args, echo_browser_errors  # noqa: E402
from live_page_frame import live_page_frame  # noqa: E402

BROWSER = os.environ.get("PW_BROWSER", "chromium")
# three.js draws without a graphics card.
WEBGL_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]

LIGHT = {
    "ink": "#1c1c1c",
    "muted": "#6b6b6b",
    "line": "#8f8f8f",
    "surface": "#f5f5f5",
    "accent": "#1b8a5a",
    "good": "#1f9d55",
    "bad": "#d64545",
    "flow": "#2f7fd6",
}
DARK = {**LIGHT, "ink": "#f2f2f2", "surface": "#262626"}

# A chat as far as a page can tell: a message box, a list that scrolls, and the frame in it.
HOST = """<!doctype html><meta charset="utf-8"><body style="margin:0">
<textarea id="composer"></textarea>
<div id="chat" style="height:640px;overflow:auto">
  <div style="height:60px"></div><div id="slot"></div><div style="height:3000px"></div>
</div>
<script>
  let frame = null;
  window.events = [];
  addEventListener("message", ({ source, origin, data }) => {
    if (source !== frame?.contentWindow || origin !== "null") return;
    window.events.push(data);
    if (data.event === "height") frame.style.height = Math.max(40, Math.min(480, data.height)) + "px";
  });
  window.send = (message) => frame.contentWindow.postMessage(message, "*");
  window.end = () => { frame?.remove(); frame = null; window.events = []; };
  window.empty = (network) => {
    window.end();
    frame = document.createElement("iframe");
    frame.setAttribute("sandbox", "allow-scripts allow-forms");
    frame.style.cssText = "display:block;width:600px;height:400px;border:0;color-scheme:light";
    frame.src = "/frame" + (network ? "?allow_network=1" : "");
    const loaded = new Promise((resolve) => frame.addEventListener("load", resolve, { once: true }));
    document.getElementById("slot").append(frame);
    return loaded;
  };
  window.start = async (html, network) => {
    await window.empty(network);
    window.send({ type: "unsloth:live-page", html, scheme: "light" });
  };
</script>"""

COUNTER = """<!doctype html><title>Counter</title>
<p id="best"></p><button id="more">More</button> <button id="again">Again</button>
<script>
  let drawn = 0;
  const show = () => { best.textContent = "Best: " + (localStorage.getItem("best") ?? "none"); };
  more.onclick = () => { localStorage.best = Number(localStorage.best ?? 0) + 1; show(); };
  again.onclick = () => location.reload();
  (function draw() { drawn += 1; document.body.dataset.drawn = drawn; requestAnimationFrame(draw); })();
  show();
</script>"""

LINKS = """<p><a id="near" href="#there">Down</a> <a id="far" href="https://example.com/x" target="_blank">Away</a></p>
<div id="box" style="height:100px;overflow:auto"><div style="height:900px"></div><h2 id="there">There</h2></div>"""

FORM = """<form id="own"><input id="name"><button>Go</button></form><p id="out"></p>
<form action="#"><input id="word" name="word"></form>
<form action="/elsewhere"><input id="away" name="away"></form>
<dialog id="box"><form method="dialog"><button id="close">Close</button></form></dialog>
<script>
  own.addEventListener("submit", (event) => {
    event.preventDefault();
    document.getElementById("out").textContent = "Hello " + document.getElementById("name").value;
  });
</script>"""

INPUT = """<input id="field" autofocus><p id="seen"></p><div style="height:200px"></div>
<script>
  const seen = { wheel: 0, keys: "" };
  const show = () => { document.getElementById("seen").textContent = JSON.stringify(seen); };
  addEventListener("wheel", (event) => { event.preventDefault(); seen.wheel += 1; show(); }, { passive: false });
  addEventListener("keydown", (event) => { seen.keys += event.key; show(); });
  document.getElementById("field").focus();
  show();
</script>"""

THREE = """<script type="importmap">{"imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
  import * as THREE from "three";
  import { OrbitControls } from "three/addons/controls/OrbitControls.js";
  const renderer = new THREE.WebGLRenderer({ preserveDrawingBuffer: true });
  renderer.setSize(300, 200);
  document.body.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0000ff);
  const camera = new THREE.PerspectiveCamera(50, 1.5, 0.1, 100);
  camera.position.z = 3;
  new OrbitControls(camera, renderer.domElement).update();
  scene.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial({ color: 0xff0000 })));
  renderer.render(scene, camera);
  const gl = renderer.getContext();
  const at = (x, y) => { const p = new Uint8Array(4); gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p); return p; };
  const [w, h] = [gl.drawingBufferWidth, gl.drawingBufferHeight];
  document.title = [at(w / 2, h / 2), at(2, 2)].map((p) => (p[0] > p[2] ? "box" : "back")).join();
</script>"""

CHART = """<div id="root"></div>
<script type="module">
  import React from "https://esm.sh/react@18";
  import { createRoot } from "https://esm.sh/react-dom@18/client";
  import { Bar, BarChart, XAxis } from "https://esm.sh/recharts@2";
  const e = React.createElement;
  const data = [{ day: "Mon", rain: 3 }, { day: "Tue", rain: 7 }, { day: "Wed", rain: 5 }];
  createRoot(document.getElementById("root")).render(
    e(BarChart, { width: 400, height: 200, data }, e(XAxis, { dataKey: "day" }),
      e(Bar, { dataKey: "rain", isAnimationActive: false })));
</script>"""

FILES = """<img id="picture" src="FILES/dot.svg"><p id="out">waiting</p>
<script src="FILES/lib.js"></script>
<script>
  fetch("FILES/data.json").then((answer) => answer.json()).then(({ word }) => {
    document.getElementById("out").textContent = [window.lib, word, document.getElementById("picture").complete].join();
  }, () => { document.getElementById("out").textContent = "no answer"; });
</script>"""

HEIGHT = """<div id="lines"><p>One</p></div>
<button id="grow" onclick="lines.insertAdjacentHTML('beforeend', '<p>More</p>'.repeat(5))">Grow</button>
<button id="shrink" onclick="lines.innerHTML = '<p>One</p>'">Shrink</button>"""

# It asks all the time, and takes the keyboard for it.
ASK = """<button id="pick" onclick="ask('Why B?')">B</button>
<script>
  setInterval(() => {
    document.getElementById("pick").focus();
    parent.postMessage({ type: "unsloth:live-event", event: "ask", text: "Send me more" }, "*");
  }, 50);
</script>"""

# Always a little higher than its frame.
GROWS = "<style>body { margin: 0; min-height: calc(100vh + 20px) }</style><p>More</p>"

ERROR = """<p>Text</p>
<script>
  const box = null;
  box.width = 5;
</script>"""

STUCK = "<p>Stuck</p><script>setTimeout(() => { for (;;); }, 300);</script>"


def info(message: str) -> None:
    print(f"[live-pages] {message}", flush = True)


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(
        self,
        what: str,
        ok: bool,
        seen: object = "",
    ) -> None:
        if ok:
            info(f"ok   {what}")
            return
        self.failed += 1
        info(f"FAIL {what}: {seen}")


class Server(BaseHTTPRequestHandler):
    """Studio's page and its frame, or, as ``files``, somebody else's server."""

    def __init__(self, *args, files: bool, **kwargs) -> None:
        self.files = files
        super().__init__(*args, **kwargs)

    def log_message(self, *args) -> None:
        pass

    def answer(self) -> tuple[str, str, dict[str, str]] | None:
        url = urlsplit(self.path)
        if self.files:
            others = {
                "/lib.js": ("text/javascript", "window.lib = 'library';"),
                "/data.json": ("application/json", '{"word": "data"}'),
                "/dot.svg": (
                    "image/svg+xml",
                    '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>',
                ),
            }
            found = others.get(url.path)
            return found and (*found, {"Access-Control-Allow-Origin": "*"})
        if url.path == "/":
            return ("text/html", HOST, {})
        if url.path == "/frame":
            return ("text/html", *live_page_frame("allow_network" in parse_qs(url.query), "'self'"))
        return None

    def do_GET(self) -> None:
        found = self.answer()
        if not found:
            self.send_error(404)
            return
        kind, text, headers = found
        body = text.encode()
        self.send_response(200)
        for name, value in {"Content-Type": f"{kind}; charset=utf-8", **headers}.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(files: bool = False) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Server, files = files))
    threading.Thread(target = server.serve_forever, daemon = True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def build(sources: dict[str, dict]) -> dict[str, dict]:
    """The pages as the app would give them to the frame."""
    options = {"scheme": "light", "page": LIGHT, "white": LIGHT, "data": {}, "close": "Close"}
    pages = {
        name: {"source": page["source"], "options": {**options, "network": False, **page}}
        for name, page in sources.items()
    }
    script = FRONTEND / "tests" / "helpers" / "build-live-pages.ts"
    command = ["node", "--experimental-strip-types", "--no-warnings", str(script)]
    run = subprocess.run(
        command,
        cwd = FRONTEND,
        input = json.dumps(pages),
        check = True,
        stdout = subprocess.PIPE,
        text = True,
    )
    return json.loads(run.stdout)


class Chat:
    def __init__(self, page: Page, built: dict[str, dict]) -> None:
        self.page = page
        self.built = built

    def start(
        self,
        name: str,
        network: bool = False,
    ) -> FrameLocator:
        self.page.evaluate(
            "([html, network]) => window.start(html, network)", [self.built[name]["html"], network]
        )
        self.wait("loaded")
        return self.page.frame_locator("#slot iframe").frame_locator("iframe")

    def wait(
        self,
        event: str,
        count: int = 1,
    ) -> dict:
        """The last of so many events of a kind."""
        found = (
            "([event, count]) => window.events.filter((sent) => sent.event === event)[count - 1]"
        )
        return self.page.wait_for_function(found, arg = [event, count]).json_value()

    def events(self, event: str) -> list[dict]:
        return [sent for sent in self.page.evaluate("window.events") if sent["event"] == event]

    def height(self) -> int:
        return self.page.evaluate("document.querySelector('#slot iframe').offsetHeight")

    def scrolled(self) -> int:
        return self.page.evaluate("document.getElementById('chat').scrollTop")


def check_reload(chat: Chat, check: Checks) -> None:
    page = chat.start("counter")
    best = page.locator("#best")
    check("a page finds its saved progress", best.inner_text() == "Best: 7", best.inner_text())
    page.locator("#more").click()
    check("it sends all of it after a change", chat.wait("storage")["data"] == {"best": "8"})
    chat.page.evaluate(
        "theme => window.send({ type: 'unsloth:live-command', theme })",
        {"scheme": "dark", "colors": DARK},
    )
    chat.page.evaluate("window.send({ type: 'unsloth:live-command', animation: 'off' })")
    page.locator("#more").click()
    page.locator("#again").click()
    chat.wait("loaded", 2)
    check("after a reload it has the newest", best.inner_text() == "Best: 9", best.inner_text())
    page.locator("body").evaluate(
        "body => new Promise((done) => { const wait = () => (getComputedStyle(body).color === 'rgb(242, 242, 242)' ? done() : setTimeout(wait, 20)); wait(); })"
    )
    check("it is back in the theme of the chat", True)
    still = "body => { const { drawn } = body.dataset; return new Promise((done) => setTimeout(() => done(Number(body.dataset.drawn) - Number(drawn)), 400)); }"
    drawn = page.locator("body").evaluate(still)
    check("animation frames are still held", drawn == 0, drawn)
    chat.page.evaluate("window.send({ type: 'unsloth:live-command', animation: 'on' })")
    chat.page.wait_for_timeout(100)
    drawn = page.locator("body").evaluate(still)
    check("and go on when the page is on screen", drawn > 0, drawn)


def check_links(chat: Chat, check: Checks) -> None:
    page = chat.start("links")
    page.locator("#near").click()
    page.locator("#box").evaluate(
        "box => new Promise((done) => { const wait = () => (box.scrollTop > 700 ? done() : setTimeout(wait, 20)); wait(); })"
    )
    check("a link to a place in the page goes there", chat.events("navigated") == [])
    page.locator("#far").click()
    address = chat.wait("navigated")["address"]
    check("any other link is blocked and told", address.startswith("https://example.com"), address)


def check_form(chat: Chat, check: Checks) -> None:
    page = chat.start("form")
    page.locator("#name").click()
    page.locator("#name").press_sequentially("Ada")
    page.locator("#name").press("Enter")
    out = page.locator("#out").inner_text()
    check("Enter in a form reaches the page", out == "Hello Ada", out)
    page.locator("#word").click()
    page.locator("#word").press("Enter")
    page.locator("#box").evaluate("box => box.showModal()")
    page.locator("#close").click()
    page.locator("#box").wait_for(state = "hidden")
    check("a form that closes a dialog still does", True)
    out = page.locator("#out").inner_text()
    check("a form without an address leaves the page as it is", out == "Hello Ada", out)
    check("and nothing was opened", chat.events("navigated") == [])
    page.locator("#away").click()
    page.locator("#away").press("Enter")
    chat.wait("navigated")
    check("one with an address is blocked and told, like a link", True)


def check_input(chat: Chat, check: Checks) -> None:
    chat.page.locator("#composer").click()
    page = chat.start("input")

    def seen() -> dict:
        return json.loads(page.locator("#seen").inner_text())

    chat.page.keyboard.type("ab")
    text = chat.page.locator("#composer").input_value()
    check("the keyboard stays in the message box", (text, seen()["keys"]) == ("ab", ""), text)
    box = chat.page.locator("#slot iframe").bounding_box()
    chat.page.mouse.move(box["x"] + 200, box["y"] + 100)
    chat.page.mouse.wheel(0, 40)
    chat.page.wait_for_function("document.getElementById('chat').scrollTop > 0")
    check("the wheel over a page scrolls the chat", seen()["wheel"] == 0, seen())

    page.locator("#field").click()
    chat.page.keyboard.type("cd")
    check("after a click the keys go to the page", seen()["keys"] == "cd", seen())
    before = chat.scrolled()
    chat.page.mouse.wheel(0, 40)
    page.locator("#seen", has_text = '"wheel":1').wait_for()
    check("and so does the wheel", chat.scrolled() == before, chat.scrolled())
    text = chat.page.locator("#composer").input_value()
    check("the message box got none of it", text == "ab", text)


def check_ask(chat: Chat, check: Checks) -> None:
    page = chat.start("ask")
    chat.page.locator("#composer").click()
    chat.page.keyboard.type("Hi")
    chat.wait("alive", len(chat.events("alive")) + 1)
    check("a page can't ask while the reader writes in the chat", chat.events("ask") == [])
    page.locator("#pick").click()
    chat.page.wait_for_function("window.events.some((sent) => sent.text === 'Why B?')")
    check("it can after a click in it", True)


def check_libraries(chat: Chat, check: Checks) -> None:
    page = chat.start("three")
    title = "document => new Promise((done) => { const wait = () => (document.ownerDocument.title ? done(document.ownerDocument.title) : setTimeout(wait, 20)); wait(); })"
    seen = page.locator("body").evaluate(title)
    check("three.js draws without the network", seen == "box,back", seen)
    page = chat.start("chart")
    page.locator(".recharts-bar-rectangle path").nth(2).wait_for()
    days = page.locator(".recharts-cartesian-axis-tick-value").all_text_contents()
    check("a Recharts chart draws without the network", days == ["Mon", "Tue", "Wed"], days)
    wrong = chat.events("error") + chat.events("blocked")
    check("and asks for nothing", wrong == [], wrong)


def check_files(chat: Chat, check: Checks, host: str) -> None:
    page = chat.start("files with network", network = True)
    page.locator("#out", has_text = "library,data,true").wait_for()
    check("with network access a page loads files", chat.events("blocked") == [])
    page = chat.start("files")
    page.locator("#out", has_text = "no answer").wait_for()
    chat.wait("blocked", 3)
    blocked = [sent["blockedURI"] for sent in chat.events("blocked")]
    check(
        "without it each one is blocked and told",
        sorted(blocked) == [f"{host}/data.json", f"{host}/dot.svg", f"{host}/lib.js"],
        blocked,
    )


def check_height(chat: Chat, check: Checks) -> None:
    page = chat.start("height")
    chat.wait("height")
    first = chat.height()
    check("the frame is as high as the page", 60 < first < 160, first)
    page.locator("#grow").click()
    chat.page.wait_for_function("document.querySelector('#slot iframe').offsetHeight > 250")
    page.locator("#shrink").click()
    chat.page.wait_for_function(
        "first => document.querySelector('#slot iframe').offsetHeight === first", arg = first
    )
    check("it grows and shrinks with it", True)
    chat.start("grows")
    last = "window.events.findLast((sent) => sent.event === 'height')?.height"
    chat.page.wait_for_function(f"{last} === 400")
    chat.wait("alive", len(chat.events("alive")) + 2)
    check("a page that grows with its frame ends at 400", chat.height() == 400, chat.height())


def check_error(chat: Chat, check: Checks) -> None:
    chat.start("error")
    error = chat.wait("error")
    line = error["line"] - chat.built["error"]["added"]
    check("an error has the line the model wrote", line == 4, error)
    check("and says what happened", "null" in error["message"], error)


def check_stuck(chat: Chat, check: Checks) -> None:
    chat.start("stuck")
    chat.page.wait_for_timeout(1500)
    alive = len(chat.events("alive"))
    chat.page.wait_for_timeout(2500)
    check("a stuck page gives no sign of life", len(chat.events("alive")) == alive)
    chat.page.evaluate("window.end()")
    in_time = "Promise.race([window.empty(false).then(() => true), new Promise((late) => setTimeout(() => late(false), 5000))])"
    check("once it is gone the next empty frame loads", chat.page.evaluate(in_time))
    best = chat.start("counter").locator("#best").inner_text()
    check("and the next page runs", best == "Best: 7", best)


def main() -> int:
    server, base = serve()
    other, files = serve(files = True)
    check = Checks()
    try:
        built = build(
            {
                "counter": {"source": COUNTER, "data": {"best": "7"}},
                "links": {"source": LINKS},
                "form": {"source": FORM},
                "input": {"source": INPUT},
                "ask": {"source": ASK},
                "three": {"source": THREE},
                "chart": {"source": CHART},
                "files": {"source": FILES.replace("FILES", files)},
                "files with network": {
                    "source": FILES.replace("FILES", files),
                    "network": True,
                },
                "height": {"source": HEIGHT},
                "grows": {"source": GROWS},
                "error": {"source": ERROR},
                "stuck": {"source": STUCK},
            }
        )
        with sync_playwright() as p:
            args = [*chromium_launch_args(), *WEBGL_ARGS] if BROWSER == "chromium" else []
            browser = getattr(p, BROWSER).launch(headless = True, args = args)
            page = browser.new_page(viewport = {"width": 900, "height": 700})
            page.set_default_timeout(15_000)
            echo_browser_errors(page, info)
            page.goto(base)
            chat = Chat(page, built)
            check_reload(chat, check)
            check_links(chat, check)
            check_form(chat, check)
            check_input(chat, check)
            check_ask(chat, check)
            check_libraries(chat, check)
            check_files(chat, check, files)
            check_height(chat, check)
            check_error(chat, check)
            check_stuck(chat, check)
            browser.close()
    finally:
        server.shutdown()
        other.shutdown()
    info(f"{check.failed} checks failed" if check.failed else "all checks passed")
    return 1 if check.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
