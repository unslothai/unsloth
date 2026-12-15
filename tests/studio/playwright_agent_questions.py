# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Real question-panel interactions with persisted API responses; no model or backend needed."""

import asyncio
import copy
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from playwright.async_api import async_playwright, expect


def question(
    id,
    batch = "batch",
    blocking = 0,
):
    return dict(
        id = id,
        batch_id = batch,
        question = f"Question {id}?",
        options = ["Blue", "Red"],
        blocking = blocking,
        answer = None,
        skipped = 0,
        received = 0,
    )


FRONTEND = Path(__file__).resolve().parents[2] / "studio" / "frontend"


async def check(url):
    async with async_playwright() as playwright:
        launch = dict(headless = True)
        if os.environ.get("PW_CHROMIUM_EXECUTABLE"):
            launch["executable_path"] = os.environ["PW_CHROMIUM_EXECUTABLE"]
        browser = await playwright.chromium.launch(**launch)
        try:
            page = await browser.new_page(viewport = dict(width = 900, height = 900))
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            rows = [question("one"), question("two")]
            submissions = []
            stale = None
            held = asyncio.Event()
            question_status = 200
            get_failures = 0
            fail_after_submit = 0

            async def api(route):
                nonlocal stale, get_failures
                request = route.request
                if request.method == "POST":
                    body = request.post_data_json
                    submissions.append(body)
                    for answer in body["answers"]:
                        next(q for q in rows if q["id"] == answer["id"]).update(answer)
                    get_failures = fail_after_submit
                    await route.fulfill(json = {"accepted": True})
                else:
                    if question_status != 200 or get_failures:
                        status = question_status if question_status != 200 else 503
                        get_failures = max(0, get_failures - 1)
                        await route.fulfill(status = status, json = {"detail": "Unavailable"})
                        return
                    snapshot = copy.deepcopy(rows)
                    if stale is not None:
                        wait, stale = stale, None
                        held.set()
                        await wait.wait()
                    await route.fulfill(json = {"questions": snapshot})

            await page.route("**/api/inference/questions**", api)
            await page.goto(url)
            panel = page.locator("section")
            await expect(panel).to_be_visible(timeout = 120_000)
            await page.get_by_role("button", name = "Blue", exact = False).click()
            await page.get_by_role("button", name = "Next", exact = True).click()
            assert not submissions, "Next must only stage an answer"
            await page.get_by_role("button", name = "Skip", exact = True).click()
            assert not submissions, "Skip must remain editable before committing"
            await page.get_by_role("button", name = "Previous question").click()
            await page.get_by_role("textbox").fill("Custom shade")
            await page.get_by_role("button", name = "Next question").click()
            await page.get_by_role("button", name = "Send all", exact = True).click()
            await expect(panel).to_have_count(0)
            assert submissions == [
                {
                    "thread_id": "chat",
                    "answers": [
                        {"id": "one", "answer": "Custom shade", "skipped": False},
                        {"id": "two", "answer": "", "skipped": True},
                    ],
                }
            ]
            await page.wait_for_function("window.resumeEvents.length === 1")
            assert await page.evaluate("window.resumeEvents") == ["chat"]
            await page.reload()
            await expect(page.locator("main")).to_be_visible()
            await expect(panel).to_have_count(0)
            assert await page.evaluate("window.resumeEvents") == []

            # Pending questions survive a page load and independent batches remain separate.
            rows[:] = [question("first", "a", blocking = 1), question("later", "b")]
            await page.reload()
            await expect(panel).to_contain_text("Question first?")
            await expect(page.get_by_role("button", name = "Send", exact = True)).to_be_visible()
            await page.get_by_role("textbox").fill("Answer")
            sent = len(submissions)
            await page.get_by_role("textbox").dispatch_event(
                "keydown", {"key": "Enter", "ctrlKey": True, "isComposing": True}
            )
            assert len(submissions) == sent, "IME composition must not submit a batch"
            await page.get_by_role("textbox").press("Control+Enter")
            await expect(panel).to_contain_text("Question later?")
            assert len(submissions[-1]["answers"]) == 1

            # A slower poll cannot restore a batch that a submission has already dismissed.
            rows[:] = [question("race")]
            await page.reload()
            await expect(panel).to_contain_text("Question race?")
            release = asyncio.Event()
            stale = release
            await asyncio.wait_for(held.wait(), timeout = 8)
            await page.get_by_role("textbox").fill("Done")
            await page.get_by_role("button", name = "Send", exact = True).click()
            await expect(panel).to_have_count(0)
            release.set()
            await page.wait_for_timeout(250)
            await expect(panel).to_have_count(0)

            # A running agent consumes answers itself; only an unreceived answer needs a new turn.
            for received in [0, 1]:
                rows[:] = [question("async")]
                await page.reload()
                await expect(panel).to_contain_text("Question async?")
                await page.evaluate("window.setAgentRunning(true)")
                await page.get_by_role("textbox").fill("Async answer")
                await page.get_by_role("button", name = "Send", exact = True).click()
                await expect(panel).to_have_count(0)
                assert await page.evaluate("window.resumeEvents") == []
                rows[0]["received"] = received
                await page.evaluate("window.setAgentRunning(false)")
                if not received:
                    await page.wait_for_function("window.resumeEvents.length === 1")
                else:
                    await page.wait_for_timeout(250)
                    assert await page.evaluate("window.resumeEvents") == []

            # A committed POST survives failed refreshes, including the active-to-idle transition.
            for running in [False, True]:
                rows[:] = [question("retry")]
                await page.goto(url + f"?retry={running}")
                await expect(panel).to_be_visible()
                await page.evaluate(f"window.setAgentRunning({str(running).lower()})")
                fail_after_submit = 0 if running else 2
                count = len(submissions)
                await page.get_by_role("textbox").fill("Committed answer")
                await page.get_by_role("button", name = "Send", exact = True).click()
                await expect(panel).to_have_count(0)
                if running:
                    get_failures = 2
                    await page.evaluate("window.setAgentRunning(false)")
                await page.wait_for_function("window.resumeEvents.length === 1", timeout = 15_000)
                await page.wait_for_timeout(1700)
                assert await page.evaluate("window.resumeEvents.length") == 1
                assert len(submissions) == count + 1
                assert rows[0]["answer"] == "Committed answer"
            fail_after_submit = 0

            # Translation, semantic colours, collapse and keyboard focus on the real component.
            theme_colors = []
            for query in ["?locale=de", "?locale=de&dark", "?locale=ar&dark&rtl"]:
                rows[:] = [question("locale")]
                await page.goto(url + query)
                await expect(panel).to_be_visible()
                assert await panel.get_attribute("aria-label") != "Agent questions"
                await page.get_by_role("textbox").focus()
                assert await page.get_by_role("textbox").evaluate(
                    "e => e === document.activeElement"
                )
                assert (
                    await panel.evaluate("e => getComputedStyle(e).backgroundColor")
                    != "rgba(0, 0, 0, 0)"
                )
                theme_colors.append(
                    await panel.evaluate("e => getComputedStyle(e).backgroundColor")
                )
                if os.environ.get("PW_QUESTION_ARTIFACTS"):
                    directory = Path(os.environ["PW_QUESTION_ARTIFACTS"])
                    directory.mkdir(parents = True, exist_ok = True)
                    await page.screenshot(
                        path = str(directory / f"questions-{len(theme_colors)}.png")
                    )
                await panel.locator("button[aria-expanded]").click()
                await expect(page.get_by_role("textbox")).to_have_count(0)
                await panel.locator("button[aria-expanded]").click()
                await expect(page.get_by_role("textbox")).to_be_visible()
            assert (
                theme_colors[0] != theme_colors[1]
            ), "Light and dark must use their own theme surface"

            # Exercise the real Resume control; the generation adapter is a recorder.
            crowded = False

            async def count_tokens(route):
                model = route.request.post_data_json["model"]
                await route.fulfill(
                    json = {
                        "model": model,
                        "input_tokens": 8100 if crowded else 200,
                        "context_length": 8192,
                    }
                )

            await page.route("**/api/inference/chat/count_tokens", count_tokens)
            await page.goto(url + "?resume&hidden")
            await expect(page.locator(".aui-composer-resume")).to_have_count(0)
            await page.goto(url + "?resume&disabled")
            await expect(page.locator(".aui-composer-resume")).to_be_disabled()
            await page.goto(url + "?resume")
            await page.locator(".aui-composer-resume").click()
            await page.wait_for_function("window.pickerEvents.length === 1")
            await page.evaluate("window.setResumeModel('loaded')")
            await page.wait_for_function("Boolean(window.workRun)", timeout = 60_000)
            result = await page.evaluate("window.workRun")
            assert result["custom"]["unslothWorkResume"] is True
            assert len([m for m in result["messages"] if m["role"] == "user"]) == 1

            # A supported Continue response handler owns the turn; no fallback prompt/run.
            await page.goto(url + "?resume&native")
            await page.evaluate("window.setResumeModel('loaded')")
            await page.locator(".aui-composer-resume").click()
            await page.wait_for_function("window.nativeContinuations.length === 1")
            assert await page.evaluate("window.nativeContinuations") == ["chat"]
            assert not await page.evaluate("Boolean(window.workRun)")

            # Missing question support must not disable Resume on older servers.
            for status in [404, 405, 501]:
                question_status = status
                await page.goto(url + f"?resume&old={status}")
                await page.evaluate("window.setResumeModel('loaded')")
                await page.locator(".aui-composer-resume").click()
                await page.wait_for_function("Boolean(window.workRun)", timeout = 60_000)
                assert await page.evaluate("window.workRun.custom.unslothWorkResume") is True
            # A transient failure is not evidence that the endpoint is unsupported.
            question_status = 503
            await page.goto(url + "?resume&failure")
            await page.evaluate("window.setResumeModel('loaded')")
            await page.locator(".aui-composer-resume").click()
            await expect(page.locator(".aui-composer-resume")).to_be_enabled()
            assert not await page.evaluate("Boolean(window.workRun)")
            question_status = 200

            # Speech selections cannot start a work run; plain Transformers cannot compact.
            await page.goto(url + "?resume")
            await page.evaluate("window.setResumeModel('speech', true)")
            await page.locator(".aui-composer-resume").click()
            await page.wait_for_function("window.pickerEvents.length === 1")
            assert not await page.evaluate("Boolean(window.workRun)")
            crowded = True
            await page.goto(url + "?resume")
            await page.evaluate("window.setResumeModel('plain', false, false)")
            await page.locator(".aui-composer-resume").click()
            await expect(page.get_by_role("dialog")).to_be_visible(timeout = 60_000)
            await expect(page.get_by_role("button", name = "Compact and resume")).to_have_count(0)
            await expect(
                page.get_by_role("button", name = "Choose model", exact = True)
            ).to_be_visible()
            assert not errors, errors
            print(
                json.dumps(
                    {
                        "result": "passed",
                        "browser": browser.version,
                        "questions": "staging, custom answers, editable skips, atomic batches, dismissal, persistence, async delivery, multiple batches, stale polls, IME and keyboard",
                        "resume": "visibility, disabled state, model picker, current model, work-run flag, history, speech rejection, unsupported compaction",
                        "appearance": "de/ar localization, light/dark surfaces, RTL",
                        "pageErrors": errors,
                    },
                    indent = 2,
                )
            )
        finally:
            await browser.close()


async def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    node = shutil.which("node")
    assert node, "Node.js is required"
    with tempfile.TemporaryFile(mode = "w+") as log:
        server = subprocess.Popen(
            [
                node,
                "node_modules/vite/bin/vite.js",
                "--config",
                "tests/fixtures/agent-questions/vite.config.ts",
                "--port",
                str(port),
                "--strictPort",
            ],
            cwd = FRONTEND,
            stdout = log,
            stderr = subprocess.STDOUT,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(150):
                if server.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read())
                try:
                    with urlopen(url, timeout = 1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    await asyncio.sleep(0.2)
            else:
                raise RuntimeError("Vite did not start")
            await check(url)
        finally:
            server.terminate()
            try:
                server.wait(timeout = 5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    asyncio.run(
        check(os.environ["PW_QUESTION_FIXTURE_URL"])
        if os.environ.get("PW_QUESTION_FIXTURE_URL")
        else main()
    )
