# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What Studio finished that the owner hears about without asking the model: training runs and Deep Research reports."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from typing import TYPE_CHECKING, Optional

from loggers import get_logger

from core.claw import research, store, studio_tools
from core.claw.channels.base import Outgoing

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

POLL_S = 15.0
RESEARCH_POLL_S = 3.0
TRAINING_KEY = "training_seen_ms"
# A shorter run ends while the owner is still at the Train page.
MIN_RUN_S = 120
# After a long time off, old results are not news.
MAX_AGE_MS = 24 * 3600 * 1000
SCAN_RUNS = 20
REPORT_INLINE_CHARS = 3000
REPORT_LEAD_CHARS = 1200


class StudioWatcher:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.poll_s = POLL_S

    async def loop(self) -> None:
        while self.claw.running:
            await self.check_training()
            running = await self.check_research()
            await asyncio.sleep(min(self.poll_s, RESEARCH_POLL_S) if running else self.poll_s)

    async def check_training(self) -> None:
        now = store.now_ms()
        seen = await asyncio.to_thread(store.get_state, TRAINING_KEY)
        if seen is None:
            await asyncio.to_thread(store.set_state, TRAINING_KEY, now)
            return
        rows = await asyncio.to_thread(studio_tools.past_runs, SCAN_RUNS)
        ended = [row for row in rows if row["endedMs"] and row["endedMs"] > seen]
        if not ended:
            return
        # Moved on first: a report lost to a crash here beats one sent at every start.
        await asyncio.to_thread(store.set_state, TRAINING_KEY, max(row["endedMs"] for row in ended))
        if not (self.claw.config.get("training") or {}).get("notify", True):
            return
        news = [row for row in ended if _is_news(row, now)]
        if not news:
            return
        failed = [row for row in news if row["status"] == "error"]
        lines = [
            f"Training {'failed' if row['status'] == 'error' else 'finished'}: "
            f"**{studio_tools.run_name(row)}**\n{studio_tools.run_facts(row)}"
            for row in reversed(news)
        ]
        await self.report(
            "training", "\n\n".join(lines), kind = "alert" if len(failed) == len(news) else "finding"
        )

    async def check_research(self) -> bool:
        """Move the claw's research runs along; whether any is still going."""
        from storage import research_runs_db

        runs = await asyncio.to_thread(research.waiting)
        going = False
        for item in runs:
            run = await asyncio.to_thread(research_runs_db.get_run, item["id"])
            status = run["status"] if run else None
            if status == "awaiting_approval":
                try:
                    await asyncio.to_thread(research.approve, self.claw, run)
                except Exception:
                    logger.exception("claw: could not approve a research plan")
            if status is not None and status not in research_runs_db.TERMINAL_STATUSES:
                going = True
                continue
            await asyncio.to_thread(research.forget, item["id"])
            if status == "completed" and (run.get("report") or "").strip():
                await self.report_research(item["question"], run)
            elif status in ("completed", "failed"):
                error = (run.get("error") or "no report was written").rstrip(".")
                await self.report(
                    "research", f"Research failed: **{item['question']}**\n{error}.", kind = "alert"
                )
        return going

    async def report_research(self, question: str, run: dict) -> None:
        text = run["report"].strip()
        head = f"Research finished: **{question}**"
        if len(text) <= REPORT_INLINE_CHARS:
            await self.report("research", f"{head}\n\n{text}")
            return
        files = await asyncio.to_thread(self._attach, f"out/research/{_slug(question)}.md", text)
        count = len(run.get("sources") or []) + len(run.get("documentSources") or [])
        where = "The full report is attached" if files else "The full report is in Chat"
        tail = f"{where}, with {count} sources." if count else f"{where}."
        await self.report("research", f"{head}\n\n{_lead(text)}\n\n{tail}", files)

    def _attach(self, path: str, text: str) -> list[dict]:
        from core.claw import tools, workspace

        context = self.claw.context("job")
        try:
            saved = workspace.write_new_file(path, text.encode("utf-8"))
            tools._send_file(context, {"path": saved})
        except OSError:
            logger.exception("claw: could not save a research report")
        return context.files

    async def report(
        self,
        source: str,
        text: str,
        files: Optional[list[dict]] = None,
        kind: str = "finding",
    ) -> None:
        """Into the conversation and to Telegram, as a job's report goes."""
        from core.claw.lane import _file_view
        from core.claw.runner import _delivery

        claw = self.claw
        files = files or []
        to_telegram = (claw.config.get("notify") or {}).get("telegram", True)
        entries = claw.delivery.entries(
            Outgoing("delivery", text, tuple(files), source), ("telegram",) if to_telegram else ()
        )
        item = _delivery(
            kind, {"slug": source, "kind": source}, text, [_file_view(file) for file in files]
        )
        item["telegram"] = bool(entries)
        await asyncio.to_thread(claw.conversation.queue_deliveries, [item])
        for entry in entries:
            await asyncio.to_thread(store.queue_outbox, entry)
            claw.delivery.wake(entry["channel"])
        claw.lane.wake.set()


def _is_news(row: dict, now: int) -> bool:
    if row["status"] not in ("completed", "error") or now - row["endedMs"] > MAX_AGE_MS:
        return False  # stopped: the owner did that
    seconds = row.get("duration_seconds")
    if seconds is None:
        started = studio_tools.epoch_ms(row.get("started_at"))
        seconds = (row["endedMs"] - started) / 1000 if started else 0
    return seconds >= MIN_RUN_S


def _slug(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", plain.lower())
    return "-".join(words)[:60].strip("-") or "report"


def _lead(text: str) -> str:
    """The report's opening paragraphs, without its title."""
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    while blocks and blocks[0].startswith("#") and "\n" not in blocks[0]:
        blocks.pop(0)
    lead = ""
    for block in blocks:
        if lead and len(lead) + len(block) > REPORT_LEAD_CHARS:
            break
        lead = f"{lead}\n\n{block}".strip()
    return (
        lead if len(lead) <= REPORT_LEAD_CHARS else lead[: REPORT_LEAD_CHARS - 3].rstrip() + "..."
    )
