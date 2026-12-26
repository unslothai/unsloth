# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Resumable GitHub resource scraper (issues, PRs, commits); writes JSONL shards per repo."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Allow running as a module or script
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gh_client import GitHubClient
from state_store import JsonlWriter, StateStore
import queries as Q

log = logging.getLogger("scraper")


def ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class RepoScraper:
    def __init__(
        self,
        owner: str,
        name: str,
        base_dir: Path,
        client: GitHubClient,
        trial_limits: Optional[Dict[str, int]] = None,
    ):
        self.owner = owner
        self.name = name
        self.base_dir = base_dir
        self.client = client
        self.trial_limits = trial_limits or {}
        self.repo_dir = base_dir / f"{owner}__{name}"
        if not self.repo_dir.resolve().is_relative_to(base_dir.resolve()):
            raise ValueError(f"Repository {owner}/{name} would be scraped outside {base_dir}")
        self.repo_dir.mkdir(parents = True, exist_ok = True)
        self.state = StateStore(base_dir / "state" / f"{owner}__{name}.json")

        self.writers: Dict[str, JsonlWriter] = {}
        for key in ("issues", "pull_requests", "commits", "repo_meta"):
            self.writers[key] = JsonlWriter(self.repo_dir / f"{key}.jsonl")

    def _trial_stop(self, key: str, counter: int) -> bool:
        lim = self.trial_limits.get(key)
        if lim is None:
            return False
        return counter >= lim

    def _log_rate(self, where: str, data: Dict[str, Any]) -> None:
        rl = data.get("data", {}).get("rateLimit") if isinstance(data.get("data"), dict) else None
        if rl:
            log.debug(
                "[%s] rate cost=%s remaining=%s resetAt=%s",
                where,
                rl.get("cost"),
                rl.get("remaining"),
                rl.get("resetAt"),
            )

    def scrape_repo_meta(self) -> Dict[str, Any]:
        data = self.client.graphql(Q.REPO_META_QUERY, {"owner": self.owner, "name": self.name})
        self._log_rate("repo_meta", data)
        repo = data.get("data", {}).get("repository") or {}
        repo["_fetchedAt"] = ts()
        self.writers["repo_meta"].write(repo)
        return repo

    def scrape_issues(self) -> int:
        key = "issues"
        cursor = self.state.get(f"{key}_cursor")
        done = self.state.get(f"{key}_done", False)
        if done:
            log.info("%s/%s issues already complete", self.owner, self.name)
            return 0
        total_new = 0
        page = 0
        # The query skips heavy fields, so 50/page is safe; trial_limit keeps limit=1 from a full page.
        page_cap = 50
        trial_cap = self.trial_limits.get(key)
        per_page = min(page_cap, trial_cap) if trial_cap and trial_cap > 0 else page_cap
        while True:
            page += 1
            vars_ = {
                "owner": self.owner,
                "name": self.name,
                "first": per_page,
                "after": cursor,
            }
            data = self.client.graphql(Q.ISSUES_PAGE_QUERY_LIGHT, vars_)
            self._log_rate("issues", data)
            repo = (data.get("data") or {}).get("repository") or {}
            issues = repo.get("issues") or {}
            nodes = issues.get("nodes") or []
            for it in nodes:
                it["_owner"] = self.owner
                it["_repo"] = self.name
                it["_fetchedAt"] = ts()
                if self.writers[key].write(it):
                    total_new += 1
            info = issues.get("pageInfo") or {}
            cursor = info.get("endCursor")
            self.state.set(f"{key}_cursor", cursor)
            log.info(
                "[%s/%s] issues page %d (+%d) cursor=%s remaining=%s",
                self.owner,
                self.name,
                page,
                len(nodes),
                str(cursor)[:20],
                self.client.graphql_remaining,
            )
            if self._trial_stop(key, total_new):
                log.info("Trial limit reached for issues (%d)", total_new)
                return total_new
            if not info.get("hasNextPage"):
                self.state.set(f"{key}_done", True)
                break
        return total_new

    def scrape_prs(self) -> int:
        key = "pull_requests"
        cursor = self.state.get(f"{key}_cursor")
        done = self.state.get(f"{key}_done", False)
        if done:
            log.info("%s/%s PRs already complete", self.owner, self.name)
            return 0
        total_new = 0
        page = 0
        # 25 per page stays under GitHub's node-count ceiling; trial_limit keeps limit=1 from a full page.
        page_cap = 25
        trial_cap = self.trial_limits.get(key)
        per_page = min(page_cap, trial_cap) if trial_cap and trial_cap > 0 else page_cap
        while True:
            page += 1
            vars_ = {
                "owner": self.owner,
                "name": self.name,
                "first": per_page,
                "after": cursor,
            }
            data = self.client.graphql(Q.PRS_PAGE_QUERY_LIGHT, vars_)
            self._log_rate("prs", data)
            repo = (data.get("data") or {}).get("repository") or {}
            prs = repo.get("pullRequests") or {}
            nodes = prs.get("nodes") or []
            for pr in nodes:
                pr["_owner"] = self.owner
                pr["_repo"] = self.name
                pr["_fetchedAt"] = ts()
                if self.writers[key].write(pr):
                    total_new += 1
            info = prs.get("pageInfo") or {}
            cursor = info.get("endCursor")
            self.state.set(f"{key}_cursor", cursor)
            log.info(
                "[%s/%s] PRs page %d (+%d) cursor=%s remaining=%s",
                self.owner,
                self.name,
                page,
                len(nodes),
                str(cursor)[:20],
                self.client.graphql_remaining,
            )
            if self._trial_stop(key, total_new):
                log.info("Trial limit reached for PRs (%d)", total_new)
                return total_new
            if not info.get("hasNextPage"):
                self.state.set(f"{key}_done", True)
                break
        return total_new

    def scrape_commits(self, branch: str = "refs/heads/main") -> int:
        key = "commits"
        cursor = self.state.get(f"{key}_cursor")
        done = self.state.get(f"{key}_done", False)
        if done:
            return 0
        total_new = 0
        page = 0
        page_cap = 100
        trial_cap = self.trial_limits.get(key)
        per_page = min(page_cap, trial_cap) if trial_cap and trial_cap > 0 else page_cap
        while True:
            page += 1
            vars_ = {
                "owner": self.owner,
                "name": self.name,
                "first": per_page,
                "after": cursor,
                "branch": branch,
            }
            data = self.client.graphql(Q.COMMITS_PAGE_QUERY, vars_)
            self._log_rate("commits", data)
            ref = ((data.get("data") or {}).get("repository") or {}).get("ref") or {}
            tgt = ref.get("target") or {}
            hist = tgt.get("history") or {}
            nodes = hist.get("nodes") or []
            for c in nodes:
                c["_owner"] = self.owner
                c["_repo"] = self.name
                c["_fetchedAt"] = ts()
                if self.writers[key].write(c):
                    total_new += 1
            info = hist.get("pageInfo") or {}
            cursor = info.get("endCursor")
            self.state.set(f"{key}_cursor", cursor)
            log.info(
                "[%s/%s] commits page %d (+%d) remaining=%s",
                self.owner,
                self.name,
                page,
                len(nodes),
                self.client.graphql_remaining,
            )
            if self._trial_stop(key, total_new):
                return total_new
            if not info.get("hasNextPage"):
                self.state.set(f"{key}_done", True)
                break
        return total_new

    def close(self) -> None:
        for w in self.writers.values():
            try:
                w.close()
            except Exception:
                pass
