# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import os
import time
import uuid
from contextlib import contextmanager
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, Field

from auth.authentication import get_current_subject
from core import github_sign_in, project_files, project_git, project_pulls
from loggers import get_logger
from utils.account_context import is_owner_context, via_api_key_context
from utils.lazy_model import BaseModel

logger = get_logger(__name__)
router = APIRouter(prefix = "/projects/{project_id}/git", dependencies = [Depends(get_current_subject)])

Sha = Annotated[str, Field(min_length = 40, max_length = 64)]
Name = Annotated[str, Field(min_length = 1, max_length = 200)]
Paths = Annotated[
    list[Annotated[str, Field(min_length = 1, max_length = 4096)]],
    Field(min_length = 1, max_length = 2 * project_files.CHANGES_MAX),
]


class _Body(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class CommitRequest(_Body):
    message: Annotated[str, Field(min_length = 1, max_length = project_git.MESSAGE_MAX_CHARS)]
    paths: Optional[Paths] = None
    head: Optional[Sha] = None


class DiscardRequest(_Body):
    paths: Optional[Paths] = None
    head: Optional[Sha] = None


class IdentityRequest(_Body):
    name: Name
    email: Name


class HeadRequest(_Body):
    head: Sha


class RestoreRequest(_Body):
    saved: Sha


class PushRequest(_Body):
    branch: Name
    head: Sha
    url: Annotated[str, Field(min_length = 1, max_length = 4096)]


class PullRequest(_Body):
    branch: Name


class UpdateRequest(_Body):
    branch: Name
    head: Sha


class SwitchRequest(_Body):
    name: Name
    create: bool = False
    remote: Optional[Name] = None


class WorktreeRequest(_Body):
    branch: Name


class CreatePullRequest(_Body):
    title: Annotated[str, Field(min_length = 1, max_length = 256)]
    body: Annotated[str, Field(max_length = 65536)] = ""
    draft: bool = False
    branch: Name
    head: Sha


class DraftRequest(_Body):
    paths: Paths


def _may_write() -> bool:
    return is_owner_context() and not via_api_key_context()


def _root(project_id: str) -> str:
    from routes.chat_history import _project_files_root
    return _project_files_root(project_id)[0]


def _tool_running(root: str) -> bool:
    from core.inference import tools
    with tools._calls_lock:
        return any(os.path.realpath(folder) == root for folder in tools._workdir_calls)


def _replying(project_id: str) -> list[str]:
    from state import active_generations
    from storage import studio_db

    chats = (studio_db.get_chat_thread(id) for id in active_generations.active_thread_ids())
    return [chat["id"] for chat in chats if chat and chat.get("projectId") == project_id]


@contextmanager
def _refusals():
    try:
        yield
    except project_git.GitRefused as exc:
        detail = {"code": exc.code, "message": exc.detail or exc.code, "paths": exc.paths[:20]}
        raise HTTPException(status_code = 409, detail = detail) from exc
    except project_files.ProjectPathError as exc:
        raise HTTPException(status_code = 404, detail = "File not found") from exc


def _owner_only() -> None:
    if not _may_write():
        raise HTTPException(
            status_code = 403, detail = "Only the owner can change a repository, from the Unsloth UI."
        )


@contextmanager
def _writing(project_id: str, files: bool = True):
    _owner_only()
    if files and _replying(project_id):
        detail = {"code": "replying", "message": "replying", "paths": []}
        raise HTTPException(status_code = 409, detail = detail)
    with _refusals(), project_git.writing(_root(project_id), busy = _tool_running) as repo:
        yield repo


@router.get("")
def get_state(project_id: str):
    root = _root(project_id)
    if not _may_write():
        return {"writable": False}
    try:
        return {
            "writable": True,
            "replying": _replying(project_id),
            "inUse": _tool_running(os.path.realpath(root)),
            **project_git.state(root),
        }
    except project_git.GitRefused as exc:
        return {"writable": False, "code": exc.code, "message": exc.detail}


@router.get("/pulls")
def get_pull_requests(project_id: str):
    root = _root(project_id)
    if not _may_write():
        return {"pulls": None}
    try:
        return {"pulls": project_pulls.pull_requests(root)}
    except project_git.GitRefused:
        return {"pulls": None}


@router.get("/pulls/target")
def get_pull_target(project_id: str):
    _owner_only()
    root = _root(project_id)
    with _refusals():
        return project_pulls.target(root)


@router.post("/pulls")
def create_pull_request(project_id: str, body: CreatePullRequest):
    _owner_only()
    root = _root(project_id)
    with _refusals():
        return project_pulls.create(root, body.title, body.body, body.draft, body.branch, body.head)


@router.post("/commit")
def commit(project_id: str, body: CommitRequest):
    with _writing(project_id) as repo:
        return project_git.commit(repo, body.message, body.paths, body.head)


@router.put("/identity")
def set_identity(project_id: str, body: IdentityRequest):
    with _writing(project_id, files = False) as repo:
        project_git.set_identity(repo, body.name, body.email)
        return {"identity": True}


@router.post("/undo-commit")
def undo_commit(project_id: str, body: HeadRequest):
    with _writing(project_id) as repo:
        return project_git.undo_commit(repo, body.head)


@router.post("/push")
def push(project_id: str, body: PushRequest):
    with _writing(project_id, files = False) as repo:
        return project_git.push(repo, body.branch, body.head, body.url)


@router.get("/account")
def account(project_id: str, read: bool = False):
    _owner_only()
    with _refusals():
        return github_sign_in.account(_root(project_id), read)


@router.post("/sign-in")
def sign_in(project_id: str, read: bool = False):
    _owner_only()
    with _refusals():
        return github_sign_in.sign_in(_root(project_id), read)


@router.delete("/sign-in")
def cancel_sign_in(project_id: str, read: bool = False):
    _owner_only()
    with _refusals():
        root = _root(project_id)
        github_sign_in.cancel(root)
        return github_sign_in.account(root, read)


@router.post("/fetch")
def fetch(project_id: str):
    with _writing(project_id, files = False) as repo:
        return project_git.fetch(repo)


@router.post("/pull")
def pull(project_id: str, body: PullRequest):
    with _writing(project_id) as repo:
        return project_git.pull(repo, body.branch)


@router.post("/update")
def update(project_id: str, body: UpdateRequest):
    with _writing(project_id) as repo:
        return project_git.update(repo, body.branch, body.head)


@router.post("/discard")
def discard(project_id: str, body: DiscardRequest):
    with _writing(project_id) as repo:
        return project_git.discard(repo, body.paths, body.head)


@router.post("/restore")
def restore(project_id: str, body: RestoreRequest):
    with _writing(project_id) as repo:
        return project_git.restore(repo, body.saved)


@router.get("/branches")
def list_branches(project_id: str, q: str = Query("", max_length = 200)):
    _owner_only()
    with _refusals():
        found = project_git.branches(_root(project_id), q)
        return {**found, "replying": _replying(project_id)}


@router.post("/switch")
def switch(project_id: str, body: SwitchRequest):
    with _writing(project_id) as repo:
        return project_git.switch(repo, body.name, body.create, body.remote)


@router.get("/log")
def log(
    project_id: str,
    skip: int = Query(0, ge = 0, le = 1_000_000),
    limit: int = Query(project_git.LOG_PAGE, ge = 1, le = project_git.LOG_MAX),
    q: str = Query("", max_length = 200),
    every: bool = False,
):
    with _refusals():
        return project_git.log(_root(project_id), skip, limit, q, every)


@router.get("/commits/{sha}")
def commit_changes(project_id: str, sha: str):
    with _refusals():
        return project_git.commit_changes(_root(project_id), sha)


@router.get("/commits/{sha}/diff")
def commit_file_diff(
    project_id: str,
    sha: str,
    path: str = Query(..., min_length = 1, max_length = 4096),
):
    with _refusals():
        return project_git.commit_file_diff(_root(project_id), sha, path)


@router.post("/draft")
def draft(project_id: str, body: DraftRequest):
    with _refusals():
        return {"text": project_git.draft(_root(project_id), body.paths)}


@router.post("/worktrees")
def open_worktree(project_id: str, body: WorktreeRequest):
    from core import chat_memory
    from routes.chat_history import _checked_project_folder, _project_out
    from storage import studio_db

    with _writing(project_id, files = False) as repo:
        source = studio_db.get_chat_project(project_id)
        made = project_git.add_worktree(repo, body.branch)
        path = made["path"]
        try:
            known = studio_db.find_chat_project_by_working_folder(path)
            if known is not None and studio_db.available_project_working_folder(known):
                return _project_out(known)
            folder = _checked_project_folder(path)
            if known is not None:
                return _project_out(studio_db.set_chat_project_working_folder(known["id"], *folder))
            now = int(time.time() * 1000)
            project = studio_db.upsert_chat_project(
                {
                    "id": str(uuid.uuid4()),
                    "name": f"{source['name']} ({body.branch})"[:200],
                    "instructions": source.get("instructions") or "",
                    "mcpServerIds": source.get("mcpServerIds"),
                    "skillChoices": source.get("skillChoices"),
                    "memoryMode": source.get("memoryMode") or "default",
                    "createdAt": now,
                    "updatedAt": now,
                },
                working_folder = folder,
            )
            chat_memory.copy_project(source["id"], project["id"])
            if source.get("sandboxWorkingFolder"):
                project = studio_db.update_chat_project(
                    project["id"], {"sandboxWorkingFolder": True}
                )
            return _project_out(project)
        except BaseException:
            if made["created"]:
                project_git.remove_worktree(
                    project_git.open_repo(path), body.branch if made["newBranch"] else None
                )
            raise


@router.delete("/worktree")
def remove_worktree(project_id: str):
    from core.inference import moved_chats
    from routes.chat_history import _project_out
    from storage import studio_db

    with _writing(project_id) as repo:
        if not studio_db.available_project_working_folder(studio_db.get_chat_project(project_id)):
            raise project_git.GitRefused("unsupported")
        if project_git._status(repo).files:
            raise project_git.GitRefused("worktree_dirty")
        saved = moved_chats.edits_outlive(repo.root, project_id)
        project_git.remove_worktree(repo)
        project = studio_db.set_chat_project_working_folder(project_id, None)
        return _project_out({**project, "savedEdits": saved})
