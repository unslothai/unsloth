# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "studio" / "frontend" / "src"


def source(path: str) -> str:
    return (FRONTEND / path).read_text(encoding = "utf-8")


def test_research_api_is_isolated_and_cursor_based() -> None:
    api = source("features/chat/api/research-api.ts")
    store = source("features/chat/stores/research-run-store.ts")
    assert 'authFetch("/api/chat/research-runs"' in api
    assert "authFetch(`/api/chat/research-runs/active?${query}`)" in api
    assert "const { runs, hasRun }" in api
    assert "runs.at(-1) ?? null" in api
    assert "getResearchThreadState" in api
    assert "/events?after=${Math.max(0, after)}" in api
    # POST, not GET: proxies that buffer a streamed GET leave the activity panel empty.
    assert 'method: "POST", headers: { accept: "text/event-stream" }' in api
    assert "export async function* followResearchRun" in api
    assert "Math.min(8_000, 500 * 2 ** (failures - 1))" in api
    assert "for await (const event of streamResearchEvents" in api
    assert 'source: "event"' in api
    assert "fresh.report !== currentRun.report" in api
    assert "await waitForReconnect(" in api
    assert "while (!(run || signal?.aborted))" in api
    assert "isPermanentResearchError(error)" in api
    assert 'yield { run, source: "snapshot" }' in api
    assert "event.id <= pending.event.id" in store
    assert "ensureResearchRunFollowed(run.id, run);" in store
    assert "export async function* watchResearchRun" in store
    assert re.search(
        r'export const cancelResearchRun = \([^)]*\) =>\s*mutate\(\s*id,[^;]*"cancel"'
        r"[^;]*`cancel\?expected_attempt=\$\{expectedAttempt\}`",
        api,
    )
    assert re.search(
        r"export const cancelResearchHandoff = \([^)]*\) =>\s*mutate\(\s*id,\s*"
        r"`cancel\?expected_attempt=\$\{attempt\}&original_attempt_only=true`",
        api,
    )
    # Retry carries the current time budget and website access (#11837).
    assert re.search(r'mutate\(\s*id,\s*"retry",', api)
    assert 'mutate(id, "approve", { planRevision, planHash })' in api
    assert "JSON.stringify({ plan, expectedRevision })" in api


def test_research_mode_is_single_chat_and_detaches_without_cancel() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")

    inference_request = source("features/chat/research-inference-request.ts")
    thread = source("components/assistant-ui/thread.tsx")
    assert "runtime.deepResearchEnabled" in adapter
    assert "!options.pairId" in adapter
    assert 'options.modelType === "base"' in adapter
    assert "cancelResearchRun(run.id)" not in adapter
    assert "createResearchRun" in adapter
    assert "await saveStoredChatMessage({" in adapter
    assert "unstable_assistantMessageId," in adapter
    assert "if (!unstable_assistantMessageId)" in adapter
    assert "assistantMessageId: unstable_assistantMessageId" in adapter
    assert "watchResearchRun(createdRun.id" in adapter
    assert "followResearchRun" not in adapter
    assert "inferenceRequest" in adapter
    assert "Number.isFinite(input.temperature)" in inference_request
    assert "Number.isFinite(input.topP)" in inference_request
    assert "Number.isFinite(input.maxTokens)" in inference_request
    assert "Math.min(8192, Math.floor(input.maxTokens))" in inference_request
    assert '{ type: "text" as const, text: report }' in adapter
    # Yields are deduped by status, or every delta drives an autosave the server rejects.
    assert "run.status === yieldedStatus" in adapter
    # Per-run controller, so one chat's Stop cannot abort a sibling streaming in the background.
    assert "if (runSignal.aborted) return" in adapter
    # The run starts off the tool events, never off the toggle alone.
    assert "deep_research_armed: true" in adapter
    assert 'toolEvent.tool_name === "deep_research"' in adapter
    assert "readDeepResearchToolEvent(deepResearchHandoff, toolEvent)" in adapter
    assert "if (deepResearchHandoff.question !== null && !runSignal.aborted)" in adapter
    assert 'yield* startDeepResearch("")' not in adapter
    # Armed research must request the tool loop on the external body, or the tool is never offered.
    assert "projectRagEnabled ||" in adapter
    assert "deepResearchArmed)" in adapter
    research = adapter.split("const startDeepResearch = async function*", 1)[1].split(
        "const sandboxSessionId", 1
    )[0]
    assert "await resolveQueuedEmptyLocalModel(transitionSignal)" in research
    assert "queuedEmptyModelRuntime = resolution.modelRuntime" in research
    assert "signal: researchFollowController.signal" in adapter
    assert "beginExternalResearchFollow(" in adapter
    assert "ragScope" in adapter
    assert "const projectRagEnabled = researchProjectId" in adapter
    assert "runtime.ragEnabled || projectRagEnabled" in adapter
    submit = thread.split("const handleSubmit = useCallback", 1)[1].split("const stopQueue", 1)[0]
    assert "if (isResearchActive)" in submit
    assert "event.preventDefault()" in submit
    settings = adapter.split("async function deepResearchRunSettings(", 1)[1].split("\n}\n", 1)[0]
    assert re.search(r"runtime\.ragEnabled\s*\?\s*\{\s*thread_id:\s*threadId\s*\}", settings)
    assert re.search(r"deepResearchRunSettings\(\s*runtime,\s*resolvedThreadId,", adapter)
    message_error = thread.split("const MessageError: FC = () =>", 1)[1].split(
        "const GeneratingIndicator", 1
    )[0]
    assert "useThreadResearchActive()" in message_error
    assert "!researchRunId && !researchActive" in message_error
    create_block = adapter.split("createdRun = await createResearchRun({", 1)[1].split("});", 1)[0]
    assert "modelId:" not in create_block
    assert "prompt," not in create_block
    assert "...researchSettings" in create_block
    assert "instructions: researchInstructions" in settings
    assert "resolveChatInstructions" in adapter


def test_research_handoff_transition_honors_the_original_run_stop() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    research = adapter.split("const startDeepResearch = async function*", 1)[1].split(
        "const deepResearchHandoff = newDeepResearchHandoff();", 1
    )[0]

    assert "transitionSignal: AbortSignal = abortSignal" in research
    assert "await waitForModelReady(transitionSignal)" in research
    assert "await resolveQueuedEmptyLocalModel(transitionSignal)" in research
    registered = research.index(
        "runtime.registerThreadServerCancel(threadKey, researchServerCancel);"
    )
    assert research.rfind("if (transitionSignal.aborted) return;", 0, registered) >= 0
    assert adapter.count("startDeepResearch(deepResearchHandoff.question, runSignal)") == 2


def test_research_reasoning_effort_is_clamped_to_the_loaded_model() -> None:
    # llama.cpp drops a level the model lacks, so this must share local chat's helper and levels.
    adapter = source("features/chat/api/chat-adapter.ts")
    inference_request = source("features/chat/research-inference-request.ts")
    assert "buildResearchInferenceRequest({" in adapter
    assert "request.reasoningEffort = input.reasoningEffort;" not in inference_request
    assert "request.reasoningEffort = input.clampReasoningEffort(" in inference_request
    assert "input.reasoningEffortLevels," in inference_request
    assert "const localReasoningEffort = clampReasoningEffortToLevels(" in adapter


def test_research_presave_keeps_the_follow_up_parent() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    presave = adapter.split("const userMessage =", 1)[1].split(
        "const createdRun = await createResearchRun({", 1
    )[0]

    assert "const userMessageIndex = rawMessages.indexOf(userMessage);" in presave
    assert "const userMessageParentId =" in presave
    assert "userMessageIndex > 0 ? rawMessages[userMessageIndex - 1]!.id : null" in presave
    # A stored null is an edited root; `??` would reparent it under the predecessor.
    assert "storedUserMessage && storedUserMessage.parentId !== undefined" in presave
    assert "? storedUserMessage.parentId" in presave
    assert ": userMessageParentId," in presave
    assert "parentId: storedUserMessage?.parentId ?? userMessageParentId" not in presave
    assert "parentId: storedUserMessage?.parentId ?? null" not in presave


def test_research_metadata_and_server_merge_are_persisted() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    runtime = source("features/chat/runtime-provider.tsx")
    assert "researchRunId: run.id" in adapter
    assert "serverManaged: true" in adapter
    assert re.search(r"getResearchThreadState\(\s*remoteId,?\s*\)", runtime)
    assert "preserveServerManaged" in runtime
    assert "sameResearchRun" in runtime
    assert "existingRevision > incomingRevision" in runtime
    assert "const userMessage = [...messages]" in runtime
    assert '.find((message) => message.role === "user")' in runtime
    assert "pendingRunStartReadyByMessageId.get(userMessage.id)" in runtime


def test_research_presentation_is_integrated() -> None:
    thread = source("components/assistant-ui/thread.tsx")
    page = source("features/chat/chat-page.tsx")
    chat_index = source("features/chat/index.ts")
    store = source("features/chat/stores/chat-runtime-store.ts")
    activity = source("features/chat/components/research-activity-panel.tsx")
    message = source("features/chat/components/research-message.tsx")
    markdown_preview = source("components/markdown/markdown-preview.tsx")
    safe_markdown_url = source("lib/safe-markdown-url.ts")
    coordinator = source("features/chat/stores/research-run-store.ts")
    assert "DeepResearchComposerButton" in thread
    assert 't("settings.chat.menu.deepResearch")' in thread
    research_gate = thread.split("const researchDisabled =", 1)[1].split(";", 1)[0]
    assert "!modelLoaded" not in research_gate
    assert re.search(r"modelLoaded\s*&&\s*!externalSelection\s*&&\s*!supportsTools", research_gate)
    assert "<ResearchMessage />" in thread
    assert "if (researchRunId) return null" in thread
    assert "!researchRunId &&" in thread
    # Research messages have no Delete, so the hook reports hidden; the Delete component moved
    # between bar, More-menu (ref 12735) and bar (ref 13615), so it is found via its hook.
    delete_hook = thread.split("function useDeleteMessage()", 1)[1].split("\n}\n", 1)[0]
    assert re.search(
        r"hidden:\s*Boolean\(\s*researchRunId\s*\|\|\s*ownsResearchMessage\s*\)", delete_hook
    )
    delete_controls = {
        name: body
        for name, body in re.findall(
            r"^const (\w+): FC = \(\) => \{\n([\s\S]*?)\n\};\n", thread, re.M
        )
        if "useDeleteMessage()" in body
    }
    assert delete_controls, "no thread.tsx component renders Delete through useDeleteMessage()"
    for name, body in delete_controls.items():
        assert re.search(
            r"if\s*\(\s*hidden\s*\)\s*\{?\s*return null", body
        ), f"{name} renders Delete without the research-message gate"
    assert "ResearchMessageRunIdContext = createContext<string | null>(null)" in thread
    assert "researchReplyOwnsRun(boundResearchAssistantMessageId, messageId)" in thread
    assert "<ResearchMessageRunIdContext.Provider value={researchRunId}>" in thread
    assert "useContext(ResearchMessageRunIdContext)" in thread
    owners = source("components/assistant-ui/research-reply-owners.ts")
    assert "researchReplyOwners(" in thread
    assert "() => aui.thread().export().messages" in thread
    # An empty run id still means "no research reply".
    assert "Boolean(getResearchRunId(metadata))" in thread
    assert "isResearchReply(message.metadata)" in owners
    assert "owners.add(parentId)" in owners
    user_actions = thread.split("const UserActionBar: FC", 1)[1].split("const EditComposer:", 1)[0]
    assert "!ownsResearchMessage &&" in user_actions
    assert "<ActionBarPrimitive.Edit" in user_actions
    message_error = thread.split("const MessageError: FC = () =>", 1)[1].split(
        "const GeneratingIndicator:", 1
    )[0]
    assert "!researchRunId &&" in message_error
    # The panel is a side panel tab since #24570; the narrow layout keeps its sheet.
    surfaces = source("features/chat/workspace-surfaces.tsx")
    research_surface = surfaces.split('registerSurface("research", {', 1)[1].split("\n});\n", 1)[0]
    assert "<ResearchActivityPanel" in research_surface
    assert "key={entry.runId}" in research_surface
    assert 'openSurface({ surface: "research", runId: openResearchRunId })' in page
    assert "ResearchActivitySheet" in page
    assert "ResearchActivityPanel" in chat_index
    assert 'role="log"' in activity
    assert "Review the research plan" in activity
    assert "Start research" in activity
    assert "cancelResearchRun" in thread
    assert "Stop research" not in activity
    assert "retryResearchRun" in activity
    assert "Deep research completed" in message
    empty_fallback = message.split("if (!run) {", 1)[1].split("if (run.status", 1)[0]
    assert (
        empty_fallback.index("if (fallbackText.trim())")
        < empty_fallback.index("if (!ownsRun)")
        < empty_fallback.index("Loading research…")
    )
    assert "return null;" in empty_fallback
    assert "<DocumentSourcesGroup" in message
    assert "urlTransform={safeMarkdownUrl}" in markdown_preview
    assert 'node.tagName !== "img"' in safe_markdown_url
    assert "ensureResearchRunFollowed" in coordinator
    assert "reasoning.updated" in coordinator
    assert "source.added" in coordinator
    assert 'activity.state === "running"' in coordinator
    assert "terminalState" in coordinator
    assert "event.data.resumed" in coordinator
    assert "next.splice(index, 1)" in coordinator
    assert 'event.event === "run.completed"' in coordinator
    assert "compactReplayUpdates" in coordinator
    assert "hydrateResearchReplay" in coordinator
    assert "replayThroughSeq" in coordinator
    assert "needsCatchup" in source("features/chat/api/research-api.ts")
    assert "Restoring research activity" in activity
    assert "useLayoutEffect" in activity
    assert "CollapsibleTrigger" in activity
    assert "activity.sources?.map" in activity
    assert "activityOpenByRunId" in coordinator
    assert "initializeActivityOpenState" not in coordinator
    assert "setActivityOpen(runId, activity.id, nextOpen)" in activity
    assert "open={open}" in activity
    assert "planReviewByRunId" in coordinator
    assert "setPlanReviewDraft" in coordinator
    assert "useResearchActivityScroll" in activity
    assert "MutationObserver" in activity
    assert "[overflow-anchor:none]" in activity
    assert 'behavior: "smooth"' not in activity
    # Off WebKitGTK the panel collapses with the browser; WebKitGTK keeps it registered (#16854). The editor
    # preview (#22785) and research (#24570) are browser tabs, so the browser panel alone decides.
    assert "collapsible={IMMEDIATE_CONTEXT_PANEL || showBrowserPanel}" in page
    assert "showEditorPreview" not in page
    assert "(!artifactLayoutActive || browserFullView) &&" in page
    assert '? "30%"' in page
    assert '? "70%"' in page
    assert "effectiveDeepResearchEnabled ? (" in thread
    assert "replayFrom: session?.lastAppliedSeq ?? 0" in coordinator
    assert "loadBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false)" in store
    checkpoint_update = store.split("setCheckpoint: (modelId, ggufVariant, options) =>", 1)[
        1
    ].split("setActiveThreadId:", 1)[0]
    assert "saveBool(CHAT_DEEP_RESEARCH_ENABLED_KEY" not in checkpoint_update
    # Since ref 8686 a chat-scoped override precedes the global read, so the read must stay per
    # call: toggling deep research re-resolves permission from the chat or the persisted global;
    # scoped to the setter because a whole-file match would hit the initial-state constant.
    deep_research_update = store.split(
        "setDeepResearchEnabled: (deepResearchEnabled, options) =>", 1
    )[1].split("setResearchWebsitePolicy:", 1)[0]
    # Since #24061 the setter (and cross-tab received edits) builds the state change through
    # pillChange; accept the resolution inline in the setter or in that helper's enable branch.
    resolution_sites = [deep_research_update]
    if re.search(
        r"pillChange\(\s*state\s*,\s*[\"']deepResearchEnabled[\"']\s*,\s*deepResearchEnabled\s*\)",
        deep_research_update,
    ):
        helper = store.split("\nfunction pillChange(", 1)[1].split("\n}\n", 1)[0]
        enable_branch = re.search(
            r"if\s*\(\s*deepResearchEnabled\s*\)\s*\{([\s\S]*?)\n  \}\n", helper
        )
        assert enable_branch, "pillChange has no deep research enable branch"
        resolution_sites.append(enable_branch.group(1))
    resolving = [
        site
        for site in resolution_sites
        if re.search(
            r"const\s+permissionMode\s*=\s*threadScopedOverride\(\s*[\"']permissionMode[\"']\s*\)"
            r"\s*\?\?\s*loadPermissionMode\(\)",
            site,
        )
    ]
    assert resolving, (
        "toggling deep research must re-resolve permissionMode from the chat's own level "
        "falling back to the persisted global"
    )
    assert any("permissionMode," in site for site in resolving)


def test_research_plan_and_status_contract() -> None:
    types = source("features/chat/types/research.ts")
    assert '| "queued"' in types
    assert '| "cancelling"' in types
    assert "title: string;" in types
    assert "query: string;" in types
    assert "position: number;" in types
    assert "createdAt: number;" in types
    assert "planRevision: number;" in types
    assert "planHash: string | null;" in types


def test_research_website_limits_are_configurable_and_sent_with_each_run() -> None:
    component = source("features/chat/components/deep-research-composer-button.tsx")
    thread = source("components/assistant-ui/thread.tsx")
    store = source("features/chat/stores/chat-runtime-store.ts")
    adapter = source("features/chat/api/chat-adapter.ts")

    assert 'label="Allow only"' in component
    assert 'label="Always block"' in component
    assert "their subdomains" in component
    assert "<DialogTitle>Deep research</DialogTitle>" in component
    assert "DeepResearchWebsiteAccessDialog" in thread
    assert "researchWebsitePolicy" in store
    assert "CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY" in store
    assert "websitePolicy:" in adapter
    assert "allowedDomains" in adapter and "blockedDomains" in adapter


def test_research_is_one_shot_per_thread_without_disabling_normal_chat() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    runtime = source("features/chat/runtime-provider.tsx")
    thread = source("components/assistant-ui/thread.tsx")
    coordinator = source("features/chat/stores/research-run-store.ts")

    assert "claimedThreadIds" in coordinator
    assert "setThreadClaimed" in coordinator
    assert "researchThreadState.hasRun" in runtime
    assert "threadAlreadyResearched" in adapter
    assert "runtime.setDeepResearchEnabled(false, { remember: false })" in adapter
    assert "effectiveDeepResearchEnabled" in thread
    # A side chat (#24570) has no research either.
    assert re.search(r"const researchOff = researchUsed \|\| inSideChat;", thread)
    assert "researchAvailable={!researchOff}" in thread
    # #13679: the + menu is a keyed list.
    assert "deepResearch: researchAvailable ? (" in thread
    assert "setToolsEnabled" in thread
    assert 't("settings.chat.menu.webSearch")' in thread


def test_settled_terminal_research_never_stays_disconnected() -> None:
    coordinator = source("features/chat/stores/research-run-store.ts")
    activity = source("features/chat/components/research-activity-panel.tsx")

    assert "function isSettledResearchRun" in coordinator
    assert 'connection: settled ? "idle"' in coordinator
    assert "error: settled ? null" in coordinator
    assert 'state.setFollowing(runId, false, "idle")' in coordinator
    assert "!isSettledResearchRun(run, session.lastAppliedSeq)" in activity


def test_replayed_history_never_borrows_another_attempts_step_result() -> None:
    # A retry keeps the old attempt's events, so matching steps by position alone shows the
    # newest attempt's evidence in the older one.
    coordinator = source("features/chat/stores/research-run-store.ts")

    assert "const snapshotIsSameAttempt = attempt === (event.run.retryCount ?? 0);" in coordinator
    assert "const snapshot = snapshotIsSameAttempt" in coordinator
    assert "? event.run.steps.find((step) => step.position === stepPosition)" in coordinator
    assert "snapshot?.result?.evidenceSources ?? activity.evidenceSources," in coordinator
    assert "excerpt: snapshot?.result?.excerpt ?? activity.excerpt," in coordinator
    resumed_gate = coordinator.split('event.event === "run.started" &&', 1)[1].split("{", 1)[0]
    assert "event.data.resumed" in resumed_gate
    assert "snapshotIsSameAttempt" in resumed_gate


def test_research_stop_is_prompt_only_and_deduplicated() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    thread = source("components/assistant-ui/thread.tsx")
    activity = source("features/chat/components/research-activity-panel.tsx")

    assert "stoppingResearchRunIdRef" in thread
    # The composer selects the run status, not the run object, so deltas do not re-render it.
    assert 'activeResearchRunStatus === "cancelling"' in thread
    assert 'aria-label={researchStopping ? t("chatComposer.stoppingResearch")' in thread
    assert "cancelResearchRun" not in activity
    assert "Stop research" not in activity
    assert "abortSignal.reason as { detach?: boolean }" in adapter
    assert re.search(
        r"if \(!detached\) \{\s*try \{\s*ingestResearchUpdate\(\s*await cancelResearchHandoff\(\s*createdRun\.id,\s*researchAttempt\s*\)",
        adapter,
    )


def test_the_handoff_is_keyed_on_the_result_the_backend_writes() -> None:
    """The handoff keys on the backend's result, since tool_end also fires for denied or skipped calls."""
    helper = source("features/chat/utils/deep-research-handoff.ts")
    tools = (ROOT / "studio" / "backend" / "core" / "inference" / "tools.py").read_text(
        encoding = "utf-8"
    )
    marker = re.search(r'DEEP_RESEARCH_STARTED_MARKER = "([^"]+)"', tools)
    assert marker is not None
    assert f'DEEP_RESEARCH_STARTED_MARKER = "{marker.group(1)}"' in helper
    assert "result.startsWith(DEEP_RESEARCH_STARTED_MARKER)" in helper
    # A gated call keeps its Allow / Deny card, or the turn hangs on a verdict never asked.
    assert "if (event.awaiting_confirmation === true) {\n      return false;" in helper

    # The clamp is the endpoint's own limit; a longer question 422s the whole handoff.
    routes = (ROOT / "studio" / "backend" / "routes" / "research_runs.py").read_text(
        encoding = "utf-8"
    )
    max_length = re.search(
        r"question: str \| None = Field\(default = None, max_length = ([\d_]+)\)", routes
    )
    assert max_length is not None
    limit = int(max_length.group(1).replace("_", ""))
    assert f"DEEP_RESEARCH_QUESTION_MAX_CHARS = {limit}" in helper


def test_the_handoff_uses_the_turn_that_asked_for_it() -> None:
    """The handoff must use the turn that asked for it, not the model selected since, which may lack
    tools."""
    adapter = source("features/chat/api/chat-adapter.ts")
    research = adapter.split("const startDeepResearch = async function*", 1)[1].split(
        "const deepResearchHandoff = newDeepResearchHandoff();", 1
    )[0]
    assert "const sendTimeRuntime = runtime;" in research
    assert "withResolvedModel(sendTimeRuntime)" in research
    assert "useChatRuntimeStore.getState()" not in research


def test_a_local_model_without_tools_cannot_consume_research_without_classifying() -> None:
    adapter = source("features/chat/api/chat-adapter.ts")
    fallback = adapter.split("if (\n        deepResearchArmed &&", 1)[1].split(
        "      const ragProjectId = await resolveProjectId(", 1
    )[0]

    assert "!supportsTools" in fallback
    assert "!isExternalModelId(params.checkpoint)" in fallback
    assert "deepResearchArmed = false" in fallback
    assert "runtime.setDeepResearchEnabled(false, { remember: false })" in fallback
    assert "yield* startDeepResearch" not in fallback


def test_a_tool_that_ran_starts_its_run_even_if_the_reply_never_finished() -> None:
    """The acknowledgement can error, time out or drop; the run it announced is still owed."""
    adapter = source("features/chat/api/chat-adapter.ts")
    stream_error = adapter.split("} catch (streamError) {", 1)[1].split("throw streamError;", 1)[0]
    assert "deepResearchHandoff.question !== null && !runSignal.aborted" in stream_error
    assert "yield* startDeepResearch(deepResearchHandoff.question, runSignal)" in stream_error
    assert "if (deepResearchHandoff.question !== null) break;" in adapter
