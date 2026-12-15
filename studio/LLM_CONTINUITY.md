# Resuming replies and asking questions

In a saved chat, an empty composer shows **Resume response** after the first
assistant reply. Text or attachments restore **Send**. The controls during
generation are unchanged.

Resume uses the current model, even if another model wrote the earlier reply.
If no model is selected, it opens the model picker and continues after loading.
Resume normally invokes the same action as **… → Continue response**, extending
the partial assistant reply without a new user message. Tool-bearing replies
that cannot use assistant prefill continue through an internal control prompt,
which is sent only to the model and does not appear as a user message. Existing
assistant messages and tool results are preserved. Exact token continuation
depends on the inference backend, as it does for the existing menu action.

Before resuming, Studio checks context capacity. Exact counting is used where
available; otherwise the check is an estimate and the backend still enforces its
context limit. A conversation near the limit offers **Compact and resume** when
the backend supports compaction, or **Choose model**. Speech-output models require
choosing a chat model before resuming.

Completed tool calls seed duplicate protection in the resumed tool loop.
Existing repeatable-tool rules still apply. A call without a recorded result is
replayed as having an unknown outcome, rather than silently discarded. In
particular, stopping generation cannot establish whether an external MCP action
completed. The agent is instructed to inspect state before retrying it.

## Question tool

Tool-capable models in saved Studio chats receive `request_user_input`. Each call
can contain one to five questions, each with two to eight suggested choices:

```json
{
  "questions": [
    {
      "question": "Which lighting should I use?",
      "options": ["Daylight", "Warm indoor lighting"]
    },
    {
      "question": "What should I name the scene?",
      "options": ["Snow globe", "Winter village"]
    }
  ],
  "wait": true
}
```

Studio always provides a custom answer field and **Skip**. Choices are submitted
only with **Send** (one question) or **Send all** (a batch); a highlighted choice
is not an answer. Ctrl/Cmd+Enter submits from the answer field when the batch is
complete. **Next** and **Skip** stage local answers; nothing is sent until every
question is answered or skipped and the final **Send** or **Send all** is pressed.
The entire batch is committed atomically and its popup is then removed. Before
submission, previous/next navigation permits changes. Minimize hides the panel
without answering or skipping.
The panel inherits the configured theme and appearance settings.

- `wait: true` waits for every question in the batch to be answered or skipped.
  Stopping generation interrupts the wait but leaves unanswered questions saved.
- `wait: false` returns immediately so the agent can do independent work.
  Answers enter the context before the next model call, ahead of ordinary queued
  prompts. If the current reply finishes first, submitting an answer continues
  the conversation using the current model.

Questions and answers are stored in the account's `studio.db`, scoped to the
chat, and deleted with that chat. Answers cannot overwrite an already submitted
answer; identical retries are accepted. Skipped questions remain editable in the
pager until the final batch submission. Unanswered questions survive refreshes,
model changes, and backend restarts. Incognito chats do not persist questions.

Storage retains answer history and distinguishes submitted answers from
answers included in an agent context; completed batches are hidden from the panel. Up to twenty questions can be pending at
once. New answers are delivered before context fitting and acknowledged by their exact
IDs. Ordinary follow-up prompts do not reintroduce previously delivered answers.
Explicit work Resume and native Continue response recover the twenty most recent
answers from storage. Native continuation keeps the assistant prefill last.

The controls use Studio's translation catalogs in every supported locale, including
accessible labels and errors. Model-provided questions, choices and user answers
remain unchanged. Ctrl/Cmd+Enter does not submit during IME composition.

## Validation

The initial December 12 review used upstream `3846f1cc5c`; after upstream advanced,
the final review refreshed and merged `9d426192b1` on December 13.
Testing ran on Windows 11 AMD64, Node 24.17.0, npm 11.13.0, Python 3.13.10,
pytest 9.1.1, and the installed Microsoft Edge through Playwright 1.66.0.
These are automated fixture checks, not a live model or Desktop inference run.
The author separately reports manual testing using llama.cpp in Studio Desktop.

### Coverage

| Test | Behavior checked |
| --- | --- |
| `frontend/tests/resume-conversation.test.ts` | Tool receipts without changing saved history, interrupted reasoning, unknown outcomes, capacity headroom, speech-only exclusion and supported compaction backends. |
| `frontend/tests/agent-question-locales.test.ts` | Real catalog loading and progress interpolation in all 25 locales; separate Send/Send all and accessible custom-answer labels. |
| `../tests/studio/playwright_agent_questions.py` | Actual React components and assistant-ui runtime: local drafts, custom answers, editable Skip, previous/next, atomic request payload, one-question Send, completed-panel dismissal, reload persistence, separate pending batches, async answer delivery with/without a running agent, received-answer suppression, polling, keyboard/IME, model picking, work-resume flags and history, native Continue response acceptance without a fallback run, speech exclusion, unsupported compaction, German/Arabic, light/dark surfaces and RTL. API responses and generation are recorders. |
| `backend/tests/test_user_questions.py` | SQLite persistence, blocking/async questions, cancellation, complete-batch validation, rollback on conflicts, first-answer-wins, chat scoping/deletion, answer snapshots and one-time delivery, resume duplicate writes/read invalidation, prefill ordering and recovery of received answers. |
| `backend/tests/test_tool_loop_controller.py`, `test_studio_tool_loop.py` | Existing tool approval, repeat protection, result fitting/spilling, cancellation and streaming loop behavior. |

The request-context regression executes the real request branch with a message
stand-in, without importing inference engines. Before the native-recovery fix,
the continuation case failed and the ordinary-turn case passed; afterward both
pass. This avoids claiming a GPU/provider integration test from a mocked model.

### Commands and results

Run frontend commands from `studio/frontend` and backend commands from the
repository root. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` was set for the Python runs.
A fresh review-local `--basetemp` was needed for filesystem tests: the shared
Windows pytest directory denied access on both upstream and this branch.

- `npm test` on final upstream `9d426192b1`: **19,142 passed, 11 skipped, 1 failed** (19,154 total), 966.7 seconds. The failure is `Forget returns a new chat's forgotten sliders to the model's own` in `thread-scoped-sampling-simulation.test.ts` (saved `topK`: 33 instead of 17). That test and its sampling implementation were not modified by this PR. The same failure appeared in an earlier exploratory run; the earlier complete run against `3846f1cc5c` passed 19,031 tests with 11 skipped. The latest isolated branch/upstream comparison reproduced the same failure on both trees; a full-suite pass on the refreshed tree is not claimed.
- `node --experimental-strip-types --test tests/thread-scoped-sampling-simulation.test.ts`: **46 passed, 1 failed, 0 skipped** on both the refreshed branch (147.0 seconds) and clean upstream `9d426192b1` (147.7 seconds), with the identical saved-`topK` mismatch. This confirms the remaining failure is inherited from upstream. No sampling code was changed.
- `npm run build`, `npm run typecheck`, `npm run i18n:check:strict`,
  `npm run bundle:check`: passed. Strict locale parity reported zero missing keys.
- `npx eslint src/features/chat/components/resume-conversation.tsx src/features/chat/components/user-questions.tsx tests/agent-question-locales.test.ts tests/fixtures/agent-questions/main.tsx tests/fixtures/agent-questions/vite.config.ts`: passed.
- `python -B -m pytest --noconftest -p no:cacheprovider --basetemp <fresh-review-directory> studio/backend/tests/test_user_questions.py studio/backend/tests/test_tool_loop_controller.py studio/backend/tests/test_studio_tool_loop.py -q`: **222 passed** on the refreshed upstream-based tree. The two existing tool-loop suites on clean upstream gave **192 passed** under the same permissions and a separate fresh temporary directory.
- `python -B -m pytest --noconftest -p no:cacheprovider studio/backend/tests/test_user_questions.py -k request_recovers -q` before the fix: **1 failed, 1 passed, 28 deselected**. The complete question suite after the fix: **30 passed**.
- `python tests/studio/playwright_agent_questions.py`: **passed**, Edge 159.0.4402.55, no page errors. The browser fixture owns Vite startup/shutdown. Locally, `PW_CHROMIUM_EXECUTABLE` selected the installed Edge; `PW_QUESTION_FIXTURE_URL` optionally reused an already running isolated fixture. The normal command is registered in frontend CI. The check was rerun successfully after merging the refreshed upstream.
- `python scripts/run_ruff_format.py studio/backend/routes/inference.py studio/backend/tests/test_user_questions.py tests/studio/playwright_agent_questions.py`: passed with repository-pinned ruff-unsloth 0.6.9.post1.
- `python -m ruff check studio/backend/core/inference/user_questions.py studio/backend/core/inference/resume_history.py studio/backend/core/inference/tool_loop_controller.py studio/backend/routes/user_questions.py studio/backend/routes/inference.py studio/backend/tests/test_user_questions.py tests/studio/playwright_agent_questions.py`: passed.
- `npx biome format src/features/chat/components/resume-conversation.tsx src/features/chat/components/user-questions.tsx tests/agent-question-locales.test.ts tests/fixtures/agent-questions/main.tsx tests/fixtures/agent-questions/vite.config.ts`: passed. `npx biome format --write src/features/chat/utils/resume-conversation.ts tests/resume-conversation.test.ts tests/vite-test-isolation.test.ts` also formatted the existing small PR files; their focused regression run passed all 43 tests. Only the added locale blocks were formatted; unrelated large chat files and catalog content were not reformatted.
- `npx eslint "src/i18n/locales/*.ts"`: passed. The two large integration files (`thread.tsx`, `chat-adapter.ts`) were also linted and compared with clean upstream; 85 and 21 diagnostics respectively on both the refreshed branch and clean upstream, with no additional diagnostic signatures (rule and message summary). These inherited failures are separate from the passing new-feature lint results.
- Full backend attempt: `python -u -B -m pytest studio/backend/tests -q -rs --tb=short`, under a 600-second process guard. It did not complete; no full-suite passing count is claimed. Clean upstream collection (`python -B -m pytest studio/backend/tests --collect-only -q`) also timed out after 120 seconds.

### Limits

No assistant-run live llama.cpp, MLX, Transformers, cloud-provider, GPU or native
Desktop inference matrix was performed during this review. Browser tests use
real components with controlled API responses and a recorder adapter. The author's
llama.cpp Desktop testing is separate evidence. No screen-reader or real mobile
hardware testing was performed. Translations were machine-assisted and should
receive native-language review; catalog shape/interpolation checks do not certify
translation quality. Existing source-pattern regression checks remain alongside
the behavioral tests where they protect request wiring.

Exact token continuation remains backend-dependent. After a disconnected external
tool call, Studio cannot know whether a write completed; it preserves the unknown
outcome and instructs the model to inspect state before retrying. This is not an
exactly-once guarantee for arbitrary external tools. Plain Transformers and
unsupported local configurations offer model selection instead of unsupported
compaction. Incognito chats do not receive the persistent question tool.

## December 15 review fixes

Answers are staged for delivery while preparing requests and running tools. They
are marked received only after a successful non-streaming response or successful
stream completion. Validation errors, provider/HTTP errors, error SSE frames,
cancellation and incomplete streams leave answers available for a retry. Delivery
state is scoped to each request and follows the existing worker context; assistant
prefill ordering and ordinary-turn deduplication are unchanged.

An accepted answer submission dismisses its batch immediately. Failed refreshes
keep the automatic-resume intent; every successful poll can finish it once the
agent is idle. Older overlapping polls cannot restore the submitted batch. A
received answer does not trigger a second agent turn.

Resume tolerates a missing questions endpoint (404, 405 or 501) on older servers
and continues its normal context-capacity check. Other HTTP failures still block
that check. Completed reads with quoted or escaped filenames can run again after
edits; shell substitutions, pipelines, redirects and interrupted writes remain
protected against automatic repetition.

Verification used PR head `7f6aa34344` with the fixes applied, on the Windows/Node/
Python/Edge environment above. No additional live-model testing was performed.

- The same three-file backend command above: **244 passed**, 41.36 seconds,
  including the real request-context injection branch followed by failed validation,
  JSON/HTTP/SSE errors, partial streams, cancellation, split UTF-8/CRLF frames,
  successful JSON/async-iterator/async-iterable delivery, chat isolation, quoted
  reads and shell-effect exclusions.
- With only `ToolLoopController` replaced in memory by the pre-fix version from
  `7f6aa34344`, `-k 'failed_inference or resume_reads_are_invalidated'` on the new
  question tests (before the extra async-iterable case): **13 failed, 1 passed,
  37 deselected**. This is a component
  before/after check, not a whole-branch or GPU inference run.
- `python tests/studio/playwright_agent_questions.py`: **passed**, no page errors.
  Added two failed refreshes after an idle submission and at a running-to-idle
  transition, one POST/one resume after recovery, 404/405/501 compatibility and
  continued rejection of a transient 503. The reload check waits for the fixture
  to mount before asserting that no new resume was requested.
- The four-file focused Node command above: **43 passed**. Production build,
  type checking, strict i18n and bundle budget passed. Targeted ESLint, Biome,
  Python Ruff and repository-pinned Python formatting passed on the changed files.
- Full suites were not repeated for this focused follow-up. The earlier full-run
  counts and inherited upstream/environmental limitations above remain historical
  results, rather than claims about a new full-suite run.

### Saved-chat compatibility follow-up

The [saved-chat CI reproduction](https://github.com/Imagineer99/unsloth/actions/runs/49639455635)
found that the new question-only allowlist narrowed the existing `--enable-tools`
catalog. That opt-in now preserves the forced default catalog; other explicit
allowlists keep their existing meaning. Questions additionally require their name
in `enabled_tools`, a saved chat, and a UI event channel. Older clients that omit
the allowlist no longer receive questions they cannot answer.

Delivery receipts now include the exact answer text and Skip state from the prompt
snapshot. The acknowledgement updates only a matching stored answer. Editing a
skipped answer before staging or while a response is streaming leaves the new
answer undelivered, ready for the next request.

Verification against PR head `4da6d821c9` with these changes:

- The same three-file backend command above passed **294 tests**. Added a 48-case
  catalog matrix covering forced/on/off policies, explicit allowlists, saved chats
  and UI channels, plus both answer-edit race timings. The parsed production
  selection branches are shared across the matrix to avoid repeated AST work.
- Lee's exact `probe.py` and `check.py` were fetched from workflow revision
  `516070d023`. The current probe, checked against the recorded baseline catalog
  from his CI log, reports **Missing forced defaults: []** and **Legacy offered
  interactive question: False**. This was a local replay, not a new GitHub CI run.
- Python Ruff, repository-pinned formatting, and `git diff --check` passed.
  No frontend files changed. Full suites and live-model tests were not repeated
  for this backend-only follow-up.
