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
only with **Send all**; a highlighted choice is not an answer. Ctrl/Cmd+Enter submits
from the answer field when the batch is complete. **Next** and **Skip** stage local
answers; nothing is sent until every question is answered or skipped and
**Send all** is pressed. The entire batch is committed atomically and its popup
is then removed. Before submission, previous/next navigation permits changes. Minimize hides the panel without answering or skipping.
The panel inherits the configured theme and appearance settings.

- `wait: true` waits for every question in the batch to be answered or skipped.
  Stopping generation interrupts the wait but leaves unanswered questions saved.
- `wait: false` returns immediately so the agent can do independent work.
  Answers enter the context before the next model call, ahead of ordinary queued
  prompts. If the current reply finishes first, submitting an answer continues
  the conversation using the current model.

Questions and answers are stored in the account's `studio.db`, scoped to the
chat, and deleted with that chat. Answers cannot overwrite an already submitted
answer; identical retries are accepted. Skipped questions remain editable in the pager until the final batch submission. Unanswered questions survive refreshes,
model changes, and backend restarts. Incognito chats do not persist questions.

The panel retains answer history and distinguishes submitted answers from
answers included in an agent context. Up to twenty questions can be pending at
once. New answers are delivered before context fitting and acknowledged by their exact
IDs. Ordinary follow-up prompts do not reintroduce previously delivered answers.
Explicit Resume turns can recover the twenty most recent answers from storage.

## Validation

Frontend coverage includes resume receipts, context headroom, existing
continuation and reasoning behavior, tool recovery, and theme consistency.
Backend coverage includes persistent custom answers, blocking batches, Skip,
cancellation, first-answer-wins behavior, chat scoping, deletion, answer delivery
before fitting, and duplicate protection across resumed generations.

Live inference and editor MCP integrations should additionally be exercised with
an available model and editor before release.
