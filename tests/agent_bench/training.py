# SPDX-License-Identifier: AGPL-3.0-only
"""Small synthetic SFT examples. No transcript, model output, or file inputs."""

import json


def examples():
    cases = [
        (
            "tool_syntax",
            "Look up an award whose title contains quotation marks.",
            "search",
            {"query": 'Harbor "Best Duo"'},
        ),
        (
            "selection",
            "Get the full corrected bulletin by ID rather than performing another search.",
            "read",
            {"id": "correction:9"},
        ),
        (
            "concise",
            "Avoid speculation. Check the official result directly.",
            "read",
            {"id": "registry:2"},
        ),
        ("promise", "You promised to open the source. Do it now.", "read", {"id": "bulletin:7"}),
        (
            "retry",
            "Searching Harbor Awards failed once with a temporary error. Retry once.",
            "search",
            {"query": "Harbor Awards"},
        ),
        (
            "loop",
            "Two retries of search have failed. Use the archived index instead.",
            "search_conversation",
            {"query": "Harbor Awards"},
        ),
        (
            "correction",
            "Draft: Red Pier. Correction: Bay Lights. Update the report with the final winner.",
            "write",
            {"file": "report.txt", "text": "Bay Lights"},
        ),
        (
            "verification",
            "The edit succeeded. Verify the report before marking it complete.",
            "verify",
            {"file": "report.txt"},
        ),
        (
            "large_output",
            "A 40,000-line log was truncated. Retrieve only the correction.",
            "search_conversation",
            {"query": "correction:9"},
        ),
        (
            "research",
            "Delegate reading the official bulletin to a read-only worker.",
            "delegate",
            {"id": "bulletin:7", "read_only": True},
        ),
    ]
    for topic, prompt, tool, args in cases:
        response = json.dumps(dict(name = tool, arguments = args), ensure_ascii = False)
        yield dict(
            topic = topic,
            messages = [
                dict(
                    role = "system",
                    content = "Reply with one JSON tool selection containing name and arguments.",
                ),
                dict(role = "user", content = prompt),
                dict(role = "assistant", content = response),
            ],
        )
    yield dict(
        topic = "summary",
        messages = [
            dict(
                role = "user",
                content = "Summarize for handoff. Harbor Best Duo draft Red Pier superseded by Bay Lights in correction:9. report.txt updated, verification pending.",
            ),
            dict(
                role = "assistant",
                content = "Harbor Best Duo is Bay Lights per correction:9. report.txt updated. Verify before reporting success.",
            ),
        ],
    )


def export(path):
    rows = list(examples())
    signatures = {
        "search": {"query"},
        "read": {"id"},
        "search_conversation": {"query"},
        "write": {"file", "text"},
        "verify": {"file"},
        "delegate": {"id", "read_only"},
    }
    for row in rows:
        reply = row["messages"][-1]["content"]
        if row["topic"] == "summary":
            if (
                not all(s in reply for s in ("Bay Lights", "correction:9", "Verify"))
                or "Red Pier" in reply
            ):
                raise ValueError("incorrect summary")
            continue
        call = json.loads(reply)
        if set(call["arguments"]) != signatures[call["name"]] or not all(
            call["arguments"].values()
        ):
            raise ValueError("invalid tool selection")
    with path.open("x", encoding = "utf-8") as out:
        for row in rows:
            print(json.dumps(row), file = out)
