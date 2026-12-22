// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jobName } from "../src/features/claw/jobs/job-name.ts";
import { timeChoices } from "../src/features/scheduled-tasks/time-choices.ts";

const US = { twelve: true, periods: ["AM", "PM"] as [string, string] };
const DE = { twelve: false, periods: ["", ""] as [string, string] };

test("a typed time offers what it can mean", () => {
  const cases: [string, typeof US, string[]][] = [
    ["9", US, ["09:00", "09:30", "21:00", "21:30"]],
    ["9:15", US, ["09:15", "21:15"]],
    ["9:15 pm", US, ["21:15"]],
    ["7:45p", US, ["19:45"]],
    ["12am", US, ["00:00", "00:30"]],
    ["915", DE, ["09:15"]],
    ["21:3", DE, ["21:30"]],
    ["21:15", US, ["21:15"]],
    ["25:00", DE, []],
    ["noon", US, []],
  ];
  for (const [text, face, times] of cases)
    assert.deepEqual(timeChoices(text, "09:00", face), times, text);
  const all = timeChoices("", "09:07", US);
  assert.equal(all.length, 49);
  assert.equal(all[all.indexOf("09:07") - 1], "09:00");
});

test("a job without a name gets a short free one from its instructions", () => {
  assert.equal(jobName("Send me the morning news.", []), "send-morning-news");
  assert.equal(jobName("Remind me", ["remind", "remind-2"]), "remind-3");
  assert.equal(jobName("Heartbeat", []), "heartbeat-2");
  assert.equal(jobName("今日の天気を教えて", []), "job");
});
