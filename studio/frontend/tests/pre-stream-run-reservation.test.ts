// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";

import {
  adoptPreStreamRunReservation,
  cancelPreStreamRunReservations,
  cancelPreStreamRunForThreadIds,
  claimPreStreamRunReservation,
  findPreStreamRunReservation,
  hasPreStreamRunReservation,
  isPreStreamRunReservationCancelled,
  listLocalPreStreamRunReservations,
  preStreamRunThreadIdsForAdapter,
  preStreamRunThreadIdsForRuntime,
  releasePreStreamRunForThreadIds,
  releasePreStreamRunReservation,
  reservePreStreamRun,
  subscribePreStreamRunReservations,
  takeResearchRequest,
} from "../src/features/chat/utils/pre-stream-run-reservation.ts";

test("parked send subscribers observe failed preflight release and cancellation", () => {
  const observed: boolean[] = [];
  const unsubscribe = subscribePreStreamRunReservations(() => {
    observed.push(hasPreStreamRunReservation(["parked-follow-up"]));
  });
  try {
    const token = reservePreStreamRun(["parked-follow-up"]);
    assert.ok(token);
    releasePreStreamRunReservation(token);
    const second = reservePreStreamRun(["parked-follow-up"]);
    assert.ok(second);
    cancelPreStreamRunReservations([second]);
    const third = reservePreStreamRun(["parked-follow-up"]);
    assert.ok(third);
    cancelPreStreamRunForThreadIds(["parked-follow-up"]);
    assert.deepEqual(observed, [true, false, true, false, true, false]);
  } finally {
    unsubscribe();
    releasePreStreamRunForThreadIds(["parked-follow-up"]);
  }
  const afterUnsubscribe = reservePreStreamRun(["parked-follow-up"]);
  assert.ok(afterUnsubscribe);
  releasePreStreamRunReservation(afterUnsubscribe);
  assert.equal(observed.length, 6);
});

test("adapter thread ids never mix an identified background run with the visible chat", () => {
  assert.deepEqual(
    preStreamRunThreadIdsForAdapter("background-thread", "visible-thread"),
    ["background-thread"],
  );
  assert.deepEqual(
    preStreamRunThreadIdsForAdapter(undefined, "visible-thread"),
    ["visible-thread"],
  );
  assert.deepEqual(preStreamRunThreadIdsForAdapter(undefined, null), []);
});

test("runtime thread ids use the visible chat only when no runtime identity exists", () => {
  assert.deepEqual(
    preStreamRunThreadIdsForRuntime(
      ["remote-thread", "local-thread"],
      "visible-thread",
    ),
    ["remote-thread", "local-thread"],
  );
  assert.deepEqual(
    preStreamRunThreadIdsForRuntime([null, undefined], "visible-thread"),
    ["visible-thread"],
  );
  assert.deepEqual(
    preStreamRunThreadIdsForRuntime(["thread", "thread"], null),
    ["thread"],
  );
});

test("pre-stream reservations are immediate and scoped per thread", () => {
  const first = reservePreStreamRun(["thread-a"]);
  assert.ok(first);
  assert.equal(hasPreStreamRunReservation(["thread-a"]), true);
  assert.equal(reservePreStreamRun(["thread-a"]), null);

  const sibling = reservePreStreamRun(["thread-b"]);
  assert.ok(sibling);
  assert.notEqual(sibling, first);

  assert.equal(releasePreStreamRunReservation(first), true);
  assert.equal(hasPreStreamRunReservation(["thread-a"]), false);
  assert.equal(hasPreStreamRunReservation(["thread-b"]), true);
  assert.equal(releasePreStreamRunReservation(sibling), true);
});

test("a reservation follows thread hydration and releases every alias", () => {
  const token = reservePreStreamRun(["local-thread"]);
  assert.ok(token);
  assert.equal(
    adoptPreStreamRunReservation(token, ["local-thread", "remote-thread"]),
    true,
  );
  assert.equal(findPreStreamRunReservation(["remote-thread"]), token);
  assert.equal(releasePreStreamRunForThreadIds(["remote-thread"]), true);
  assert.equal(hasPreStreamRunReservation(["local-thread"]), false);
  assert.equal(hasPreStreamRunReservation(["remote-thread"]), false);
  assert.equal(releasePreStreamRunReservation(token), false);
});

test("alias adoption cannot steal another thread reservation", () => {
  const first = reservePreStreamRun(["first-local"]);
  const second = reservePreStreamRun(["second-local", "shared-remote"]);
  assert.ok(first);
  assert.ok(second);
  assert.equal(
    adoptPreStreamRunReservation(first, ["first-local", "shared-remote"]),
    false,
  );
  assert.equal(findPreStreamRunReservation(["shared-remote"]), second);
  assert.equal(releasePreStreamRunReservation(first), true);
  assert.equal(releasePreStreamRunReservation(second), true);
});

test("local reservations can be snapshotted and cancelled before streaming", () => {
  let cancelCount = 0;
  const local = reservePreStreamRun(["local-thread"], {
    usesLocalModel: true,
    cancel: (threadIds) => {
      assert.deepEqual(threadIds, ["local-thread", "remote-thread"]);
      cancelCount += 1;
    },
  });
  const external = reservePreStreamRun(["external-thread"], {
    usesLocalModel: false,
  });
  assert.ok(local);
  assert.ok(external);
  assert.equal(adoptPreStreamRunReservation(local, ["remote-thread"]), true);
  assert.deepEqual(listLocalPreStreamRunReservations(), [
    { token: local, threadIds: ["local-thread", "remote-thread"] },
  ]);
  assert.equal(claimPreStreamRunReservation(local), true);
  assert.equal(cancelPreStreamRunReservations([local]), 1);
  assert.equal(cancelCount, 1);
  assert.equal(isPreStreamRunReservationCancelled(local), true);
  assert.equal(hasPreStreamRunReservation(["local-thread"]), false);
  assert.equal(adoptPreStreamRunReservation(local, ["late-alias"]), false);
  assert.deepEqual(listLocalPreStreamRunReservations(), []);
  assert.equal(cancelPreStreamRunReservations([local]), 0);
  assert.equal(releasePreStreamRunReservation(local), true);
  assert.equal(releasePreStreamRunReservation(external), true);
});

test("cancelling an unclaimed reservation releases it immediately", () => {
  const token = reservePreStreamRun(["attachment-thread"], {
    usesLocalModel: true,
  });
  assert.ok(token);

  assert.equal(cancelPreStreamRunReservations([token]), 1);
  assert.equal(hasPreStreamRunReservation(["attachment-thread"]), false);
  assert.equal(isPreStreamRunReservationCancelled(token), false);
  assert.equal(releasePreStreamRunReservation(token), false);
});

for (const usesLocalModel of [true, false]) {
  test(`steering cancels only its own ${usesLocalModel ? "local" : "external"} pre-stream reservation`, () => {
    let cancels = 0;
    const own = reservePreStreamRun(["steer-local", "steer-remote"], {
      usesLocalModel,
      cancel: () => {
        cancels += 1;
      },
    })!;
    const sibling = reservePreStreamRun(["steer-sibling"])!;
    const unresolved = reservePreStreamRun([])!;
    claimPreStreamRunReservation(own);
    if (!usesLocalModel) assert.equal(cancelPreStreamRunReservations([own]), 0);
    assert.equal(cancelPreStreamRunForThreadIds([]), false);
    assert.equal(cancelPreStreamRunForThreadIds(["steer-remote"]), true);
    assert.equal(cancels, 1);
    assert.equal(isPreStreamRunReservationCancelled(own), true);
    assert.equal(hasPreStreamRunReservation(["steer-local"]), false);
    assert.equal(hasPreStreamRunReservation(["steer-sibling"]), true);
    assert.equal(hasPreStreamRunReservation([]), true);
    const replacement = reservePreStreamRun(["steer-local"])!;
    releasePreStreamRunReservation(own);
    assert.equal(findPreStreamRunReservation(["steer-local"]), replacement);
    for (const token of [sibling, unresolved, replacement])
      releasePreStreamRunReservation(token);
  });
}

test("a research selection follows only its own send through attachment preparation", async () => {
  const request = { text: "Summarize", planResearch: "files" as const };
  const options = { usesLocalModel: true, researchRequest: request };
  const token = reservePreStreamRun(["draft"], options);
  assert.ok(token);
  await Promise.resolve();
  assert.ok(adoptPreStreamRunReservation(token, ["saved"]));
  assert.equal(takeResearchRequest("other", request.text), undefined);
  assert.deepEqual(takeResearchRequest("saved", request.text), request);
  assert.equal(takeResearchRequest("draft", request.text), undefined);
  releasePreStreamRunReservation(token);
  const next = reservePreStreamRun(["draft"], options);
  assert.ok(next);
  assert.equal(takeResearchRequest("draft", "edited"), undefined);
  assert.equal(takeResearchRequest("draft", request.text), undefined);
  releasePreStreamRunReservation(next);
  const cancelled = reservePreStreamRun(["draft"], options);
  assert.ok(cancelled);
  cancelPreStreamRunReservations([cancelled]);
  assert.equal(takeResearchRequest("draft", request.text), undefined);
});
