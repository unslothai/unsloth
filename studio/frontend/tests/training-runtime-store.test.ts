// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  isTrainingStartPending,
  mergeRlHistory,
  useTrainingRuntimeStore,
} from "../src/features/training/stores/training-runtime-store.ts";
import { trainingStopScope } from "../src/features/training/lib/training-stop-scope.ts";

test("hydration adopts a pending start request as the cancellation scope", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();

  runtime.applyStatus({
    job_id: "job-pending-elsewhere",
    start_request_id: "start-pending-elsewhere",
    start_request_state: "pending",
    phase: "configuring",
    is_training_running: false,
    eval_enabled: false,
    message: "Training start is being validated",
    error: null,
  });

  const pending = useTrainingRuntimeStore.getState();
  assert.equal(pending.jobId, "job-pending-elsewhere");
  assert.equal(pending.startRequestId, "start-pending-elsewhere");
  assert.deepEqual(trainingStopScope(pending), {
    kind: "start",
    startRequestId: "start-pending-elsewhere",
  });
});

test("an unconfirmed start remains pending without inventing a job id", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  assert.equal(runtime.tryBeginStarting("start-unconfirmed"), true);

  useTrainingRuntimeStore
    .getState()
    .setStartPending(null, "Checking training status", "start-unconfirmed");

  const pending = useTrainingRuntimeStore.getState();
  assert.equal(pending.jobId, null);
  assert.equal(pending.phase, "configuring");
  assert.equal(pending.isStarting, false);
  assert.equal(pending.startRequestId, "start-unconfirmed");
  assert.equal(isTrainingStartPending(pending), true);
});

test("start blocking spans stop requests, start synchronization, and active phases", () => {
  assert.equal(
    isTrainingStartPending({
      phase: "idle",
      isStarting: false,
      isTrainingRunning: false,
      stopRequested: false,
      startRequestId: null,
    }),
    false,
  );
  assert.equal(
    isTrainingStartPending({
      phase: "idle",
      isStarting: true,
      isTrainingRunning: false,
      stopRequested: false,
      startRequestId: "start-in-flight",
    }),
    true,
  );
  assert.equal(
    isTrainingStartPending({
      phase: "configuring",
      isStarting: false,
      isTrainingRunning: false,
      stopRequested: false,
      startRequestId: null,
    }),
    true,
  );
  assert.equal(
    isTrainingStartPending({
      phase: "training",
      isStarting: false,
      isTrainingRunning: false,
      stopRequested: false,
      startRequestId: null,
    }),
    true,
  );
  assert.equal(
    isTrainingStartPending({
      phase: "error",
      isStarting: false,
      isTrainingRunning: false,
      stopRequested: false,
      startRequestId: null,
    }),
    false,
  );
  assert.equal(
    isTrainingStartPending({
      phase: "idle",
      isStarting: false,
      isTrainingRunning: false,
      stopRequested: true,
      startRequestId: null,
    }),
    true,
  );
});

test("a failed pending-start cancellation keeps its lease blocked and retryable", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  assert.equal(runtime.tryBeginStarting("start-cancel-retry"), true);

  runtime.setStopRequested(true);
  runtime.setStopRequested(false);
  runtime.setStartPending(
    null,
    "Training start cancellation timed out",
    "start-cancel-retry",
  );
  runtime.setStartError("Training start cancellation timed out");

  const pending = useTrainingRuntimeStore.getState();
  assert.equal(pending.jobId, null);
  assert.equal(pending.phase, "configuring");
  assert.equal(pending.startRequestId, "start-cancel-retry");
  assert.equal(pending.startError, "Training start cancellation timed out");
  assert.equal(isTrainingStartPending(pending), true);
  assert.equal(pending.tryBeginStarting("replacement-start"), false);

  pending.applyStatus({
    job_id: "",
    phase: "idle",
    is_training_running: false,
    eval_enabled: false,
    message: "Ready to train",
    error: null,
  });

  const afterUnrelatedStatus = useTrainingRuntimeStore.getState();
  assert.strictEqual(afterUnrelatedStatus, pending);
  assert.equal(afterUnrelatedStatus.startRequestId, "start-cancel-retry");
  assert.equal(afterUnrelatedStatus.phase, "configuring");

  afterUnrelatedStatus.applyStatus({
    job_id: "job-other-tab",
    start_request_id: "start-other-tab",
    start_request_state: "pending",
    phase: "configuring",
    is_training_running: false,
    eval_enabled: false,
    message: "Another training start is being validated",
    error: null,
  });

  const adoptedOwner = useTrainingRuntimeStore.getState();
  assert.equal(adoptedOwner.jobId, "job-other-tab");
  assert.equal(adoptedOwner.startRequestId, "start-other-tab");
  assert.equal(adoptedOwner.phase, "configuring");
  assert.equal(isTrainingStartPending(adoptedOwner), true);

  adoptedOwner.applyStatus({
    job_id: "",
    start_request_id: "start-rejected-elsewhere",
    start_request_state: "rejected",
    phase: "error",
    is_training_running: false,
    eval_enabled: false,
    message: "Training start was rejected",
    error: "Training start was rejected",
  });

  const rejectedOwner = useTrainingRuntimeStore.getState();
  assert.equal(rejectedOwner.startRequestId, null);
  assert.equal(rejectedOwner.phase, "error");
  assert.equal(isTrainingStartPending(rejectedOwner), false);
});

test("requesting a stop invalidates an in-flight start lease", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  assert.equal(runtime.tryBeginStarting("start-stop"), true);
  const resetGeneration = useTrainingRuntimeStore.getState().resetGeneration;

  useTrainingRuntimeStore.getState().setStopRequested(true);

  const stopped = useTrainingRuntimeStore.getState();
  assert.equal(stopped.isStarting, false);
  assert.equal(stopped.startRequestId, "start-stop");
  assert.equal(stopped.stopRequested, true);
  assert.equal(stopped.resetGeneration, resetGeneration + 1);
  assert.equal(isTrainingStartPending(stopped), true);
  assert.equal(stopped.tryBeginStarting("start-too-early"), false);

  stopped.setStopRequested(false);
});

test("the stop latch survives failures and running status until a terminal status", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore
    .getState()
    .setStartPending("job-stopping", "Training");
  useTrainingRuntimeStore.getState().setStopRequested(true);

  useTrainingRuntimeStore.getState().setRuntimeError("Status unavailable");

  let current = useTrainingRuntimeStore.getState();
  assert.equal(current.stopRequested, true);
  assert.equal(isTrainingStartPending(current), true);
  assert.equal(current.tryBeginStarting("start-after-failure"), false);

  current.applyStatus({
    job_id: "job-stopping",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Stopping",
    error: null,
  });

  current = useTrainingRuntimeStore.getState();
  assert.equal(current.stopRequested, true);
  assert.equal(current.tryBeginStarting("start-while-stopping"), false);

  current.applyStatus({
    job_id: "job-stopping",
    phase: "stopped",
    is_training_running: false,
    eval_enabled: false,
    message: "Stopped",
    error: null,
  });

  current = useTrainingRuntimeStore.getState();
  assert.equal(current.stopRequested, false);
  assert.equal(isTrainingStartPending(current), false);
  assert.equal(current.tryBeginStarting("start-after-stop"), true);
  useTrainingRuntimeStore.getState().setStarting(false);
});

test("a terminal stream error invalidates earlier runtime requests", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  const resetGeneration = runtime.resetGeneration;

  runtime.setRuntimeError("Stream failed");

  const failed = useTrainingRuntimeStore.getState();
  assert.equal(failed.phase, "error");
  assert.equal(failed.resetGeneration, resetGeneration + 1);
});

test("training warnings survive subsequent status updates and reset for a new run", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();

  runtime.applyStatus({
    job_id: "job-1",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
    warnings: [" Evaluation was disabled. ", "Evaluation was disabled.", ""],
  });
  runtime.applyStatus({
    job_id: "job-1",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Step 2",
    error: null,
  });

  assert.deepEqual(useTrainingRuntimeStore.getState().warnings, [
    "Evaluation was disabled.",
  ]);

  useTrainingRuntimeStore.getState().setStartPending("job-2", "Starting");
  assert.deepEqual(useTrainingRuntimeStore.getState().warnings, []);
});

function progressPayload(jobId: string, step: number) {
  return {
    job_id: jobId,
    step,
    total_steps: 10,
    loss: 1.25,
    learning_rate: 0.0001,
    progress_percent: step * 10,
    epoch: 0.5,
    elapsed_seconds: 5,
    eta_seconds: 5,
    grad_norm: 0.75,
    num_tokens: 100,
    eval_loss: null,
  };
}

test("progress cannot establish a run identity", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const before = useTrainingRuntimeStore.getState();

  before.applyProgress(progressPayload("job-unscoped", 3), 3);

  assert.strictEqual(useTrainingRuntimeStore.getState(), before);
});

test("stale and unidentified progress cannot mutate the current run", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-current", "Starting");
  const before = useTrainingRuntimeStore.getState();

  before.applyProgress(progressPayload("job-stale", 7), 7);
  assert.strictEqual(useTrainingRuntimeStore.getState(), before);

  before.applyProgress(progressPayload("", 8), 8);
  assert.strictEqual(useTrainingRuntimeStore.getState(), before);
});

test("matching progress updates metrics without replacing the run identity", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-current", "Starting");

  useTrainingRuntimeStore
    .getState()
    .applyProgress(progressPayload("job-current", 4), 4);

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.jobId, "job-current");
  assert.equal(current.currentStep, 4);
  assert.equal(current.lastEventId, 4);
  assert.deepEqual(current.lossHistory, [{ step: 4, value: 1.25 }]);
});

test("accepting a job already adopted from status preserves live progress", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  assert.equal(runtime.tryBeginStarting("start-current"), true);

  runtime.applyStatus({
    job_id: "job-current",
    start_request_id: "start-current",
    start_request_state: "accepted",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
  });
  useTrainingRuntimeStore
    .getState()
    .applyProgress(progressPayload("job-current", 4), 4);
  const generation = useTrainingRuntimeStore.getState().resetGeneration;

  useTrainingRuntimeStore
    .getState()
    .setStartPending("job-current", "Training started");

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.isStarting, false);
  assert.equal(current.startRequestId, null);
  assert.equal(current.message, "Training");
  assert.equal(current.currentStep, 4);
  assert.equal(current.lastEventId, 4);
  assert.deepEqual(current.lossHistory, [{ step: 4, value: 1.25 }]);
  assert.equal(current.resetGeneration, generation);
});

test("reopening a very long run takes its whole history in one merge", () => {
  const steps = Array.from({ length: 200_000 }, (_, index) => index + 1);
  const values = steps.map(() => 1);
  useTrainingRuntimeStore.setState({
    jobId: "job-long",
    lossHistory: [{ step: 1, value: 1 }],
  });
  useTrainingRuntimeStore.getState().applyMetrics({
    job_id: "job-long",
    step_history: steps,
    loss_history: values,
    lr_history: values,
    grad_norm_step_history: steps,
    grad_norm_history: values,
    current_step: 200_000,
    current_loss: 1,
    current_lr: 1,
  });
  assert.equal(useTrainingRuntimeStore.getState().lossHistory.length, 200_000);
  useTrainingRuntimeStore.getState().resetRuntime();
});

test("same-job updates cannot roll live progress backward", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-current", "Starting");
  const currentProgress = {
    ...progressPayload("job-current", 10),
    loss: 0.5,
    learning_rate: 0.00005,
    progress_percent: 50,
  };
  useTrainingRuntimeStore.getState().applyProgress(currentProgress, 10);
  const liveState = useTrainingRuntimeStore.getState();

  liveState.applyProgress(progressPayload("job-current", 0), 0);
  assert.strictEqual(useTrainingRuntimeStore.getState(), liveState);

  useTrainingRuntimeStore.getState().applyStatus({
    job_id: "job-current",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Older status",
    error: null,
    details: {
      step: 9,
      total_steps: 10,
      loss: 2,
      learning_rate: 0.001,
      epoch: 0.4,
    },
    metric_history: {
      steps: [8, 10],
      loss: [2.5, 9],
      lr: [0.002, 0.009],
    },
  });
  useTrainingRuntimeStore.getState().applyMetrics({
    job_id: "job-current",
    loss_history: [3, 2],
    lr_history: [0.003, 0.002],
    step_history: [7, 9],
    grad_norm_history: [1],
    grad_norm_step_history: [9],
    current_loss: 2,
    current_lr: 0.002,
    current_step: 9,
  });

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.currentStep, 10);
  assert.equal(current.currentLoss, 0.5);
  assert.equal(current.currentLearningRate, 0.00005);
  assert.equal(current.progressPercent, 50);
  assert.equal(current.lastEventId, 10);
  assert.deepEqual(current.lossHistory, [
    { step: 7, value: 3 },
    { step: 8, value: 2.5 },
    { step: 9, value: 2 },
    { step: 10, value: 0.5 },
  ]);
  assert.deepEqual(current.lrHistory, [
    { step: 7, value: 0.003 },
    { step: 8, value: 0.002 },
    { step: 9, value: 0.002 },
    { step: 10, value: 0.00005 },
  ]);
});

test("a graceful stop keeps accepting progress for the same run", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-current", "Starting");
  useTrainingRuntimeStore.getState().setStopRequested(true);

  useTrainingRuntimeStore
    .getState()
    .applyProgress(progressPayload("job-current", 5), 5);

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.jobId, "job-current");
  assert.equal(current.currentStep, 5);
  assert.equal(current.lastEventId, 5);
});

test("status adoption resets data and invalidates requests from the prior run", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-old", "Starting");
  useTrainingRuntimeStore
    .getState()
    .applyProgress(progressPayload("job-old", 6), 6);
  const priorGeneration = useTrainingRuntimeStore.getState().resetGeneration;

  useTrainingRuntimeStore.getState().applyStatus({
    job_id: "job-new",
    phase: "configuring",
    is_training_running: true,
    eval_enabled: false,
    message: "Preparing",
    error: null,
  });

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.jobId, "job-new");
  assert.equal(current.currentStep, 0);
  assert.equal(current.lastEventId, null);
  assert.deepEqual(current.lossHistory, []);
  assert.equal(current.resetGeneration, priorGeneration + 1);
});

test("local start status adoption preserves the active request lease", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  assert.equal(runtime.tryBeginStarting("start-local"), true);
  runtime.setStartResources(
    "model-local",
    "dataset-local",
    true,
    "project-local",
  );
  const priorGeneration = useTrainingRuntimeStore.getState().resetGeneration;

  useTrainingRuntimeStore.getState().applyStatus({
    job_id: "job-local",
    start_request_id: "start-local",
    start_request_state: "pending",
    phase: "configuring",
    is_training_running: true,
    eval_enabled: false,
    message: "Preparing",
    error: null,
  });

  let current = useTrainingRuntimeStore.getState();
  assert.equal(current.isStarting, true);
  assert.equal(current.startRequestId, "start-local");
  assert.equal(current.resetGeneration, priorGeneration + 1);
  assert.equal(current.startModelName, "model-local");
  assert.equal(current.startDatasetName, "dataset-local");
  assert.equal(current.startProjectName, "project-local");
  assert.equal(current.startFromResume, true);

  current.applyStatus({
    job_id: "job-local",
    start_request_id: "start-local",
    start_request_state: "accepted",
    phase: "configuring",
    is_training_running: true,
    eval_enabled: false,
    message: "Starting",
    error: null,
  });

  current = useTrainingRuntimeStore.getState();
  assert.equal(current.isStarting, true);
  assert.equal(current.startRequestId, "start-local");
});

test("external job adoption clears labels from the prior run", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  assert.equal(runtime.tryBeginStarting("start-local"), true);
  runtime.setStartResources(
    "model-local",
    "dataset-local",
    true,
    "project-local",
  );

  runtime.applyStatus({
    job_id: "job-external",
    start_request_id: "start-external",
    start_request_state: "accepted",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
  });

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.isStarting, true);
  assert.equal(current.startRequestId, "start-local");
  assert.equal(current.startModelName, null);
  assert.equal(current.startDatasetName, null);
  assert.equal(current.startProjectName, null);
  assert.equal(current.startFromResume, false);
});

test("late adoption of an unconfirmed request preserves its run labels", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  assert.equal(runtime.tryBeginStarting("start-late"), true);
  runtime.setStartResources("model-late", "dataset-late", true, "project-late");
  runtime.setStartPending(null, "Checking status", "start-late");

  useTrainingRuntimeStore.getState().applyStatus({
    job_id: "job-late",
    start_request_id: "start-late",
    start_request_state: "accepted",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
  });

  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.startRequestId, null);
  assert.equal(current.startModelName, "model-late");
  assert.equal(current.startDatasetName, "dataset-late");
  assert.equal(current.startProjectName, "project-late");
  assert.equal(current.startFromResume, true);
});

test("external status adoption does not erase a start failure", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  const runtime = useTrainingRuntimeStore.getState();
  runtime.setStartError("Start rejected");

  runtime.applyStatus({
    job_id: "job-external",
    start_request_id: "start-external",
    start_request_state: "accepted",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
  });

  assert.equal(useTrainingRuntimeStore.getState().startError, "Start rejected");
});

test("metrics are scoped to the current run", () => {
  useTrainingRuntimeStore.getState().resetRuntime();
  useTrainingRuntimeStore.getState().setStartPending("job-current", "Starting");
  const runtime = useTrainingRuntimeStore.getState();
  const staleMetrics = {
    job_id: "job-stale",
    loss_history: [2],
    lr_history: [0.001],
    step_history: [8],
    grad_norm_history: [1],
    grad_norm_step_history: [8],
    current_loss: 2,
    current_lr: 0.001,
    current_step: 8,
  };

  runtime.applyMetrics(staleMetrics);
  assert.strictEqual(useTrainingRuntimeStore.getState(), runtime);

  runtime.applyMetrics({ ...staleMetrics, job_id: "job-current" });
  const current = useTrainingRuntimeStore.getState();
  assert.equal(current.currentStep, 8);
  assert.deepEqual(current.lossHistory, [{ step: 8, value: 2 }]);
});

test("resolved download repo follows status and clears between loads and jobs", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  runtime.setStartResources("org/requested", null);
  const status = {
    job_id: "resolved-job",
    phase: "loading_model" as const,
    is_training_running: true,
    eval_enabled: false,
    message: "Loading model...",
    error: null,
    details: { model_download_repo_id: "org/resolved-unsloth-bnb-4bit" },
  };
  runtime.applyStatus(status);
  assert.equal(
    useTrainingRuntimeStore.getState().modelDownloadRepoId,
    "org/resolved-unsloth-bnb-4bit",
  );
  runtime.applyStatus({ ...status, details: { model_download_repo_id: null } });
  assert.equal(useTrainingRuntimeStore.getState().modelDownloadRepoId, null);
  runtime.applyStatus(status);
  runtime.applyStatus({ ...status, job_id: "next-job", details: null });
  assert.equal(useTrainingRuntimeStore.getState().modelDownloadRepoId, null);
  runtime.applyStatus(status);
  runtime.resetRuntime();
  assert.equal(useTrainingRuntimeStore.getState().modelDownloadRepoId, null);
});

test("a status poll that repeats the RL history keeps the same array", () => {
  const current = [
    { step: 1, reward: 0.5, rewards: { format: 1, correct: 0 } },
    { step: 2, reward: 0.7, rewards: { format: 1, correct: 1 }, eval_reward: 2 },
  ];
  const poll = () => JSON.parse(JSON.stringify(current)) as typeof current;
  assert.equal(mergeRlHistory(current, poll()), current);
  assert.equal(mergeRlHistory(current, poll().slice(0, 1)), current);
  assert.equal(
    mergeRlHistory(current, [{ step: 2, reward: 0.7 }]),
    current,
  );
});

test("a changed or new RL point still merges and leaves the others alone", () => {
  const current = [
    { step: 1, reward: 0.5, rewards: { format: 1 } },
    { step: 3, reward: 0.7, rewards: { format: 1 } },
  ];
  const merged = mergeRlHistory(current, [
    { step: 1, reward: 0.5, rewards: { format: 1 } },
    { step: 3, eval_reward: 2, rewards: { format: 1, correct: 0 } },
    { step: 2, reward: 0.6 },
  ]);
  assert.deepEqual(merged, [
    { step: 1, reward: 0.5, rewards: { format: 1 } },
    { step: 2, reward: 0.6 },
    { step: 3, reward: 0.7, eval_reward: 2, rewards: { format: 1, correct: 0 } },
  ]);
  assert.equal(merged[0], current[0]);
  assert.notEqual(
    mergeRlHistory(current, [{ step: 1, reward: 0.5, rewards: {} }]),
    current,
  );
});

test("a status with only the new steps extends the histories and moves the point asked from", () => {
  const store = useTrainingRuntimeStore;
  store.getState().resetRuntime();
  const status = (
    job: string,
    steps: number[],
    evaluated: number[] = [],
  ): Parameters<ReturnType<typeof store.getState>["applyStatus"]>[0] => ({
    job_id: job,
    phase: "training",
    is_training_running: true,
    eval_enabled: true,
    message: "Training",
    error: null,
    metric_history: {
      steps,
      loss: steps.map((step) => step / 10),
      eval_steps: evaluated,
      eval_loss: evaluated.map(() => 1),
    },
  });
  const seen = () => store.getState().lossHistory.map((point) => point.step);

  assert.equal(store.getState().historyPolledTo, null);
  store.getState().applyStatus(status("job-a", [1, 2, 3]));
  assert.equal(store.getState().historyPolledTo, 3);

  store.getState().applyProgress({
    job_id: "job-a",
    step: 6,
    total_steps: 10,
    loss: 0.6,
    learning_rate: 1,
    progress_percent: 60,
    epoch: null,
    elapsed_seconds: 1,
    eta_seconds: 1,
    grad_norm: null,
    num_tokens: null,
    eval_loss: null,
  });
  assert.equal(store.getState().historyPolledTo, 3);
  store.getState().applyStatus(status("job-a", [3, 4, 5, 6], [3]));
  assert.deepEqual(seen(), [1, 2, 3, 4, 5, 6]);
  assert.equal(store.getState().evalLossHistory[0]?.step, 3);
  assert.equal(store.getState().historyPolledTo, 6);

  store.getState().applyStatus({ ...status("job-b", []), metric_history: null });
  assert.equal(store.getState().historyPolledTo, null);
  store.getState().applyStatus(status("job-b", [1]));
  assert.deepEqual(seen(), [1]);
  store.getState().setStartPending("job-c", "Starting");
  assert.equal(store.getState().historyPolledTo, null);
  store.getState().applyStatus(status("job-c", [1]));
  store.getState().resetRuntime();
  assert.equal(store.getState().historyPolledTo, null);
});

test("a poll with the last RL steps leaves a long history alone and equals a full merge", () => {
  let reads = 0;
  const long = Array.from({ length: 5_000 }, (_, index) =>
    Object.defineProperty({ reward: index }, "step", {
      enumerable: true,
      get: () => {
        reads += 1;
        return index + 1;
      },
    }) as { step: number; reward: number });
  const next = mergeRlHistory(long, [
    { step: 5_002, reward: 2 },
    { step: 5_000, reward: 4_999, eval_reward: 7 },
    { step: 5_001, reward: 1 },
  ]);
  assert.ok(reads < 50, String(reads));
  assert.equal(next.length, 5_002);
  assert.equal(next[4_998], long[4_998]);
  assert.deepEqual(next.slice(-3), [
    { step: 5_000, reward: 4_999, eval_reward: 7 },
    { step: 5_001, reward: 1 },
    { step: 5_002, reward: 2 },
  ]);
  // An old step, a missing one and one without a number.
  const short = [{ step: 1, reward: 1 }, { step: 3, reward: 3 }, { step: 5, reward: 5 }];
  assert.deepEqual(
    mergeRlHistory(short, [{ step: 2, reward: 2 }, { step: 1, kl: 9 }, { step: Number.NaN }]),
    [{ step: 1, reward: 1, kl: 9 }, { step: 2, reward: 2 }, { step: 3, reward: 3 }, { step: 5, reward: 5 }],
  );
  assert.equal(mergeRlHistory(short, [{ step: Number.NaN }]), short);
  assert.deepEqual(mergeRlHistory([], short), short);
});
