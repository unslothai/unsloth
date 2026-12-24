// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
// Clears with the session. Relative and extensioned because the test runs under
// `node --experimental-strip-types`, which cannot resolve `@/`.
import { AUTH_SESSION_CLEARED_EVENT } from "../../auth/session-events.ts";
import { normalizeRunParallel } from "../lib/parallel-plan.ts";
import { isRlLogRecord } from "../lib/rl-log-record.ts";
import { isTrainingProgressForJob } from "../lib/training-stream-scope.ts";
import type { RunParallelInfo } from "../types/parallel";
import type {
  RlLogPoint,
  RlLogValues,
  RlMetricPoint,
  RlMetrics,
  TrainingMetricsResponse,
  TrainingPhase,
  TrainingProgressPayload,
  TrainingRuntimeState,
  TrainingRuntimeStore,
  TrainingSeriesPoint,
  TrainingStatusResponse,
} from "../types/runtime";

const ACTIVE_TRAINING_PHASES = new Set<TrainingPhase>([
  "downloading_model",
  "downloading_dataset",
  "loading_model",
  "loading_dataset",
  "configuring",
  "training",
]);

export function isTrainingRunActive(
  state: Pick<TrainingRuntimeState, "phase" | "isTrainingRunning">,
): boolean {
  return state.isTrainingRunning || ACTIVE_TRAINING_PHASES.has(state.phase);
}

export function isTrainingStartPending(
  state: Pick<
    TrainingRuntimeState,
    | "phase"
    | "isStarting"
    | "isTrainingRunning"
    | "stopRequested"
    | "startRequestId"
  >,
): boolean {
  return (
    state.stopRequested ||
    state.isStarting ||
    Boolean(state.startRequestId?.trim()) ||
    isTrainingRunActive(state)
  );
}

/** Absent key = unchanged (older backend, partial status); the same layout keeps its object. */
function nextRunParallel(
  current: RunParallelInfo | null,
  payload: TrainingStatusResponse,
): RunParallelInfo | null {
  if (!("parallel" in payload)) return current;
  const next = normalizeRunParallel(payload.parallel);
  return current && next && JSON.stringify(current) === JSON.stringify(next)
    ? current
    : next;
}

const initialState: TrainingRuntimeState = {
  jobId: null,
  phase: "idle",
  isTrainingRunning: false,
  evalEnabled: false,
  message: "Ready to train",
  error: null,
  warnings: [],
  parallel: null,
  isHydrating: false,
  hasHydrated: false,
  isStarting: false,
  startRequestId: null,
  startError: null,
  startModelName: null,
  drafterProgress: null,
  modelDownloadRepoId: null,
  startDatasetName: null,
  startHfToken: null,
  startProjectName: null,
  startFromResume: false,
  sseConnected: false,
  firstStepReceived: false,
  lastEventId: null,
  currentStep: 0,
  totalSteps: 0,
  currentEpoch: 0,
  currentLoss: 0,
  currentLearningRate: 0,
  progressPercent: 0,
  elapsedSeconds: null,
  etaSeconds: null,
  sessionStartStep: 0,
  currentGradNorm: null,
  currentNumTokens: null,
  outputDir: null,
  lossHistory: [],
  lrHistory: [],
  gradNormHistory: [],
  evalLossHistory: [],
  rlHistory: [],
  rlMetricHistory: [],
  resetGeneration: 0,
  stopRequested: false,
  configureRequest: 0,
  selectedHistoryRunId: null,
  currentRunViewActive: false,
};

function sortSeries(points: TrainingSeriesPoint[]): TrainingSeriesPoint[] {
  return [...points].sort((a, b) => a.step - b.step);
}

function toSeries(steps: number[], values: number[]): TrainingSeriesPoint[] {
  const points = new Map<number, number>();
  for (let i = 0; i < steps.length; i += 1) {
    const step = steps[i];
    const value = values[i];
    if (!Number.isFinite(step) || !Number.isFinite(value)) {
      continue;
    }
    points.set(step, value);
  }
  return sortSeries(Array.from(points, ([step, value]) => ({ step, value })));
}

function toFiniteNumber(value: unknown): number | null {
  if (typeof value !== "number") return null;
  return Number.isFinite(value) ? value : null;
}

function normalizeWarnings(value: unknown): string[] | null {
  if (!Array.isArray(value)) return null;
  const warnings: string[] = [];
  const seen = new Set<string>();
  for (const candidate of value) {
    if (typeof candidate !== "string") continue;
    const warning = candidate.trim();
    if (!warning || seen.has(warning)) continue;
    seen.add(warning);
    warnings.push(warning);
  }
  return warnings;
}

function preserveEqualStrings(current: string[], incoming: string[]): string[] {
  if (
    current.length === incoming.length &&
    current.every((value, index) => value === incoming[index])
  ) {
    return current;
  }
  return incoming;
}

export function upsertRlPoint(
  points: RlMetricPoint[],
  point: RlMetricPoint,
): RlMetricPoint[] {
  // An evaluation record at a trained step adds eval_* numbers to that step's point.
  const existing = points.find((candidate) => candidate.step === point.step);
  const next = points.filter((candidate) => candidate.step !== point.step);
  next.push(existing ? { ...existing, ...point } : point);
  next.sort((a, b) => a.step - b.step);
  return next;
}

function sameRlValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(right);
  return (
    keys.length === Object.keys(left).length &&
    keys.every((key) => key in left && sameRlValue(left[key], right[key]))
  );
}

function hasRlPoint(existing: RlMetricPoint, point: RlMetricPoint): boolean {
  for (const key in point) {
    const name = key as keyof RlMetricPoint;
    if (!(key in existing && sameRlValue(existing[name], point[name]))) {
      return false;
    }
  }
  return true;
}

export function mergeRlHistory(
  current: RlMetricPoint[],
  incoming: RlMetricPoint[] | undefined,
): RlMetricPoint[] {
  if (!incoming?.length) return current;
  const byStep = new Map<number, RlMetricPoint>();
  for (const point of current) byStep.set(point.step, point);
  let changed = false;
  for (const point of incoming) {
    if (typeof point?.step === "number" && Number.isFinite(point.step)) {
      const existing = byStep.get(point.step);
      if (existing && hasRlPoint(existing, point)) continue;
      byStep.set(point.step, existing ? { ...existing, ...point } : point);
      changed = true;
    }
  }
  if (!changed) return current;
  return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
}

function upsertPoint(
  points: TrainingSeriesPoint[],
  step: number,
  value: number,
): TrainingSeriesPoint[] {
  const next = points.slice();
  const index = next.findIndex((point) => point.step === step);
  if (index >= 0) {
    if (next[index].value === value) {
      return points;
    }
    next[index] = { step, value };
    return next;
  }
  next.push({ step, value });
  return sortSeries(next);
}

function mergeSeries(
  current: TrainingSeriesPoint[],
  incoming: TrainingSeriesPoint[],
): TrainingSeriesPoint[] {
  if (incoming.length === 0) {
    return current;
  }
  if (current.length === 0) {
    return incoming;
  }

  const merged: TrainingSeriesPoint[] = [];
  let currentIndex = 0;
  let incomingIndex = 0;
  let added = false;

  while (currentIndex < current.length && incomingIndex < incoming.length) {
    const currentPoint = current[currentIndex];
    const incomingPoint = incoming[incomingIndex];
    if (currentPoint.step === incomingPoint.step) {
      merged.push(currentPoint);
      currentIndex += 1;
      incomingIndex += 1;
    } else if (currentPoint.step < incomingPoint.step) {
      merged.push(currentPoint);
      currentIndex += 1;
    } else {
      merged.push(incomingPoint);
      incomingIndex += 1;
      added = true;
    }
  }

  if (currentIndex < current.length) {
    merged.push(...current.slice(currentIndex));
  }
  if (incomingIndex < incoming.length) {
    merged.push(...incoming.slice(incomingIndex));
    added = true;
  }

  return added ? merged : current;
}

function rlLogHistoryFromStatus(
  payload: TrainingStatusResponse,
): RlLogPoint[] | null {
  const rows = payload.metric_history?.rl;
  if (!rows?.some(isRlLogRecord)) return null;
  const points: RlLogPoint[] = [];
  for (const row of rows) {
    const { step, ...values } = row as { step: number } & RlLogValues;
    if (Number.isFinite(step) && step > 0) points.push({ step, values });
  }
  return points;
}

/** Status polls can trail SSE: add the steps a poll has, keep the ones already shown. */
function mergeRlLogHistory(
  current: RlLogPoint[],
  incoming: RlLogPoint[] | null,
): RlLogPoint[] {
  if (!incoming?.length) return current;
  const byStep = new Map(current.map((p) => [p.step, p]));
  let added = false;
  for (const point of incoming) {
    if (!byStep.has(point.step)) {
      byStep.set(point.step, point);
      added = true;
    }
  }
  return added ? [...byStep.values()].sort((a, b) => a.step - b.step) : current;
}

function upsertRlLogPoint(
  history: RlLogPoint[],
  step: number,
  values: RlLogValues,
): RlLogPoint[] {
  const last = history[history.length - 1];
  if (last && last.step === step) {
    return [
      ...history.slice(0, -1),
      { step, values: { ...last.values, ...values } },
    ];
  }
  if (last && last.step > step) return history;
  return [...history, { step, values }];
}

function applyMetricHistoryFromStatus(payload: TrainingStatusResponse): {
  lossHistory: TrainingSeriesPoint[] | null;
  lrHistory: TrainingSeriesPoint[] | null;
  gradNormHistory: TrainingSeriesPoint[] | null;
  evalLossHistory: TrainingSeriesPoint[] | null;
} {
  const history = payload.metric_history;
  if (!history || !history.steps?.length) {
    return {
      lossHistory: null,
      lrHistory: null,
      gradNormHistory: null,
      evalLossHistory: null,
    };
  }

  const steps = history.steps;
  const lossHistory = history.loss ? toSeries(steps, history.loss) : null;
  const lrHistory = history.lr ? toSeries(steps, history.lr) : null;
  const gradNormHistory =
    history.grad_norm && history.grad_norm_steps
      ? toSeries(history.grad_norm_steps, history.grad_norm)
      : null;
  const evalLossHistory =
    history.eval_loss && history.eval_steps
      ? toSeries(history.eval_steps, history.eval_loss)
      : null;

  return { lossHistory, lrHistory, gradNormHistory, evalLossHistory };
}

export const useTrainingRuntimeStore = create<TrainingRuntimeStore>()(
  (set) => ({
    ...initialState,

    setStopRequested: (value) =>
      set((state) => ({
        stopRequested: value,
        isStarting: value ? false : state.isStarting,
        resetGeneration:
          value && !state.stopRequested
            ? state.resetGeneration + 1
            : state.resetGeneration,
      })),
    setHydrating: (value) => set({ isHydrating: value }),
    setHasHydrated: (value) => set({ hasHydrated: value }),
    tryBeginStarting: (startRequestId) => {
      let acquired = false;
      set((state) => {
        if (!startRequestId || isTrainingStartPending(state)) {
          return state;
        }
        acquired = true;
        return { isStarting: true, startRequestId, modelDownloadRepoId: null };
      });
      return acquired;
    },
    setStarting: (value) =>
      set((state) => ({
        isStarting: value,
        startRequestId: value ? state.startRequestId : null,
      })),
    setStartError: (value) => set({ startError: value }),
    setStartResources: (
      startModelName,
      startDatasetName,
      startFromResume = false,
      startProjectName = null,
      startHfToken = null,
    ) =>
      set({
        startModelName,
        startDatasetName,
        startHfToken,
        startProjectName,
        startFromResume,
      }),
    setSseConnected: (value) => set({ sseConnected: value }),
    setLastEventId: (value) => set({ lastEventId: value }),

    resetRuntime: () =>
      set((state) => ({
        ...initialState,
        hasHydrated: state.hasHydrated,
        configureRequest: state.configureRequest,
        lossHistory: [],
        lrHistory: [],
        gradNormHistory: [],
        evalLossHistory: [],
        rlHistory: [],
        rlMetricHistory: [],
        resetGeneration: state.resetGeneration + 1,
      })),

    setStartPending: (jobId, message, startRequestId = null) =>
      set((state) => {
        if (jobId !== null && state.jobId === jobId) {
          return {
            isStarting: false,
            startRequestId,
            startError: null,
          };
        }
        return {
          ...state,
          jobId,
          message,
          error: null,
          warnings: [],
          parallel: null,
          startError: null,
          phase: "configuring",
          drafterProgress: null,
          modelDownloadRepoId: null,
          isStarting: false,
          startRequestId,
          sseConnected: false,
          firstStepReceived: false,
          lastEventId: null,
          currentStep: 0,
          totalSteps: 0,
          currentEpoch: 0,
          currentLoss: 0,
          currentLearningRate: 0,
          progressPercent: 0,
          elapsedSeconds: null,
          etaSeconds: null,
          sessionStartStep: 0,
          currentGradNorm: null,
          currentNumTokens: null,
          outputDir: null,
          lossHistory: [],
          lrHistory: [],
          gradNormHistory: [],
          evalLossHistory: [],
          rlHistory: [],
          rlMetricHistory: [],
          resetGeneration: state.resetGeneration + 1,
        };
      }),

    setRuntimeError: (message) =>
      set((state) => ({
        error: message,
        phase: "error",
        isStarting: false,
        startRequestId: null,
        startError: null,
        sseConnected: false,
        resetGeneration: state.resetGeneration + 1,
      })),

    setSelectedHistoryRunId: (selectedHistoryRunId) =>
      set({ selectedHistoryRunId }),

    setCurrentRunViewActive: (currentRunViewActive) =>
      set({ currentRunViewActive }),

    applyStatus: (payload) =>
      set((state) => {
        const unmatchedLocalStart =
          !state.isStarting &&
          state.startRequestId !== null &&
          payload.start_request_id !== state.startRequestId;
        const authoritativeDifferentStart =
          payload.is_training_running ||
          ACTIVE_TRAINING_PHASES.has(payload.phase) ||
          Boolean(payload.start_request_id?.trim());
        if (unmatchedLocalStart && !authoritativeDifferentStart) {
          return state;
        }
        const nextJobId = payload.job_id || state.jobId;
        const changedJob =
          payload.job_id.length > 0 && payload.job_id !== state.jobId;
        const localStartStatus =
          state.startRequestId !== null &&
          payload.start_request_id === state.startRequestId;
        const pendingStartRequestId =
          payload.start_request_state === "pending"
            ? payload.start_request_id?.trim() || null
            : null;
        const nextStartRequestId = state.isStarting
          ? state.startRequestId
          : pendingStartRequestId;
        const rlLogHistory = rlLogHistoryFromStatus(payload);
        const runtimeState = changedJob
          ? {
              ...state,
              jobId: payload.job_id,
              warnings: [],
              parallel: null,
              isStarting: state.isStarting,
              startModelName: localStartStatus ? state.startModelName : null,
              startDatasetName: localStartStatus
                ? state.startDatasetName
                : null,
              startProjectName: localStartStatus
                ? state.startProjectName
                : null,
              startFromResume: localStartStatus ? state.startFromResume : false,
              sseConnected: false,
              firstStepReceived: false,
              lastEventId: null,
              currentStep: 0,
              totalSteps: 0,
              currentEpoch: 0,
              currentLoss: 0,
              currentLearningRate: 0,
              progressPercent: 0,
              elapsedSeconds: null,
              etaSeconds: null,
              sessionStartStep: 0,
              currentGradNorm: null,
              currentNumTokens: null,
              outputDir: null,
              lossHistory: [],
              lrHistory: [],
              gradNormHistory: [],
              evalLossHistory: [],
              rlHistory: [],
              rlMetricHistory: [],
              resetGeneration: state.resetGeneration + 1,
              stopRequested: false,
            }
          : state;
        const metricHistory = applyMetricHistoryFromStatus(payload);
        const warnings = normalizeWarnings(payload.warnings);
        const nextWarnings = warnings
          ? preserveEqualStrings(runtimeState.warnings, warnings)
          : runtimeState.warnings;
        const detailStep = toFiniteNumber(payload.details?.step);
        const detailTotal = toFiniteNumber(payload.details?.total_steps);
        const detailLoss = toFiniteNumber(payload.details?.loss);
        const detailLr = toFiniteNumber(payload.details?.learning_rate);
        const detailEpoch = toFiniteNumber(payload.details?.epoch);
        const canApplyDetailMetrics =
          detailStep !== null && detailStep >= runtimeState.currentStep;
        const stopRequested = payload.is_training_running
          ? runtimeState.stopRequested
          : false;

        return {
          ...runtimeState,
          jobId: nextJobId,
          startRequestId: nextStartRequestId,
          phase: payload.phase,
          isTrainingRunning: payload.is_training_running,
          stopRequested,
          evalEnabled: payload.eval_enabled ?? runtimeState.evalEnabled,
          message: payload.message,
          error: payload.error,
          warnings: nextWarnings,
          parallel: nextRunParallel(runtimeState.parallel, payload),
          currentStep:
            detailStep !== null
              ? Math.max(detailStep, runtimeState.currentStep, 0)
              : runtimeState.currentStep,
          totalSteps:
            detailTotal !== null && detailTotal > 0
              ? Math.max(detailTotal, runtimeState.totalSteps)
              : runtimeState.totalSteps,
          currentLoss:
            canApplyDetailMetrics && detailLoss !== null
              ? detailLoss
              : runtimeState.currentLoss,
          currentLearningRate:
            canApplyDetailMetrics && detailLr !== null
              ? detailLr
              : runtimeState.currentLearningRate,
          currentEpoch:
            canApplyDetailMetrics && detailEpoch !== null
              ? Math.max(detailEpoch, runtimeState.currentEpoch)
              : runtimeState.currentEpoch,
          drafterProgress: payload.phase === "training_drafter" ? payload.details?.drafter ?? null : null,
          modelDownloadRepoId: payload.details?.model_download_repo_id ?? null,
          outputDir:
            payload.details?.output_dir !== undefined
              ? payload.details.output_dir
              : runtimeState.outputDir,
          lossHistory: metricHistory.lossHistory
            ? mergeSeries(runtimeState.lossHistory, metricHistory.lossHistory)
            : runtimeState.lossHistory,
          lrHistory: metricHistory.lrHistory
            ? mergeSeries(runtimeState.lrHistory, metricHistory.lrHistory)
            : runtimeState.lrHistory,
          gradNormHistory: metricHistory.gradNormHistory
            ? mergeSeries(
                runtimeState.gradNormHistory,
                metricHistory.gradNormHistory,
              )
            : runtimeState.gradNormHistory,
          evalLossHistory: metricHistory.evalLossHistory
            ? mergeSeries(
                runtimeState.evalLossHistory,
                metricHistory.evalLossHistory,
              )
            : runtimeState.evalLossHistory,
          rlHistory: mergeRlHistory(
            runtimeState.rlHistory,
            rlLogHistory ? undefined : (payload.metric_history?.rl as RlMetricPoint[] | undefined),
          ),
          rlMetricHistory: mergeRlLogHistory(
            runtimeState.rlMetricHistory,
            rlLogHistory,
          ),
        };
      }),

    applyMetrics: (payload: TrainingMetricsResponse) =>
      set((state) => {
        if (!isTrainingProgressForJob(state.jobId, payload.job_id)) {
          return state;
        }
        const lossHistory = toSeries(
          payload.step_history,
          payload.loss_history,
        );
        const lrHistory = toSeries(payload.step_history, payload.lr_history);
        const gradNormHistory = toSeries(
          payload.grad_norm_step_history,
          payload.grad_norm_history,
        );
        const latestStep =
          payload.current_step ??
          (payload.step_history.length > 0
            ? payload.step_history[payload.step_history.length - 1]
            : null);
        const normalizedLatestStep = toFiniteNumber(latestStep);
        const latestLoss = toFiniteNumber(payload.current_loss);
        const latestLearningRate = toFiniteNumber(payload.current_lr);
        const canApplyCurrentMetrics =
          normalizedLatestStep !== null &&
          normalizedLatestStep >= state.currentStep;

        return {
          ...state,
          lossHistory: mergeSeries(state.lossHistory, lossHistory),
          lrHistory: mergeSeries(state.lrHistory, lrHistory),
          gradNormHistory: mergeSeries(state.gradNormHistory, gradNormHistory),
          currentStep:
            normalizedLatestStep !== null
              ? Math.max(normalizedLatestStep, state.currentStep)
              : state.currentStep,
          currentLoss:
            canApplyCurrentMetrics && latestLoss !== null
              ? latestLoss
              : state.currentLoss,
          currentLearningRate:
            canApplyCurrentMetrics && latestLearningRate !== null
              ? latestLearningRate
              : state.currentLearningRate,
        };
      }),

    applyProgress: (payload: TrainingProgressPayload, eventId?: number) =>
      set((state) => {
        if (!isTrainingProgressForJob(state.jobId, payload.job_id)) {
          return state;
        }
        const payloadStep = toFiniteNumber(payload.step);
        const normalizedEventId = toFiniteNumber(eventId);
        if (
          payloadStep === null ||
          payloadStep < state.currentStep ||
          (normalizedEventId !== null &&
            state.lastEventId !== null &&
            normalizedEventId < state.lastEventId)
        ) {
          return state;
        }
        const step = Math.max(payloadStep, 0);
        const currentLoss = toFiniteNumber(payload.loss);
        const currentLearningRate = toFiniteNumber(payload.learning_rate);
        const currentGradNorm = toFiniteNumber(payload.grad_norm);
        const evalLoss = toFiniteNumber(payload.eval_loss);
        const totalSteps = toFiniteNumber(payload.total_steps);
        const progressPercent = toFiniteNumber(payload.progress_percent);
        const currentEpoch = toFiniteNumber(payload.epoch);
        const rlLogValues = isRlLogRecord(payload.rl_metrics)
          ? (payload.rl_metrics as RlLogValues)
          : null;

        return {
          ...state,
          currentStep: step,
          totalSteps:
            totalSteps !== null && totalSteps > 0
              ? Math.max(totalSteps, state.totalSteps)
              : state.totalSteps,
          // A null loss at a new step means non-finite; clear rather than keep a stale value.
          currentLoss:
            currentLoss ??
            (step > state.currentStep ? null : state.currentLoss),
          currentLearningRate: currentLearningRate ?? state.currentLearningRate,
          progressPercent:
            progressPercent !== null
              ? Math.max(
                  state.progressPercent,
                  Math.min(Math.max(progressPercent, 0), 100),
                )
              : state.progressPercent,
          currentEpoch:
            currentEpoch !== null
              ? Math.max(currentEpoch, state.currentEpoch)
              : state.currentEpoch,
          elapsedSeconds: payload.elapsed_seconds,
          etaSeconds: payload.eta_seconds,
          sessionStartStep:
            payload.session_start_step ?? state.sessionStartStep,
          currentGradNorm,
          currentNumTokens: payload.num_tokens,
          firstStepReceived: state.firstStepReceived || step > 0,
          lastEventId:
            normalizedEventId !== null
              ? Math.max(
                  normalizedEventId,
                  state.lastEventId ?? normalizedEventId,
                )
              : state.lastEventId,
          lossHistory:
            step > 0 && currentLoss !== null
              ? upsertPoint(state.lossHistory, step, currentLoss)
              : state.lossHistory,
          lrHistory:
            step > 0 && currentLearningRate !== null
              ? upsertPoint(state.lrHistory, step, currentLearningRate)
              : state.lrHistory,
          gradNormHistory:
            step > 0 && currentGradNorm !== null
              ? upsertPoint(state.gradNormHistory, step, currentGradNorm)
              : state.gradNormHistory,
          evalLossHistory:
            step > 0 && evalLoss !== null
              ? upsertPoint(state.evalLossHistory, step, evalLoss)
              : state.evalLossHistory,
          rlHistory:
            step > 0 && payload.rl_metrics && !rlLogValues
              ? upsertRlPoint(state.rlHistory, {
                  step,
                  ...(payload.rl_metrics as RlMetrics),
                })
              : state.rlHistory,
          rlMetricHistory:
            step > 0 && rlLogValues
              ? upsertRlLogPoint(state.rlMetricHistory, step, rlLogValues)
              : state.rlMetricHistory,
        };
      }),
  }),
);

// startHfToken outlives a logout and reconcile() remounts without reloading, so clear it.
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    useTrainingRuntimeStore.getState().resetRuntime();
    useTrainingRuntimeStore.setState({
      startHfToken: null,
      startModelName: null,
      modelDownloadRepoId: null,
      startDatasetName: null,
      startProjectName: null,
    });
  });
}

export function shouldShowTrainingView(state: TrainingRuntimeStore): boolean {
  return (
    state.phase !== "idle" ||
    state.isTrainingRunning ||
    state.isStarting ||
    state.lossHistory.length > 0 ||
    state.currentStep > 0
  );
}
