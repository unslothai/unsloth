// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


export const SWITCHING_MODEL_NOTICE = "Switching models";
export const RELOAD_AND_GENERATE_LABEL = "Reload and generate";

export interface GenerateGateInput {
  busy: string | null;
  presetsHydrated: boolean;
  loaded: boolean;
  canRecallModel: boolean;
  external: boolean;
  switching: boolean;
  loraReload: string | null;
  loraNote?: string | null;
  queueWaiting: boolean;
  canQueue: boolean;
  computerProblem?: string | null;
  toolProblem?: string | null;
  missing?: string | null;
}

export interface GenerateGate {
  disabled: boolean;
  action: "generate" | "queue" | "reload";
  label: string;
  notice: string | null;
}

export function generateGate(input: GenerateGateInput): GenerateGate {
  if (input.computerProblem)
    return { disabled: true, action: "generate", label: "Generate", notice: input.computerProblem };
  if (input.toolProblem)
    return {
      disabled: true,
      action: "generate",
      label: "Generate",
      notice: input.busy === null ? input.toolProblem : null,
    };
  const switching = input.switching && !input.external;
  const reload = !input.external && input.loaded ? input.loraReload : null;
  const action: GenerateGate["action"] = reload
    ? "reload"
    : input.queueWaiting && input.canQueue
      ? "queue"
      : "generate";
  const missing = action === "reload" ? null : (input.missing ?? null);
  const disabled =
    missing !== null ||
    input.busy !== null ||
    !input.presetsHydrated ||
    switching ||
    (!input.loaded && !input.canRecallModel && !input.external);
  return {
    disabled,
    action,
    label: action === "reload" ? RELOAD_AND_GENERATE_LABEL : action === "queue" ? "Queue" : "Generate",
    notice: input.busy !== null ? null : switching && input.loaded ? SWITCHING_MODEL_NOTICE : reload || missing || input.loraNote || null,
  };
}

/** Take back a pick released while newest, else Generate stays held. */
export function pickReleasedWhileNewest(
  guard: { holds(token: number): boolean; isLatest(token: number): boolean },
  token: number | undefined,
): boolean {
  return token !== undefined && token !== 0 && !guard.holds(token) && guard.isLatest(token);
}
