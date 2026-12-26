// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A new Studio installs the Data Recipes packages with the first request that needs them. The server
 * answers 503 with this code; the request waits here for the install and is then sent again. */
const PACKAGES_PROBLEM = "data_recipes_installing";
const POLL_MS = 1000;

export type PackagesStatus = {
  installed: boolean;
  state: "idle" | "running" | "done" | "failed" | "cancelled";
  phase?: "preparing" | "waiting" | "downloading" | "installing";
  packages?: string[];
  done?: number;
  total?: number;
  reason?: "offline" | "disk_full" | "failed" | null;
};

export type PackagesAction = "packages" | "packages/install" | "packages/cancel";

export function packagesPercent(status: PackagesStatus): number {
  if (status.phase === "installing") return 90;
  if (status.phase === "downloading" && status.total) {
    return Math.round(10 + (75 * (status.done ?? 0)) / status.total);
  }
  return 5;
}

async function needsPackages(response: Response): Promise<boolean> {
  if (response.status !== 503) return false;
  try {
    const body = (await response.clone().json()) as {
      detail?: { code?: string };
    };
    return body.detail?.code === PACKAGES_PROBLEM;
  } catch {
    return false;
  }
}

export function createPackagesGate(deps: {
  ask: (action: PackagesAction) => Promise<PackagesStatus>;
  /** null closes the dialog. */
  show: (status: PackagesStatus | null) => void;
  refusal: () => string;
  sleep?: (ms: number) => Promise<void>;
}) {
  const sleep =
    deps.sleep ?? ((ms) => new Promise<void>((done) => setTimeout(done, ms)));
  let waiting: Promise<void> | null = null;
  let answer: ((again: boolean) => void) | null = null;
  let cancelled = false;

  async function untilInstalled(): Promise<void> {
    cancelled = false;
    let action: PackagesAction = "packages";
    let lost = 0;
    deps.show({ installed: false, state: "running", phase: "preparing" });
    while (!cancelled) {
      let status: PackagesStatus;
      try {
        status = await deps.ask(action);
        lost = 0;
      } catch (error) {
        // A busy server can miss a few polls; the install goes on without them.
        lost += 1;
        if (lost > 30) throw error;
        await sleep(POLL_MS);
        continue;
      }
      action = "packages";
      if (status.installed) return;
      if (cancelled) break;
      if (status.state === "running") {
        deps.show(status);
        await sleep(POLL_MS);
        continue;
      }
      // Failed, or stopped from another page.
      deps.show({ ...status, state: "failed" });
      const again = await new Promise<boolean>((resolve) => {
        answer = resolve;
      });
      answer = null;
      if (!again) break;
      deps.show({ installed: false, state: "running", phase: "preparing" });
      action = "packages/install";
    }
    throw new Error(deps.refusal());
  }

  return {
    async send(request: () => Promise<Response>): Promise<Response> {
      const response = await request();
      if (!(await needsPackages(response))) return response;
      waiting ??= untilInstalled().finally(() => {
        waiting = null;
        deps.show(null);
      });
      await waiting;
      return request();
    },
    retry(): void {
      answer?.(true);
    },
    cancel(): void {
      if (answer) {
        answer(false);
        return;
      }
      cancelled = true;
      void deps.ask("packages/cancel").catch(() => undefined);
    },
  };
}
