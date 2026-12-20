// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect } from "react";
import { create } from "zustand";
import { fetchSystemInfo } from "@/hooks/use-system";
import { getApiMonitor } from "@/features/chat/api/chat-api";
import {
  type Plan,
  type Book,
  type Sample,
  type RequestWindow,
  book,
  initial,
  valid,
  record,
  erase,
} from "./electricity";

const key = "studio.electricity.v1";
type Disk = { plan: Plan; history: Book; revision: number };
type State = Disk & {
  sample: Sample | null;
  session: string;
  error: string;
  tracking: boolean;
  busy: boolean;
};
function read(): Disk {
  const raw = localStorage.getItem(key);
  if (!raw) return { plan: initial, history: book(), revision: 0 };
  const data = JSON.parse(raw);
  if (!valid(data.plan) || !data.history?.days || !data.history.generation)
    throw Error("Invalid statistics");
  return data;
}
export const usePower = create<State>(() => ({
  plan: initial,
  history: book(),
  revision: 0,
  sample: null,
  session: "",
  error: "",
  tracking: false,
  busy: false,
}));
const failed = () =>
  usePower.setState({
    error: "Local statistics unavailable. Check storage access and free space.",
  });
function save(d: Disk) {
  localStorage.setItem(key, JSON.stringify(d));
  usePower.setState({ ...d, error: "" });
}
export function changePlan(plan: Plan) {
  const d = read();
  if (!valid(plan))
    throw Error("Check rates, efficiency and the order of your intervals.");
  if (
    plan.currency !== d.plan.currency &&
    Object.values(d.history.days).some((row) => row.sum.cost > 0)
  )
    throw Error(
      "Clear priced history before changing currency. No exchange rate is applied.",
    );
  save({ ...d, plan, revision: d.revision + 1 });
  usePower.setState({ sample: null });
}
export function removeDays(from: string, to: string) {
  const d = read();
  erase(d.history, from, to);
  save({ ...d, revision: d.revision + 1 });
}
function sensor(w: number | null | undefined) {
  return w != null && Number.isFinite(w) && w >= 0 ? w : null;
}
export function EnergyCollector() {
  const enabled = usePower((s) => s.plan.enabled);
  useEffect(() => {
    const sync = () => {
      try {
        usePower.setState({ ...read(), error: "" });
      } catch {
        failed();
      }
    };
    sync();
    const onStorage = (event: StorageEvent) => {
      if (event.key === key || event.key === null) sync();
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);
  useEffect(() => {
    if (!enabled) return;
    let cancelled = false,
      timer: number | undefined;
    const session = String(performance.timeOrigin);
    let release: () => void = () => {};
    const run = async () => {
      if (cancelled) return;
      usePower.setState({ session, tracking: true });
      let lastServer = 0;
      let previous: Sample | null = null,
        revision = -1;
      const tick = async () => {
        try {
          const d = read();
          if (!d.plan.enabled) return;
          const [system, api] = await Promise.all([
            fetchSystemInfo({ force: true, gpuMaxAgeMs: 3000 }),
            Promise.race([
              getApiMonitor().catch(() => null),
              new Promise<null>((resolve) =>
                window.setTimeout(() => resolve(null), 5000),
              ),
            ]),
          ]);
          if (cancelled || read().revision !== d.revision) return;
          const gpu = system?.gpu?.available
            ? system.gpu
            : system?.inference_gpu;
          const devices = gpu?.available ? gpu.devices : [],
            draws = devices.map((x) => sensor(x.power_draw_w));
          const sample: Sample = {
            t: Date.now(),
            cpu: sensor(
              (system?.cpu as { power_draw_w?: number } | undefined)
                ?.power_draw_w,
            ),
            gpu:
              draws.length && draws.every((x) => x != null)
                ? draws.reduce<number>((s, x) => s + (x ?? 0), 0)
                : null,
          };
          const requests: RequestWindow[] = [];
          // Map both polling boundaries onto the same server clock. A completed
          // request belongs to exactly one window, even if response latency varies.
          const serverNow = api?.server_time
            ? api.server_time * 1000
            : sample.t;
          const serverBefore =
            lastServer || serverNow - (sample.t - (previous?.t ?? sample.t));
          const localBefore = previous?.t ?? sample.t;
          const localTime = (seconds: number) =>
            localBefore +
            Math.round(
              ((seconds * 1000 - serverBefore) * (sample.t - localBefore)) /
                Math.max(1, serverNow - serverBefore),
            );
          for (const e of api?.entries ?? []) {
            if (
              e.kind === "lifecycle" ||
              (!e.completion_tokens &&
                e.status !== "running" &&
                e.completion_tokens == null)
            )
              continue;
            if (e.finished_at && e.finished_at * 1000 <= serverBefore) continue;
            const end = e.finished_at
              ? Math.min(sample.t, localTime(e.finished_at))
              : sample.t;
            requests.push({
              start: localTime(e.started_at),
              end,
              tokens: e.completion_tokens ?? 0,
              done: e.status !== "running",
            });
          }
          lastServer = api ? serverNow : 0;
          if (previous && revision === d.revision) {
            record(d.history, d.plan, previous, sample, session, requests);
            save(d);
          }
          previous = sample;
          revision = d.revision;
          usePower.setState({
            sample,
            busy: requests.some((q) => !q.done),
            error: "",
          });
        } catch {
          previous = null;
          failed();
        } finally {
          if (!cancelled) timer = window.setTimeout(tick, 3000);
        }
      };
      void tick();
      await new Promise<void>((resolve) => {
        release = resolve;
      });
    };
    if (navigator.locks) void navigator.locks.request(key, run).catch(failed);
    else void run();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      release();
      usePower.setState({ tracking: false, sample: null });
    };
  }, [enabled]);
  return null;
}
