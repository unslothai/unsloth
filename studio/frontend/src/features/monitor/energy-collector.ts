// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect } from "react";
import { create } from "zustand";
import { fetchSystemInfo } from "@/hooks/use-system";
import { getEnergyMonitor } from "@/features/chat/api/chat-api";
import {
  type Plan,
  type Disk,
  energyStore,
  key,
  liveKey,
  day,
  type Sample,
  type RequestWindow,
  book,
  initial,
  valid,
  watts,
  record,
  nextDelay,
  samplerLifecycle,
  snapshotFull,
  erase,
} from "./electricity";

let store: ReturnType<typeof energyStore> | undefined;
function db() {
  return (store ??= energyStore(localStorage));
}
function write<T>(fn: () => T) {
  if (!navigator.locks)
    throw Error("Energy tracking requires a secure context with Web Locks.");
  return navigator.locks.request(key + ".write", fn);
}
type State = Disk & {
  sample: Sample | null;
  session: string;
  error: string;
  tracking: boolean;
  busy: boolean;
};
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
function publish(d: Disk) {
  const s = usePower.getState();
  const session = s.tracking ? s.session : d.history.session ?? d.history.days[day(d.history.last)]?.session ?? "";
  usePower.setState({ ...d, session, error: "" });
}
export async function changePlan(plan: Plan, expected: number) {
  await write(() => {
    const d = db().read();
    if (d.revision !== expected) throw Error("revision");
    if (!valid(plan))
      throw Error("Check rates, efficiency and the order of your intervals.");
    if (
      plan.currency !== d.plan.currency &&
      Object.values(d.history.days).some((row) => row.sum.cost > 0)
    )
      throw Error("currency");
    if (d.plan.enabled !== plan.enabled) {
      d.history.paused = true;
      if (d.history.pending) d.history.generation.incomplete = true;
      d.history.pending = false;
      d.history.running = [];
    }
    publish(db().checkpoint({ ...d, plan }));
    usePower.setState({ sample: null, busy: false });
  });
}
export async function removeDays(from: string, to: string, expected: number) {
  await write(() => {
    const d = db().read();
    if (d.revision !== expected) throw Error("revision");
    erase(d.history, from, to);
    d.history.paused = true;
    publish(db().checkpoint(d));
  });
}
function sensor(w: number | null | undefined) {
  return w != null && Number.isFinite(w) && w >= 0 ? w : null;
}
export function EnergyCollector() {
  const enabled = usePower((s) => s.plan.enabled);
  useEffect(() => {
    const sync = () => {
      try {
        publish(db().read());
      } catch {
        failed();
      }
    };
    sync();
    const onStorage = (event: StorageEvent) => {
      if (event.key === liveKey && event.newValue) {
        try {
          publish(db().read(false, day(Date.now())));
        } catch {
          failed();
        }
      } else if (event.key === key || event.key === null) sync();
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);
  useEffect(() => {
    if (!enabled) return;
    return samplerLifecycle(document, window, collect);
  }, [enabled]);
  return null;
}

function collect() {
    let cancelled = false,
      timer: number | undefined;
    let session = String(performance.timeOrigin);
    const controller = new AbortController();
    let release: () => void = () => {};
    const run = async () => {
      if (cancelled) return;
      usePower.setState({ session, tracking: true });
      let starting = true;
      let lastServer = 0;
      let cursor: string | undefined;
      let legacy = false;
      let previous: Sample | null = null,
        revision = -1;
      const tick = async () => {
        const started = performance.now();
        let earliestCpuPoll = started;
        try {
          const d = usePower.getState();
          if (!d.plan.enabled) return;
          // Bound the optional API read independently. A slow monitor cannot stall
          // sampling, and its completion time never becomes the sensor timestamp.
          const monitor = getEnergyMonitor(cursor).catch(() => null);
          // The server ages a GPU probe from completion. Using the full poll
          // period here can reuse the previous reading on every other tick.
          const system = await fetchSystemInfo({ force: true, gpuMaxAgeMs: 1000 });
          const measured = Date.now(), mono = performance.now();
          if (cancelled) return;
          let deadline: number | undefined;
          const api = await Promise.race([
            monitor,
            new Promise<null>(resolve => {
              deadline = window.setTimeout(() => resolve(null),
                Math.max(0, 2500 - (performance.now() - started)));
            }),
          ]).finally(() => window.clearTimeout(deadline));
          if (cancelled) return;
          const gpu = system?.gpu?.available
            ? system.gpu
            : system?.inference_gpu;
          const devices = gpu?.available ? gpu.devices : [],
            draws = devices.map((x) => sensor(x.power_draw_w));
          const cpu = system?.cpu as {
            power_draw_w?: number;
            sampled_at_ms?: number;
            sample_age_ms?: number;
          } | undefined;
          const age = cpu?.sample_age_ms ?? 0;
          const sample: Sample = {
            t: measured, mono, zone: new Date(measured).getTimezoneOffset(),
            cpuStamp: cpu?.sampled_at_ms,
            cpu: age >= 0 && age <= 8000 ? sensor(cpu?.power_draw_w) : null,
            gpu:
              draws.length && draws.every((x) => x != null)
                ? draws.reduce<number>((s, x) => s + (x ?? 0), 0)
                : null,
          };
          // A slow /system response can consume the whole three-second period.
          // Leave one LHM publication (2 s plus jitter) after the actual reading.
          // Time spent awaiting the optional request monitor counts towards it.
          if (d.plan.mode !== "gpu" && sample.cpu != null && sample.cpuStamp != null)
            earliestCpuPoll = mono + 2500;
          const requests: RequestWindow[] = [];
          // Map both polling boundaries onto the same server clock. A completed
          // request belongs to exactly one window, even if response latency varies.
          const serverNow = api?.server_time
            ? api.server_time * 1000
            : sample.t;
          const serverBefore =
            lastServer || serverNow - (sample.t - (previous?.t ?? sample.t));
          const localBefore = previous?.t ?? sample.t;
          const uncertain = !api || api.logging_enabled === false ||
            api.partial === true || legacy !== !!api.legacy ||
            serverNow <= serverBefore || (!!api.legacy && snapshotFull(api.entries ?? [], serverBefore));
          const localTime = (seconds: number) =>
            localBefore + ((seconds * 1000 - serverBefore) * (sample.t - localBefore)) /
              Math.max(1, serverNow - serverBefore);
          for (const e of api?.entries ?? []) {
            if (e.kind === "lifecycle") continue;
            if (e.finished_at && e.finished_at * 1000 <= serverBefore && api?.legacy) continue;
            const end = e.finished_at
              ? Math.min(sample.t, localTime(e.finished_at))
              : sample.t;
            requests.push({
              id: e.id,
              partial:
                uncertain || !lastServer ||
                serverNow <= serverBefore ||
                api?.logging_enabled === false ||
                e.status === "error" ||
                e.status === "cancelled" ||
                (e.status === "completed" && (!e.finished_at || e.completion_tokens == null)),
              start: localTime(e.started_at),
              end,
              tokens: e.completion_tokens ?? 0,
              done: e.status !== "running",
            });
          }
          if (!previous && !d.history.paused && d.history.last && d.history.last < sample.t &&
              d.history.days[day(d.history.last)]?.session === session && !d.sample &&
              sample.t - d.history.last > 15000) {
            previous = { t: d.history.last, zone: new Date(d.history.last).getTimezoneOffset(),
              cpu: null, gpu: null };
            revision = d.revision;
          }
          // A Desktop sensor may start after the UI. Wait for the first usable
          // baseline only on a fresh session. Retain the original boundary for
          // real outages or completions that arrive while the meter is starting.
          if (starting) {
            const warmup = previous ? sample.t - previous.t : 0;
            if (requests.length || d.history.pending || d.history.session === session ||
                warmup < 0 || warmup >= 15000 || (previous && revision !== d.revision)) {
              starting = false;
            } else if (watts(d.plan, sample) == null) {
              if (!previous) {
                previous = sample;
                revision = d.revision;
                cursor = api?.cursor;
                legacy = !!api?.legacy;
                lastServer = api && api.logging_enabled !== false ? serverNow : 0;
              }
              usePower.setState({ sample: null, busy: false, error: "" });
              return;
            } else {
              previous = null;
              starting = false;
            }
          }
          if (previous && revision === d.revision) {
            const before = previous;
            let committedRevision: number | undefined;
            await write(() => {
              if (cancelled) return;
              const latest = db().read(false, day(sample.t));
              if (latest.revision !== revision || !latest.plan.enabled) {
                publish(latest);
                return;
              }
              const h = latest.history;
              // Never mutate a published snapshot, even on quota failure.
              for (const date of new Set([day(before.t), day(sample.t)])) {
                const row = h.days[date];
                if (row)
                  h.days[date] = {
                    ...row,
                    sum: { ...row.sum },
                    run: { ...row.run },
                  };
              }
              h.generation = { ...h.generation };
              if (!h.last || h.paused) h.last = before.t;
              // A new leader or resumed page can also see a corrected wall clock.
              if (h.last > before.t && before.mono != null) {
                h.last = before.t;
                if (h.pending) h.generation.incomplete = true;
                h.pending = false;
                h.running = [];
              }
              h.legacy = !!api?.legacy;
              record(h, latest.plan, before, sample, session, requests, uncertain);
              if (h.last === sample.t) {
                const updated = db().append(latest, before.t);
                committedRevision = updated.revision;
                publish(updated);
              }
            });
            if (cancelled) return;
            if (committedRevision !== undefined) {
              revision = committedRevision;
            } else if (usePower.getState().revision !== d.revision) {
              previous = null;
              lastServer = 0;
              return;
            }
          } else revision = d.revision;
          // Acknowledge the sensor and completion cursor together only after a
          // successful write. A retry replays the same uncommitted interval.
          cursor = api?.cursor;
          legacy = !!api?.legacy;
          lastServer = api && api.logging_enabled !== false ? serverNow : 0;
          previous = sample;
          usePower.setState({
            sample,
            busy: requests.some((q) => !q.done),
            error: "",
          });
        } catch {
          // Keep the last durable baseline. record() marks outages over 15 s.
          if (!cancelled) failed();
        } finally {
          if (!cancelled) {
            const now = performance.now();
            timer = window.setTimeout(tick, Math.max(nextDelay(now - started), earliestCpuPoll - now));
          }
        }
      };
      void tick();
      await new Promise<void>((resolve) => {
        release = resolve;
      });
    };
    if (navigator.locks) {
      const signal = controller.signal;
      // Web Locks forbids combining ifAvailable and signal. Only the queued
      // request can be aborted, so check lifetime again inside the probe.
      void navigator.locks.request(key, {ifAvailable:true}, async lock => {
        if (cancelled) return;
        if (lock) return run();
        // Follow the current session when ownership moves between live tabs.
        return navigator.locks.request(key, {signal}, () => {
          if (cancelled) return;
          const d = db().read(false, day(Date.now()));
          session = d.history.session || session;
          publish(d);
          return run();
        });
      }).catch(() => { if (!cancelled) failed(); });
    } else failed();
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
      release();
      usePower.setState({ tracking: false, sample: null, busy: false });
    };
}
