// SPDX-License-Identifier: AGPL-3.0-only
// Loaded for a confirmed legacy server or an existing local Desktop archive.
import type { BrowserMeter } from "./energy-collector.ts";
import { getAuthSessionMark } from "@/features/auth";
import {
  day, deferred, watts,
  type Disk, type RequestWindow, type Sample,
} from "./electricity.ts";
import { freshPackage, syncClock, translateGpuTrace, type ClockSync } from "./sensor-energy.ts";
import { fetchSystemInfo } from "@/hooks/use-system";
import { getEnergyMonitor } from "@/features/chat/api/chat-api";

import { nextDelay, record, snapshotFull } from "./energy-legacy.ts";
export { energyStore, erase, samplerLifecycle } from "./energy-legacy.ts";

function sensor(w: number | null | undefined) {
  return w != null && Number.isFinite(w) && w >= 0 ? w : null;
}
export function collect({
  owner, current, db, usePower, write, failed, changes, publish,
}: BrowserMeter) {
    const key = owner.key;
    const cancelled = () => controller.signal.aborted || !current() ||
      owner.mark !== getAuthSessionMark();
    let timer: number | undefined;
    let session = String(performance.timeOrigin);
    const controller = new AbortController();
    let release: () => void = () => {};
    const run = async () => {
      if (cancelled()) return;
      usePower.setState({ session, tracking: true });
      let starting = true;
      let lastServer = 0;
      let sync: ClockSync | undefined;
      let held: Sample | undefined;
      let tail: RequestWindow[] = [];
      const baseline = usePower.getState().history;
      const resume = baseline.session === session && !baseline.paused;
      let cursor = resume ? baseline.cursor : undefined;
      let outageFrom = resume ? baseline.outageFrom : undefined;
      let legacy = false;
      let pending: Disk["history"][typeof deferred];
      let previous: Sample | null = null,
        revision = -1;
      const tick = async () => {
        const started = performance.now();
        let earliestCpuPoll = started;
        try {
          const d = usePower.getState();
          if (!d.plan.enabled) return;
          const system = await fetchSystemInfo({
            force: true, gpuMaxAgeMs: 1000, powerHistory: d.plan.mode !== "cpu", cpuHistory: true,
          });
          const measured = Date.now(), mono = performance.now();
          if (cancelled()) return;
          // Read the cursor after the sensor boundary so a slow sensor cannot
          // hide a completion between polls. Keep the hardware timestamp fixed.
          let deadline: number | undefined;
          const api = await Promise.race([
            getEnergyMonitor(cursor).catch(() => null),
            new Promise<null>(resolve => {
              deadline = window.setTimeout(() => resolve(null), 2500);
            }),
          ]).finally(() => window.clearTimeout(deadline));
          if (cancelled()) return;
          const gpu = system?.gpu?.available
            ? system.gpu
            : system?.inference_gpu;
          const devices = gpu?.available ? gpu.devices : [],
            draws = devices.map((x) => sensor(x.power_draw_w));
          const cpu = system?.cpu as {
            power_draw_w?: number;
            sampled_at_ms?: number;
            sample_age_ms?: number;
            power_history?: [number, number][];
          } | undefined;
          const age = cpu?.sample_age_ms ?? 0;
          const sample: Sample = {
            t: measured, mono, zone: new Date(measured).getTimezoneOffset(),
            cpuStamp: cpu?.sampled_at_ms, cpuAge: age, cpuTrace: cpu?.power_history,
            gpuSet: JSON.stringify([gpu?.backend, gpu?.backend_cuda_visible_devices,
              devices.map((device, i) => JSON.stringify([device.index_kind, device.index,
                device.visible_ordinal ?? device.index ?? i, device.name, device.memory_total_gb])).sort()]),
            cpu: freshPackage(age) ? sensor(cpu?.power_draw_w) : null,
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
          // A single missed metadata poll is recoverable. Keep the hardware
          // point and ask for the same cursor before settling this interval.
          if (!api && cursor && previous && !held && measured - previous.t <= 4000) {
            held = sample;
            return;
          }
          const requests: RequestWindow[] = [];
          // Translation only. Stretching a server interval by the ratio of
          // polling delays changes the price of an otherwise identical request.
          const serverNow = api?.server_time ? api.server_time * 1000 : measured;
          const latency = performance.now() - mono;
          const observation = api?.server_time
            ? syncClock(sync, measured + latency, latency, serverNow) : undefined;
          const jump = observation?.jump ?? false;
          if (observation) sync = observation;
          const serverOffset = sync?.offset;
          sample.sync = sync;
          if (!jump && devices.length === 1 && d.plan.mode !== "cpu") {
            sample.gpuTrace = translateGpuTrace(system?.gpu_power_history, serverOffset);
          }
          const serverBefore = lastServer || serverNow - (measured - (previous?.t ?? measured));
          const uncertain = !api || api.logging_enabled === false || jump ||
            api.partial === true || legacy !== !!api.legacy ||
            serverNow <= serverBefore || (!!api.legacy && snapshotFull(api.entries ?? [], serverBefore));
          const localTime = (seconds: number) => seconds * 1000 + (serverOffset ?? 0);
          const nextTail: RequestWindow[] = [];
          const include = (q: RequestWindow) => {
            if (q.done && d.removed?.some(x=>q.end<=x.at && x.from<=day(q.end) && day(q.end)<=x.to)) return;
            if (q.done && q.end > measured) {
              // The monitor may see a completion just after this measurement.
              // Keep its tokens until the next sample covers the actual end.
              nextTail.push(q);
              if (q.start < measured) requests.push({...q, end: measured, done:false, tokens:0});
            } else requests.push(q);
          };
          const carried = new Set(tail.map(q => q.id));
          for (const q of tail) include(q);
          for (const e of api?.entries ?? []) {
            if (e.kind === "lifecycle" || carried.has(e.id)) continue;
            if (e.finished_at && e.finished_at * 1000 <= serverBefore && api?.legacy) continue;
            const end = e.finished_at
              ? localTime(e.finished_at)
              : sample.t;
            include({
              id: e.id,
              recovered: !api?.legacy && !!cursor && outageFrom != null && end > outageFrom,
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
              d.history.days[day(d.history.last)]?.session === session && !d.sample) {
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
                if (api) cursor = api.cursor;
                legacy = !!api?.legacy;
                lastServer = api && api.logging_enabled !== false ? serverNow : 0;
              }
              usePower.setState({ sample: null, busy: false, waiting: false, error: "" });
              return;
            } else {
              previous = null;
              starting = false;
            }
          }
          const edits = changes.filter(c => c.revision > revision && c.revision <= d.revision);
          const reset = previous && revision !== d.revision &&
            d.resetAt != null && previous.t <= d.resetAt;
          if (reset && d.resetAt != null && d.resetAt < sample.t) {
            // The post-delete interval has no power baseline. Only retain known completions.
            previous = {t:d.resetAt, zone:sample.zone, gpu:null, cpu:null};
            pending = undefined;
            held = undefined;
          }
          if (previous && (!reset || (d.resetAt != null && sample.t > d.resetAt))) {
            const unknownPlan = d.revision - revision !== edits.length;

            const before = unknownPlan ? {...previous, cpu:null, gpu:null} : previous;
            let committedRevision: number | undefined;
            let retry = false;
            await write(() => {
              if (cancelled()) return;
              const recoveredDay = requests.some(q => q.done && day(q.end) !== day(sample.t)) ||
                (pending?.cpuThrough != null && day(pending.cpuThrough) !== day(sample.t));
              const latest = recoveredDay ? db().read() : db().read(false, day(sample.t));
              if (latest.revision !== d.revision || !latest.plan.enabled) {
                publish(latest);
                retry = true;
                return;
              }
              const h = latest.history;
              const last = h.last || before.t;
              if (pending && !unknownPlan && !h.paused) h[deferred] = pending;
              // Never mutate a published snapshot, even on quota failure.
              for (const date of new Set([day(last), day(before.t), day(sample.t)])) {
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
              if (record(h, latest.plan, before, sample, session, requests, uncertain || unknownPlan, edits, held) === false) {
                held = sample;
                // Keep the durable cursor until a new sensor sample arrives,
                // but don't present the last completed group as the new one.
                if (requests.some(q => q.start >= h.last) || nextTail.some(q => q.start >= h.last)) {
                  usePower.setState({ waiting: true, busy: true });
                }
                retry = true;
                return;
              }
              if (h.last === sample.t || h[deferred]?.through === sample.t) {
                if (api) {
                  // If a completed event still awaits a sensor endpoint, retain the
                  // earlier cursor for handoff. Replays before h.last are ignored.
                  h.cursor = nextTail.length || h[deferred]?.requests.length ? cursor : api.cursor;
                  delete h.outageFrom;
                } else if (cursor) h.outageFrom ??= before.t;
                const updated = recoveredDay ? db().checkpoint(latest) : db().append(latest, last);
                pending = h[deferred];
                committedRevision = updated.revision;
                publish(updated);
              }
            });
            if (cancelled() || retry) return;
            if (committedRevision !== undefined) {
              revision = committedRevision;
            } else if (usePower.getState().revision !== d.revision) {
              previous = null;
              lastServer = 0;
              return;
            }
          } else {
            revision = d.revision;
            pending = undefined;
          }
          // Acknowledge the sensor and completion cursor together only after a
          // successful write. A retry replays the same uncommitted interval.
          if (api || reset) {
            cursor = api?.cursor;
            outageFrom = undefined;
          } else if (cursor && previous) outageFrom ??= previous.t;
          legacy = !!api?.legacy;
          lastServer = api && api.logging_enabled !== false ? serverNow : 0;
          previous = sample;
          changes.length = 0;
          held = undefined;
          tail = nextTail;
          const through = usePower.getState().history.last;
          const waiting = pending?.requests.some(q => q.start >= through) ||
            nextTail.some(q => q.start >= through);
          usePower.setState({
            observedAt: Date.now(),
            sample,
            waiting,
            busy: waiting || requests.some((q) => !q.done),
            error: "",
          });
        } catch {
          // Keep the last durable baseline. record() marks outages over 15 s.
          if (!cancelled()) failed();
        } finally {
          if (!cancelled()) {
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
        if (cancelled()) return;
        if (lock) return run();
        // Follow the current session when ownership moves between live tabs.
        return navigator.locks.request(key, {signal}, () => {
          if (cancelled()) return;
          const d = db().read(false, day(Date.now()));
          session = d.history.session || session;
          publish(d);
          return run();
        });
      }).catch(() => { if (!cancelled()) failed(); });
    } else failed();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      release();
      if (current()) {
        changes.length = 0;
        usePower.setState({ tracking: false, sample: null, busy: false, waiting: false });
      }
    };
}
