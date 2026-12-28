// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect } from "react";
import {
  authFetch,
  fetchAuthStatus,
  isAccountOwner,
  getAuthSessionEpoch,
  getAuthSessionMark,
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  AUTH_SESSION_MARK_KEY,
} from "@/features/auth";
import { getApiPort, isTauri } from "@/lib/api-base";
import { create } from "zustand";
import {
  type Archive, type ArchiveDates, type ArchivePage, type HostUsage,
  checkPage, pageSize, validDates, validUsage,
} from "./energy-archive.ts";
import { type MeterHealth, checkGaps, validHealth } from "./energy-health.ts";
import { type UsageFilter, sameUsage, usageQuery } from "./energy-usage.ts";
import { freshPackage, syncClock, translateGpuTrace, type ClockSync } from "./sensor-energy.ts";
import { fetchSystemInfo } from "@/hooks/use-system";
import { getEnergyMonitor } from "@/features/chat/api/chat-api";
import {
  type Plan,
  type Disk,
  type Sum,
  energyStore,
  energyKeys,
  deferred,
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

const ownerScope = "id:owner";
function openLegacy(scope: string, mark: string | null) {
  return { ...energyKeys(scope), mark, store: energyStore(localStorage, scope) };
}
let legacyStore: ReturnType<typeof openLegacy> | undefined;
function currentStore() {
  if (!legacyStore || legacyStore.mark !== getAuthSessionMark()) throw Error("revision");
  return legacyStore;
}
function db() {
  return currentStore().store;
}
function write<T>(fn: () => T) {
  if (!navigator.locks)
    throw Error("Energy tracking requires a secure context with Web Locks.");
  const owner = currentStore();
  return navigator.locks.request(owner.key + ".write", () => {
    if (owner !== currentStore()) throw Error("revision");
    return fn();
  });
}
type Summaries = {health?: MeterHealth; archives?: Archive[]; host?: HostUsage; ownerOnly?: boolean};
type Snapshot = Disk & Summaries & {
  initialized: boolean;
  canImport: boolean;
  timezone: string;
  today: string;
  rate: number | null;
  totals: Record<string, Sum>;
  session: string;
  sample: Sample | null;
  busy: boolean;
  waiting?: boolean;
  error: boolean;
};
type State = Disk & Summaries & {
  source: "checking" | "server" | "legacy";
  // Snapshot time for the legacy meter. Both cards must see the same tariff.
  observedAt?: number;
  timezone?: string;
  usageZone?: string;
  today?: string;
  rate?: number | null;
  totals?: Snapshot["totals"];
  sample: Sample | null;
  session: string;
  error: string;
  tracking: boolean;
  busy: boolean;
  waiting?: boolean;
  backupFailed?: boolean;
};
export const usePower = create<State>(() => ({
  source: "checking",
  plan: initial,
  history: book(),
  revision: 0,
  sample: null,
  session: "",
  error: "",
  tracking: false,
  busy: false,
}));

// Only a missing endpoint on the first probe permits browser accounting.
// An outage after a successful probe must never start a second meter.
let serverKnown = false;
let serverMark: string | null = null;
let serial = 0;
let writing = false;
const localZone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";

function isTotal(s: Sum | undefined) {
  return !!s && typeof s.incomplete === "boolean" &&
    (s.estimated === undefined || typeof s.estimated === "boolean") &&
    Number.isSafeInteger(s.tokens) && s.tokens >= 0 &&
    (s.pricedTokens === undefined || (Number.isSafeInteger(s.pricedTokens) && s.pricedTokens >= 0)) &&
    [s.seconds, s.cost, s.kwh, s.cpu, s.gpu, s.genSeconds, s.genCost, s.missing, s.unpriced]
      .every(n => Number.isFinite(n) && n >= 0);
}
function validSummaries({archives, host}: Summaries) {
  return (archives === undefined || (Array.isArray(archives) && archives.every(a =>
    a && [a.cost, a.kwh, a.unpriced, a.missing].every(n => Number.isFinite(n) && n >= 0) &&
    typeof a.currency === "string" && /^[A-Z]{3}$/.test(a.currency) &&
    typeof a.timezone === "string" && Number.isSafeInteger(a.tokens) && a.tokens >= 0 &&
    typeof a.id === "string" && /^[a-f0-9]{32}$/.test(a.id) &&
    Number.isSafeInteger(a.revision) && a.revision >= 0 && (a.label === undefined || typeof a.label === "string") &&
    ((a.first === undefined && a.last === undefined) ||
      (typeof a.first === "string" && typeof a.last === "string" && validDates({first:a.first,last:a.last}))) &&
    ["legacy","currency","zone"].includes(a.source)))) &&
    (host === undefined || (host && validUsage(host.rows, host.incomplete)));
}

function operation() {
  const id = ++serial;
  const epoch = getAuthSessionEpoch();
  const mark = getAuthSessionMark();
  const current = () => id === serial && epoch === getAuthSessionEpoch() && mark === getAuthSessionMark();
  const guard = () => {
    if (!current()) throw Error("revision");
  };
  async function send(path = "?day=" + day(Date.now()), body?: object) {
    guard();
    const response = await authFetch("/api/energy" + path, {
      method: body ? (path === "/settings" ? "PUT" : "POST") : "GET",
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(10000),
      ...(body && {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    }, { retryNetworkErrors: false, beforeRetry: guard });
    guard();
    if (response.status === 401 || response.status === 403) {
      // Access revocation must also hide the previous user's last good snapshot.
      serverKnown = true;
      usePower.setState({ ...usePower.getInitialState(), error: "server" }, true);
      throw Error("server");
    }
    return response;
  }
  async function decode(response: Response): Promise<Snapshot> {
    if (!response.ok) throw Error("server");
    const s: Snapshot = await response.json();
    guard();
    if (!Number.isSafeInteger(s.revision) || s.revision < 0 ||
        (s.ownerOnly !== undefined && typeof s.ownerOnly !== "boolean") ||
        (s.waiting !== undefined && typeof s.waiting !== "boolean") ||
        typeof s.initialized !== "boolean" || !valid(s.plan) ||
        !s.history || !s.totals || !validDates({first:s.today,last:s.today}) ||
        typeof s.timezone !== "string" || !s.timezone || typeof s.session !== "string" || !validSummaries(s) ||
        (s.rate !== null && (!Number.isFinite(s.rate) || s.rate < 0)) ||
        !["Session", "Today", "Month", "All time", "Generation"].every(k => isTotal(s.totals[k])))
      throw Error("server");
    return s;
  }
  return { current, guard, send, decode };
}

function display(s: Snapshot) {
  serverMark = getAuthSessionMark();
  // A poll updates totals, but should not re-render up to 1,440 tariff rows.
  const current = usePower.getState();
  const ownerOnly = s.ownerOnly === true || !isAccountOwner();
  const samePlan = current.source === "server" && current.session === s.session &&
    current.revision === s.revision && current.ownerOnly === ownerOnly;
  const sameArchives = current.session === s.session && current.archives?.length === s.archives?.length &&
    s.archives?.every((a,i) => a.id === current.archives?.[i].id && a.revision === current.archives[i].revision);
  const sameHost = samePlan && current.today === s.today && current.usageZone === s.timezone &&
    sameUsage(current.host, s.host);
  usePower.setState({
    source: "server",
    ownerOnly,
    plan: samePlan ? current.plan : ownerOnly ? { ...s.plan, enabled: false } : s.plan,
    revision: s.revision,
    session: s.session,
    history: s.history,
    totals: s.totals,
    archives: sameArchives ? current.archives : s.archives,
    health: !ownerOnly && s.health && validHealth(s.health, s.today, isTotal) ? s.health : undefined,
    host: ownerOnly ? undefined : sameHost ? current.host : s.host,
    today: s.today,
    // The setup form defaults to the browser's zone before initialisation.
    // Usage dates always belong to the server's ledger.
    usageZone: s.timezone,
    timezone: s.initialized ? s.timezone : localZone(),
    sample: ownerOnly ? null : s.sample,
    rate: ownerOnly ? null : s.rate,
    tracking: !ownerOnly && s.plan.enabled,
    busy: !ownerOnly && s.busy,
    waiting: !ownerOnly && s.waiting === true,
    error: s.error ? "server" : "",
  });
}

function hasArchive(scope = "") {
  const {key, previousKey} = energyKeys(scope);
  return localStorage.getItem(key) !== null || localStorage.getItem(previousKey) !== null;
}
async function localOwnerArchive() {
  // Only an authenticated local Desktop owner can migrate the old unscoped
  // keys. A shared server cannot establish who wrote those keys.
  if (hasArchive(ownerScope)) return energyStore(localStorage, ownerScope);
  if (hasArchive() && (await fetchAuthStatus()).login_mode === "single")
    return energyStore(localStorage);
}
async function openBrowserMeter(guard: () => void) {
  // The token subject may be renamed or reused. Only the server knows the
  // immutable ID. On a pre-accounts server fall back to a single login.
  const mark = getAuthSessionMark();
  const account = await authFetch("/api/auth/account", {
    cache: "no-store", redirect: "error", signal: AbortSignal.timeout(10000),
  }, {retryNetworkErrors:false, beforeRetry:guard});
  guard();
  let scope: string;
  let ownerOnly = !isAccountOwner();
  if (account.ok) {
    const identity = await account.json();
    if (typeof identity.account_id !== "string" || !identity.account_id ||
        identity.via_api_key !== false || (identity.account_id === "owner" && identity.role !== "owner"))
      throw Error("server");
    scope = "id:" + identity.account_id;
    ownerOnly = identity.role !== "owner";
  } else if (account.status === 404 || account.status === 405) {
    if (isAccountOwner() && (await fetchAuthStatus()).login_mode === "single")
      scope = ownerScope;
    else if (mark) scope = "login:" + mark;
    else throw Error("server");
  } else throw Error("server");
  guard();
  if (mark !== getAuthSessionMark()) throw Error("revision");
  legacyStore = openLegacy(scope, mark);
  return ownerOnly;
}

async function refresh() {
  if (writing) return;
  const op = operation();
  let importing = false;
  try {
    const response = await op.send();
    op.guard();
    if (!serverKnown && (response.status === 404 || response.status === 405)) {
      const ownerOnly = await openBrowserMeter(op.guard);
      op.guard();
      usePower.setState({ source: "legacy", ownerOnly });
      syncLocal();
      return;
    }
    if (response.ok) serverKnown = true;
    let s = await op.decode(response);
    op.guard();
    if (!s.initialized && !s.ownerOnly && s.canImport === true && isTauri && getApiPort() && isAccountOwner()) {
      importing = true;
      const archive = await localOwnerArchive();
      op.guard();
      if (archive) {
        const { plan, history } = archive.read();
        const { days, generation, start, end, last } = history;
        // Never send the browser's request cursor or in-flight identifiers.
        const result = await op.send("/import", {
          plan,
          history: {
            days, start, end, last, legacy: history.legacy,
            generation: history.pending ? { ...generation, incomplete: true } : generation,
          },
          timezone: localZone(),
        });
        // Another window may already have completed the one-time import.
        s = await op.decode(result.status === 409 ? await op.send() : result);
        if (!s.initialized) throw Error("import");
      }
    }
    op.guard();
    display(s);
  } catch {
    if (op.current())
      usePower.setState({ sample: null, rate: null, error: importing ? "import" : "server" });
  }
}

async function mutate(
  expected: number, path: "/settings" | "/delete" | `/archive/${string}/delete`, body: object,
  archive?: Archive,
) {
  const s = usePower.getState();
  if (s.source !== "server" || writing || serverMark !== getAuthSessionMark() ||
      expected !== (archive?.revision ?? s.revision)) throw Error("revision");
  const op = operation(); // Invalidate any poll already in flight.
  writing = true;
  try {
    const response = await op.send(path, { ...body, expected });
    if (response.status === 409) {
      writing = false;
      await refresh();
      throw Error("revision");
    }
    if (response.status === 400 && (await response.json()).detail === "currency")
      throw Error("currency");
    if (response.status === 422) throw Error("invalid");
    const result = await op.decode(response);
    op.guard();
    display(result);
  } finally {
    if (op.current()) writing = false;
  }
}

export function guardUsage(host: HostUsage) {
  const s = usePower.getState();
  if (s.source !== "server" || serverMark !== getAuthSessionMark() ||
      s.ownerOnly || !isAccountOwner() || !s.host || s.host !== host) throw Error("revision");
  return s;
}

// Reads are separate from the settings/poll sequence. The host identity is
// invalidated on a new session, revision, meter day or activity change.
export async function readUsage(host: HostUsage, filter: UsageFilter, signal: AbortSignal): Promise<HostUsage> {
  const epoch = getAuthSessionEpoch();
  const guard = () => {
    signal.throwIfAborted();
    if (getAuthSessionEpoch() !== epoch) throw Error("revision");
    return guardUsage(host);
  };
  const {revision, today, usageZone} = guard();
  if (filter.period === "all") return host;
  const usage = await ownerReport("usage", usageQuery(filter, revision), guard, signal);
  if (usage?.revision !== revision || usage.today !== today || usage.timezone !== usageZone ||
      !validUsage(usage.rows, usage.incomplete)) throw Error("server");
  return { rows: usage.rows, incomplete: usage.incomplete };
}

// A settings change, deletion or a different login invalidates a gap report.
// A power sample on its own does not.
export async function readGaps(date: string, signal: AbortSignal) {
  const {revision, session, usageZone, today} = usePower.getState();
  if (!today || !validDates({first:date, last:today})) throw Error("invalid");
  const epoch = getAuthSessionEpoch();
  const guard = () => {
    signal.throwIfAborted();
    const s = usePower.getState();
    if (getAuthSessionEpoch() !== epoch || serverMark !== getAuthSessionMark() ||
        s.source !== "server" || s.ownerOnly || !isAccountOwner() || !s.health ||
        s.revision !== revision || s.session !== session || s.usageZone !== usageZone ||
        s.today !== today) throw Error("revision");
  };
  guard();
  const query = new URLSearchParams({day:date, expected:String(revision)});
  const report = await ownerReport("gaps", query, guard, signal);
  return checkGaps(report, date, revision, usageZone);
}

async function ownerReport(
  name: "usage" | "gaps", query: URLSearchParams, guard: () => void, signal: AbortSignal,
) {
  const response = await authFetch("/api/energy/" + name + "?" + query, {
    cache: "no-store", redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]),
  }, { retryNetworkErrors: false, beforeRetry: guard });
  guard();
  if (!response.ok) {
    if (response.status === 401 || response.status === 403)
      usePower.setState({ ...usePower.getInitialState(), error: "server" }, true);
    if (response.status === 409) await refresh();
    throw Error("server");
  }
  const data = await response.json();
  guard();
  return data;
}

export function guardArchive(archive: Archive) {
  const s = usePower.getState();
  if (s.source !== "server" || serverMark !== getAuthSessionMark() ||
      !s.archives?.some(a => a.id === archive.id && a.revision === archive.revision))
    throw Error("revision");
}

// Archive reads must not cancel live polls. Pin them to this session and
// archive revision independently, including while a CSV export is running.
export async function readArchive(
  archive: Archive, range: ArchiveDates, offset: number, signal: AbortSignal,
) {
  if (!validDates(range) || !Number.isSafeInteger(offset) || offset < 0) throw Error("invalid");
  const epoch = getAuthSessionEpoch();
  const guard = () => {
    signal.throwIfAborted();
    if (getAuthSessionEpoch() !== epoch) throw Error("revision");
    guardArchive(archive);
  };
  guard();
  const query = new URLSearchParams({ ...range, offset: String(offset), limit: String(pageSize) });
  const response = await authFetch("/api/energy/archive/" + archive.id + "?" + query, {
    cache: "no-store", redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]),
  }, {retryNetworkErrors:false, beforeRetry:guard});
  guard();
  if (!response.ok) {
    if ([401,403,404,409].includes(response.status)) await refresh();
    throw Error("server");
  }
  const page: ArchivePage = await response.json();
  guard();
  checkPage(page, archive, range, offset);
  if (usePower.getState().ownerOnly || !isAccountOwner()) {
    for (const day of page.days) {
      delete day.rows;
      delete day.incomplete;
    }
  }
  return page;
}

export async function removeArchiveDays(archive: Archive, range: ArchiveDates) {
  guardArchive(archive);
  if (!validDates(range)) throw Error("invalid");
  await mutate(archive.revision, `/archive/${archive.id}/delete`, {
    from: range.first, to: range.last,
  }, archive);
}

function syncLocal() {
  try {
    publish(db().read());
  } catch {
    failed();
  }
}
const failed = () =>
  usePower.setState({
    observedAt: Date.now(),
    error: "Local statistics unavailable. Check storage access and free space.",
  });
// Keep only the active writer's in-flight plan boundaries. Durable history
// contains charges, never a second archive of historical tariff schedules.
const changes: { revision: number; at: number; before: Plan }[] = [];
function publish(d: Disk) {
  const s = usePower.getState();
  if (s.revision !== d.revision) {
    if (!s.tracking || s.plan.enabled !== d.plan.enabled || s.revision + 1 !== d.revision) changes.length = 0;
    else if (d.changedAt != null) {
      changes.push({ revision: d.revision, at:d.changedAt, before:s.plan });
      if (changes.length > 16) changes.shift();
    }
  }
  const session = s.tracking ? s.session : d.history.session ?? d.history.days[day(d.history.last)]?.session ?? "";
  // Keep old member data readable without restarting their browser sampler.
  usePower.setState({ ...d, observedAt: Date.now(), plan: s.ownerOnly ? { ...d.plan, enabled: false } : d.plan, session, error: "" });
}
function backup(d: Disk) {
  try {
    db().rollbackSnapshot(d);
    usePower.setState({backupFailed:false});
  } catch {
    // v2 already committed. Retrying the whole operation would use a stale revision.
    usePower.setState({backupFailed:true});
  }
}
export async function changePlan(plan: Plan, expected: number) {
  if (usePower.getState().source === "checking") await refresh();
  const s = usePower.getState();
  if (s.ownerOnly && plan.enabled) throw Error("owner");
  if (s.source !== "legacy")
    return mutate(expected, "/settings", { plan, timezone: s.timezone, archiveOnChange: true });
  await write(() => {
    const d = db().read();
    if (d.revision !== expected) throw Error("revision");
    if (!valid(plan))
      throw Error("Check rates, efficiency and the order of your intervals.");
    if (JSON.stringify(plan) === JSON.stringify(d.plan)) {
      backup(d);
      return;
    }
    if (
      plan.currency !== d.plan.currency &&
      Object.values(d.history.days).some((row) => row.sum.cost > 0)
    )
      throw Error("currency");
    if (d.plan.enabled !== plan.enabled) {
      delete d.history.cursor;
      delete d.history.outageFrom;
      delete d.history.interrupted;
      d.history.paused = true;
      if (d.history.pending) d.history.generation.incomplete = true;
      d.history.pending = false;
      d.history.running = [];
    }
    const saved = db().checkpoint({ ...d, plan, changedAt: Date.now() });
    publish(saved);
    backup(saved);
    usePower.setState({ sample: null, busy: false, waiting: false });
  });
}
export async function removeDays(from: string, to: string, expected: number) {
  if (usePower.getState().source !== "legacy")
    return mutate(expected, "/delete", { from, to });
  await write(() => {
    const d = db().read();
    if (d.revision !== expected) throw Error("revision");
    const now = Date.now();
    const intersects = (at: number) => from <= day(at) && day(at) <= to;
    const reset = intersects(now) || (!!d.history.last && intersects(d.history.last));
    erase(d.history, from, to);
    // A delayed completion can still be in the server buffer after a date was erased.
    // Its cursor expires after 60s of inactivity. Also retain guards for a live outage.
    d.removed = [...(d.removed ?? []).filter(x => now-x.at < 120000 ||
      (d.history.outageFrom != null && x.at >= d.history.outageFrom)), {from,to,at:now}];
    if (reset) {
      d.history.paused = true;
      delete d.history.interrupted;
    }
    const saved = db().checkpoint({ ...d, changedAt: now, resetAt: reset ? now : d.resetAt });
    publish(saved);
    backup(saved);
  });
}
function sensor(w: number | null | undefined) {
  return w != null && Number.isFinite(w) && w >= 0 ? w : null;
}
export function EnergyCollector() {
  const sampler = usePower((s) => s.source === "legacy" && s.plan.enabled ? legacyStore : undefined);
  useEffect(() => {
    let timer: number | undefined;
    let active = true;
    let pass = 0;
    function schedule(s: State) {
      window.clearTimeout(timer);
      if (active && !document.hidden && s.source !== "legacy")
        timer = window.setTimeout(poll, s.error ? 10000 : s.plan.enabled ? 3000 : 30000);
    }
    const unsubscribe = usePower.subscribe((s, previous) => {
      // Enabling the meter must not leave the UI on the idle refresh cadence.
      if (s.source === "server" && s.plan.enabled !== previous.plan.enabled)
        schedule(s);
    });
    async function poll() {
      const current = ++pass;
      window.clearTimeout(timer);
      if (document.hidden || usePower.getState().source === "legacy") return;
      await refresh();
      if (current === pass) schedule(usePower.getState());
    }
    function clearSession() {
      ++serial;
      ++pass;
      writing = false;
      window.clearTimeout(timer);
      changes.length = 0;
      legacyStore = undefined;
      usePower.setState(usePower.getInitialState(), true);
    }
    function startSession() {
      clearSession();
      void poll();
    }
    const onStorage = (event: StorageEvent) => {
      if (event.key === AUTH_SESSION_MARK_KEY || event.key === null) {
        if (event.newValue) startSession();
        else clearSession();
        return;
      }
      if (usePower.getState().source !== "legacy" || !legacyStore) return;
      const {key, liveKey} = legacyStore;
      if (event.key === liveKey && event.newValue) {
        try {
          publish(db().read(false, day(Date.now())));
        } catch {
          failed();
        }
      } else if (event.key === key) syncLocal();
    };
    if (usePower.getState().source === "legacy") syncLocal();
    else void poll();
    window.addEventListener("storage", onStorage);
    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clearSession);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, startSession);
    document.addEventListener("visibilitychange", poll);
    return () => {
      active = false;
      unsubscribe();
      window.clearTimeout(timer);
      if (usePower.getState().source !== "legacy") clearSession();
      window.removeEventListener("storage", onStorage);
      window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, clearSession);
      window.removeEventListener(AUTH_SESSION_STORED_EVENT, startSession);
      document.removeEventListener("visibilitychange", poll);
    };
  }, []);
  useEffect(() => {
    if (!sampler) return;
    return samplerLifecycle(document, window, () => collect(sampler));
  }, [sampler]);
  return null;
}

function collect(owner: ReturnType<typeof openLegacy>) {
    const key = owner.key;
    const cancelled = () => controller.signal.aborted || owner !== legacyStore ||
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
      if (owner === legacyStore) {
        changes.length = 0;
        usePower.setState({ tracking: false, sample: null, busy: false, waiting: false });
      }
    };
}
