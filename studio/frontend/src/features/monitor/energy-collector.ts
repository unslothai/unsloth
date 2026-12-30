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
  type Archive, type ArchiveSummary, type ArchiveDates, type ArchivePage, type HostUsage,
  checkPage, pageSize, validArchive, validDates, validUsage,
} from "./energy-archive.ts";
import { type MeterHealth, checkGaps, validHealth } from "./energy-health.ts";
import { type UsageFilter, sameUsage, sameUsers, usageQuery } from "./energy-usage.ts";
import { hasMeterView, observeMeterViews } from "./energy-demand.ts";
import type { Disk, Plan, Sample, Sum } from "./electricity.ts";
import { book, day, energyKeys, initial, isTotal, valid } from "./energy-state.ts";

const ownerScope = "id:owner";
const loadBrowserMeter = () => import("./energy-browser.ts");
type BrowserModule = Awaited<ReturnType<typeof loadBrowserMeter>>;
function openLegacy(scope: string, mark: string | null, browser: BrowserModule) {
  return { ...energyKeys(scope), mark, browser, store: browser.energyStore(localStorage, scope) };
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
export type Activity = HostUsage & { deferred?: true };
type Summaries = {
  health?: MeterHealth; archives?: ArchiveSummary[]; host?: Activity; ownerOnly?: boolean;
  config?: string; damagedPlan?: boolean;
};
type Snapshot = Disk & Summaries & {
  initialized: boolean;
  activity?: boolean;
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
  awaitingView?: boolean;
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

function validSummaries({archives, host}: Summaries) {
  return (archives === undefined || (Array.isArray(archives) && archives.every(validArchive))) &&
    (host === undefined || (host && validUsage(host.rows, host.incomplete)));
}

async function energyRequest(
  path: string, guard: () => void, init: RequestInit = {},
) {
  guard();
  const signal = AbortSignal.timeout(10000);
  const response = await authFetch("/api/energy" + path, {
    ...init, cache: "no-store", redirect: "error",
    signal: init.signal ? AbortSignal.any([init.signal, signal]) : signal,
  }, { retryNetworkErrors: false, beforeRetry: guard });
  guard();
  if (response.status === 401 || response.status === 403) {
    serverKnown = true;
    usePower.setState({ ...usePower.getInitialState(), error: "server" }, true);
    throw Error("server");
  }
  return response;
}

function operation() {
  const id = ++serial;
  const epoch = getAuthSessionEpoch();
  const mark = getAuthSessionMark();
  const current = () => id === serial && epoch === getAuthSessionEpoch() && mark === getAuthSessionMark();
  const guard = () => {
    if (!current()) throw Error("revision");
  };
  function send(path?: string, body?: object) {
    const known = serverMark === mark ? usePower.getState().config : undefined;
    const query = new URLSearchParams({ day: day(Date.now()), compact: known ?? "init" });
    return energyRequest(path ?? "?" + query, guard, body && {
      method: path === "/settings" ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }
  async function decode(response: Response): Promise<Snapshot> {
    if (!response.ok) throw Error("server");
    const s: Snapshot = await response.json();
    guard();
    const cached = usePower.getState();
    const reuse = s.plan === undefined && s.archives === undefined && !!s.config &&
      s.config === cached.config && s.session === cached.session && s.revision === cached.revision &&
      cached.source === "server" && cached.ownerOnly === (s.ownerOnly === true || !isAccountOwner()) &&
      serverMark === mark;
    if (reuse) {
      s.plan = cached.plan;
      s.archives = cached.archives;
    }
    if ((s.config !== undefined && (typeof s.config !== "string" || !s.config || s.config.length > 96)) ||
        (s.activity !== undefined && typeof s.activity !== "boolean") ||
        (s.damagedPlan !== undefined && typeof s.damagedPlan !== "boolean") ||
        !Number.isSafeInteger(s.revision) || s.revision < 0 ||
        (s.ownerOnly !== undefined && typeof s.ownerOnly !== "boolean") ||
        (s.waiting !== undefined && typeof s.waiting !== "boolean") ||
        typeof s.initialized !== "boolean" || (!reuse && !valid(s.plan)) ||
        !s.history || !s.totals || !validDates({first:s.today,last:s.today}) ||
        typeof s.timezone !== "string" || !s.timezone || typeof s.session !== "string" || (reuse ? s.host !== undefined : !validSummaries(s)) ||
        (s.rate !== null && (!Number.isFinite(s.rate) || s.rate < 0)) ||
        !["Session", "Today", "Month", "All time", "Generation"].every(k => isTotal(s.totals[k])))
      throw Error("server");
    return s;
  }
  return { current, guard, send, decode, ownsSlot: () => id === serial };
}

function display(s: Snapshot) {
  serverMark = getAuthSessionMark();
  // A poll updates totals, but should not re-render up to 1,440 tariff rows.
  const current = usePower.getState();
  const ownerOnly = s.ownerOnly === true || !isAccountOwner();
  const samePlan = current.source === "server" && current.session === s.session &&
    current.revision === s.revision && current.ownerOnly === ownerOnly &&
    (!s.config || s.config === current.config);
  const sameArchives = current.archives === s.archives || current.session === s.session && current.archives?.length === s.archives?.length &&
    s.archives?.every((a,i) => a.id === current.archives?.[i].id && a.revision === current.archives[i].revision &&
      a.damaged === current.archives[i].damaged && ("currency" in a) === ("currency" in current.archives[i]));
  const sameHost = samePlan && current.today === s.today && current.usageZone === s.timezone &&
    sameUsage(current.host, s.host);
  usePower.setState({
    source: "server",
    config: s.config,
    damagedPlan: s.damagedPlan,
    awaitingView: !hasMeterView(),
    ownerOnly,
    plan: samePlan ? current.plan : ownerOnly ? { ...s.plan, enabled: false } : s.plan,
    revision: s.revision,
    session: s.session,
    history: s.history,
    totals: s.totals,
    archives: sameArchives ? current.archives : s.archives,
    health: !ownerOnly && s.health && validHealth(s.health, s.today, isTotal) ? s.health : undefined,
    // A fresh signal triggers a read only while the disclosure is expanded.
    host: ownerOnly ? undefined : s.activity ? { rows: [], deferred: true }
      : sameHost && !current.host?.deferred ? current.host : s.host,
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
async function localOwnerArchive(guard: () => void) {
  // Only an authenticated local Desktop owner can migrate the old unscoped
  // keys. A shared server cannot establish who wrote those keys.
  const scoped = hasArchive(ownerScope);
  if (!scoped && (!hasArchive() || (await fetchAuthStatus()).login_mode !== "single")) return;
  guard();
  const { energyStore } = await loadBrowserMeter();
  guard();
  return energyStore(localStorage, scoped ? ownerScope : "");
}
async function openBrowserMeter(guard: () => void) {
  // The token subject may be renamed or reused. Only the server knows the
  // immutable ID. On a pre-accounts server fall back to a single login.
  const browser = await loadBrowserMeter();
  guard();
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
  legacyStore = openLegacy(scope, mark, browser);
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
      const archive = await localOwnerArchive(op.guard);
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
      usePower.setState({ sample: null, rate: null, config: undefined, error: importing ? "import" : "server" });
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
    // A token refresh may create a missing session mark. Reject the old
    // response, but release this write unless a new operation replaced it.
    if (op.ownsSlot()) writing = false;
  }
}

export function guardUsage(host: HostUsage) {
  const s = usePower.getState();
  if (s.source !== "server" || serverMark !== getAuthSessionMark() ||
      s.ownerOnly || !isAccountOwner() || !s.host || s.host !== host) throw Error("revision");
  return s;
}

// Counts can change faster than a slow report arrives. Pin the read to the
// ledger and account labels, not to the total of every concurrent request.
export async function readUsage(host: Activity, filter: UsageFilter, signal: AbortSignal): Promise<HostUsage> {
  const epoch = getAuthSessionEpoch();
  const {revision, today, usageZone, session} = guardUsage(host);
  const guard = () => {
    signal.throwIfAborted();
    const s = usePower.getState();
    if (getAuthSessionEpoch() !== epoch || s.session !== session || s.revision !== revision ||
        s.today !== today || s.usageZone !== usageZone || !s.host || !sameUsers(host, s.host))
      throw Error("revision");
    guardUsage(s.host);
  };
  guard();
  if (filter.period === "all" && !host.deferred) return host;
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
  name: "usage" | "gaps" | `archive/${string}`, query: URLSearchParams,
  guard: () => void, signal: AbortSignal,
) {
  const response = await energyRequest("/" + name + "?" + query, guard, { signal });
  if (!response.ok) {
    if (response.status === 409 || (response.status === 404 && name.startsWith("archive/")))
      await refresh();
    throw Error("server");
  }
  const data = await response.json();
  guard();
  return data;
}

export function guardArchive(archive: ArchiveSummary): asserts archive is Archive {
  const s = usePower.getState();
  if (s.source !== "server" || serverMark !== getAuthSessionMark() ||
      !("currency" in archive) || !s.archives?.some(a => a.id === archive.id && a.revision === archive.revision &&
        "currency" in a && a.damaged === archive.damaged))
    throw Error("revision");
}

// Archive reads must not cancel live polls. Pin them to this session and
// archive revision independently, including while a CSV export is running.
export async function readArchive(
  archive: ArchiveSummary, range: ArchiveDates, offset: number, signal: AbortSignal,
  detail = true,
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
  if (!detail) query.set("detail", "false");
  const page: ArchivePage = await ownerReport(`archive/${archive.id}`, query, guard, signal);
  checkPage(page, archive, range, offset);
  if (!detail || usePower.getState().ownerOnly || !isAccountOwner()) {
    for (const day of page.days) {
      delete day.rows;
      delete day.incomplete;
    }
  }
  return page;
}

export async function removeArchiveDays(archive: ArchiveSummary, range: ArchiveDates) {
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
    currentStore().browser.erase(d.history, from, to);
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
export type BrowserMeter = {
  owner: ReturnType<typeof openLegacy>;
  current: () => boolean;
  db: typeof db;
  write: typeof write;
  usePower: typeof usePower;
  failed: typeof failed;
  changes: typeof changes;
  publish: typeof publish;
};

export function EnergyCollector() {
  const sampler = usePower((s) => s.source === "legacy" && s.plan.enabled ? legacyStore : undefined);
  useEffect(() => {
    let timer: number | undefined;
    let active = true;
    let pass = 0;
    // Keep a first probe for older backends whose sampler runs in the browser.
    function wanted(s: State) {
      return active && !document.hidden && s.source !== "legacy" &&
        (hasMeterView() || (s.source === "checking" && !serverKnown));
    }
    function schedule(s: State) {
      window.clearTimeout(timer);
      if (wanted(s))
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
      if (!wanted(usePower.getState())) return;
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
    const unwatch = observeMeterViews(() => {
      if (hasMeterView()) void poll();
      else {
        const s = usePower.getState();
        schedule(s);
        // A newly opened settings form must take its initial prices and
        // date from a fresh snapshot, even after a long break in polling.
        if (s.source === "server") usePower.setState({ awaitingView: true });
      }
    });
    if (usePower.getState().source === "legacy") syncLocal();
    else void poll();
    window.addEventListener("storage", onStorage);
    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clearSession);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, startSession);
    document.addEventListener("visibilitychange", poll);
    return () => {
      active = false;
      unsubscribe();
      unwatch();
      window.clearTimeout(timer);
      // Auth routes unmount the collector. A login change while the listeners
      // are detached must not expose the previous browser meter on remount.
      // The next probe reopens the signed-in account's persisted history.
      clearSession();
      window.removeEventListener("storage", onStorage);
      window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, clearSession);
      window.removeEventListener(AUTH_SESSION_STORED_EVENT, startSession);
      document.removeEventListener("visibilitychange", poll);
    };
  }, []);
  useEffect(() => {
    if (!sampler) return;
    const { collect, samplerLifecycle } = sampler.browser;
    return samplerLifecycle(document, window, () =>
      collect({
        owner: sampler,
        current: () => sampler === legacyStore,
        db, usePower, write, failed, changes, publish,
      }),
    );
  }, [sampler]);
  return null;
}
