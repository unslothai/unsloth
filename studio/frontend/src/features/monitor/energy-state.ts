// SPDX-License-Identifier: AGPL-3.0-only
// Shared by the server probe, the settings UI and the optional browser meter.
// Keep sensor processing and browser storage off the startup import path.
import type { Book, Plan, Sum } from "./electricity.ts";

export const initial: Plan = {
  currency: "RUB",
  mode: "gpu",
  extra: 0,
  efficiency: 100,
  rates: [""],
  slots: [{ start: "00:00", zone: 0 }],
  enabled: false,
};
export const hhmm = /^([01]\d|2[0-3]):[0-5]\d$/;

export function valid(p: Plan) {
  if (
    !p ||
    typeof p.enabled !== "boolean" ||
    typeof p.currency !== "string" ||
    !Number.isFinite(p.efficiency) ||
    !Array.isArray(p.rates) ||
    !Array.isArray(p.slots) ||
    !p.slots.every((s) => s && typeof s.start === "string") ||
    !p.rates.every((r) => typeof r === "string")
  )
    return false;
  const zones = new Set(p.slots.map((s) => s.zone));
  return (
    /^[A-Z]{3}$/.test(p.currency) &&
    ["both", "cpu", "gpu"].includes(p.mode) &&
    Number.isFinite(p.extra) &&
    p.extra >= 0 &&
    p.extra <= 100000 &&
    p.efficiency >= 1 &&
    p.efficiency <= 100 &&
    p.rates.length >= 1 &&
    p.rates.length <= 1440 &&
    p.rates.every(
      (r, i) => (r === "" || /^\d{1,8}([.,]\d{1,8})?$/.test(r)) && zones.has(i),
    ) &&
    p.slots.length <= 1440 &&
    p.slots[0]?.start === "00:00" &&
    p.slots.every(
      (s, i) =>
        hhmm.test(s.start) &&
        (!i || s.start > p.slots[i - 1].start) &&
        Number.isInteger(s.zone) &&
        s.zone >= 0 &&
        s.zone < p.rates.length,
    )
  );
}
export const pad = (n: number) => String(n).padStart(2, "0");
export function day(t: number) {
  const d = new Date(t);
  return [d.getFullYear(), pad(d.getMonth() + 1), pad(d.getDate())].join("-");
}

export function empty() {
  return {
    cpu: 0,
    gpu: 0,
    kwh: 0,
    seconds: 0,
    missing: 0,
    unpriced: 0,
    cost: 0,
    tokens: 0,
    genCost: 0,
    genSeconds: 0,
    incomplete: false,
  };
}

export function book(): Book {
  return { days: {}, generation: empty(), end: 0, start: 0, last: 0 };
}

// Empty scope is reserved for reading archives from before account separation.
export function energyKeys(scope = "") {
  const root = scope ? "studio.electricity." + encodeURIComponent(scope) : "studio.electricity";
  return { previousKey: root + ".v1", key: root + ".v2", liveKey: root + ".v2.current" };
}


export function isTotal(s: Sum | undefined) {
  return !!s && typeof s.incomplete === "boolean" &&
    (s.estimated === undefined || typeof s.estimated === "boolean") &&
    (s.genEstimated === undefined || (Number.isSafeInteger(s.genEstimated) && s.genEstimated >= 0)) &&
    Number.isSafeInteger(s.tokens) && s.tokens >= 0 &&
    (s.pricedTokens === undefined || (Number.isSafeInteger(s.pricedTokens) && s.pricedTokens >= 0)) &&
    [s.seconds, s.cost, s.kwh, s.cpu, s.gpu, s.genSeconds, s.genCost, s.missing, s.unpriced]
      .every(n => Number.isFinite(n) && n >= 0);
}
