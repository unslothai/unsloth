// SPDX-License-Identifier: AGPL-3.0-only
import { useState } from "react";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { usePower, changePlan, removeDays } from "./energy-collector";
import {
  type Plan,
  total,
  day,
  watts,
  price,
  valid,
  preset,
  addZone,
  removeZone,
  splitSlot,
  perThousand,
} from "./electricity";

const field =
  "min-w-0 rounded-md border bg-background px-2 py-1.5 text-sm text-foreground";
const button = field + " hover:bg-muted disabled:opacity-40";
const fmt = (x: number) =>
  x.toLocaleString(undefined, {
    maximumFractionDigits: 5,
    minimumFractionDigits: 2,
  });
const symbols: Record<string, string> = {
  RUB: "₽",
  USD: "$",
  EUR: "€",
  UAH: "₴",
  GBP: "£",
  CNY: "¥",
};
const amount = (n: number | null, c: string) =>
  n == null ? "—" : fmt(n) + " " + (symbols[c] ?? c);
const energy = (k: number) => (k < 1 ? fmt(k * 1000) + " Wh" : fmt(k) + " kWh");
function Line({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <strong className="text-right font-medium tabular-nums">{value}</strong>
    </div>
  );
}
export function EnergyCard({ compact = false }: { compact?: boolean }) {
  const s = usePower(),
    p = s.plan;
  const [period, setPeriod] = useState("Session");
  const open = () => useSettingsDialogStore.getState().openDialog("resources");
  if (!p.enabled)
    return compact ? null : (
      <div className="flex h-full flex-wrap items-center justify-between gap-3 rounded-2xl bg-card p-5 text-sm">
        <div>
          <strong>Energy & cost</strong>
          <p className="text-muted-foreground">
            Track package energy and electricity prices on this device.
          </p>
        </div>
        <button type="button" className={button} onClick={open}>
          Set up electricity
        </button>
      </div>
    );
  const now = Date.now(),
    sum = total(s.history, period, s.session, now);
  const w = s.sample && now - s.sample.t < 15000 ? watts(p, s.sample) : null,
    rate = price(p, now);
  const money = (n: number | null) => amount(n, p.currency);
  const current = w == null ? "—" : w.toFixed(1) + " W";
  const cost = sum.seconds ? money(sum.cost) : "—";
  const partial = sum.unpriced > 0 || sum.missing > 0;
  const hourly = money(w != null && rate != null ? (w * rate) / 1000 : null);
  const message =
    s.error ||
    (!s.tracking
      ? "Tracking in another tab"
      : !s.sample
        ? "Waiting for sensors…"
        : w == null
          ? "Selected power sensor unavailable"
          : rate == null
            ? "Set price in System"
            : "");
  const lines = (
    <>
      <Line label="Consumption" value={current} />
      <Line label="Energy" value={sum.seconds ? energy(sum.kwh) : "—"} />
      <Line
        label={partial ? "Priced cost*" : "Cost"}
        value={sum.cost === 0 && sum.unpriced > 0 ? "—" : cost}
      />
      <Line label="Cost / hour" value={hourly} />
    </>
  );
  if (compact)
    return (
      <section className="space-y-1 border-t pt-2 text-ui-12">
        <button
          className="font-semibold hover:underline"
          onClick={open}
          type="button"
        >
          Energy & cost · session
        </button>
        {lines}
        {message && <p className="text-muted-foreground">{message}</p>}
        {partial && <p>* Gaps or unpriced usage</p>}
      </section>
    );
  return (
    <section
      className="h-full space-y-3 rounded-2xl bg-card p-5 text-sm text-foreground"
      aria-label="Energy and cost"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          className="font-semibold hover:underline"
          onClick={open}
        >
          Energy & cost ↗
        </button>
        <select
          aria-label="Statistics period"
          className={field}
          value={period}
          onChange={(e) => setPeriod(e.target.value)}
        >
          {["Session", "Generation", "Today", "Month", "All time"].map((k) => (
            <option key={k} value={k}>
              {k === "Generation"
                ? "Latest generation"
                : k === "Month"
                  ? "This month"
                  : k}
            </option>
          ))}
        </select>
      </div>
      <div className="grid gap-5 @2xl/page:grid-cols-2 @5xl/page:grid-cols-3">
        <div className="space-y-1">{lines}</div>
        <div className="space-y-1">
          <Line label="CPU energy" value={sum.cpu ? energy(sum.cpu) : "—"} />
          <Line label="GPU energy" value={sum.gpu ? energy(sum.gpu) : "—"} />
          <Line label="Current rate / kWh" value={money(rate)} />
          <Line label="Measured time" value={fmt(sum.seconds / 3600) + " h"} />
        </div>
        <div className="space-y-1">
          <Line label="Output tokens" value={sum.tokens.toLocaleString()} />
          <Line
            label="Generation cost"
            value={money(
              sum.genSeconds && !sum.incomplete ? sum.genCost : null,
            )}
          />
          <Line
            label="Cost / 1,000 tokens"
            value={money(s.busy ? null : perThousand(sum))}
          />
          <Line
            label="Meter"
            value={p.mode === "both" ? "CPU + GPU" : p.mode.toUpperCase()}
          />
        </div>
      </div>
      <p className="text-xs text-muted-foreground">
        {message}{" "}
        {partial
          ? "* Missing readings and unpriced intervals are excluded. "
          : ""}
        Estimated device use, including other apps. Current power and hourly
        cost are live. Generation includes prompt processing and uses reported
        output tokens.
      </p>
    </section>
  );
}
export function ElectricitySettings() {
  const current = usePower((s) => s.plan),
    err = usePower((s) => s.error);
  const [p, set] = useState<Plan>(current),
    [note, show] = useState(""),
    [from, start] = useState(day(Date.now())),
    [to, end] = useState(day(Date.now())),
    [pending, ask] = useState<string | null>(null);
  function patch(value: Partial<Plan>) {
    set({ ...p, ...value });
    show("");
    ask(null);
  }
  const ok = valid(p);
  function apply() {
    try {
      changePlan(p);
      show("Saved. New prices apply from now on.");
    } catch (e) {
      show(String(e));
    }
  }
  function clear() {
    try {
      removeDays(
        pending === "all" ? "0000-01-01" : from,
        pending === "all" ? "9999-12-31" : to,
      );
      ask(null);
      show("Statistics deleted. Your rates are unchanged.");
    } catch (e) {
      show(String(e));
    }
  }
  return (
    <div className="@container space-y-3 py-3 text-sm [&_input:not([type=checkbox])]:h-8 [&_select]:h-8 [&_button]:h-8 [&_button]:py-0">
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={p.enabled}
          onChange={(e) => patch({ enabled: e.target.checked })}
        />
        Track energy while Studio is open
      </label>
      <p className="text-xs text-muted-foreground">
        Samples every 3 seconds. Statistics and prices stay in this browser
        profile. Generation estimates require API monitor logging. Only totals
        are stored. Choose GPU if CPU power is unavailable.
      </p>
      <div className="grid grid-cols-2 items-end gap-3 @xl:grid-cols-4">
        <label className="grid min-w-0 gap-1">
          Meter
          <select
            className={field + " w-full"}
            value={p.mode}
            onChange={(e) => patch({ mode: e.target.value as Plan["mode"] })}
          >
            <option value="both">CPU + GPU</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </label>
        <label className="grid min-w-0 gap-1">
          Currency
          <input
            className={field + " w-full"}
            value={p.currency}
            maxLength={3}
            list="currency-options"
            onChange={(e) => patch({ currency: e.target.value.toUpperCase() })}
          />
          <datalist id="currency-options">
            {Object.keys(symbols).map((c) => (
              <option key={c}>{c}</option>
            ))}
          </datalist>
        </label>
        <label className="grid min-w-0 gap-1">
          Other watts
          <input
            type="number"
            min="0"
            className={field + " w-full"}
            value={Number.isFinite(p.extra) ? p.extra : ""}
            onChange={(e) => patch({ extra: e.target.valueAsNumber })}
          />
        </label>
        <label className="grid min-w-0 gap-1">
          PSU efficiency %
          <input
            type="number"
            min="1"
            max="100"
            className={field + " w-full"}
            value={Number.isFinite(p.efficiency) ? p.efficiency : ""}
            onChange={(e) => patch({ efficiency: e.target.valueAsNumber })}
          />
        </label>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <strong>Tariff zones ({p.rates.length})</strong>
        {[1, 2, 3].map((n) => (
          <button
            type="button"
            key={n}
            className={button}
            onClick={() =>
              patch({
                rates: Array.from({ length: n }, (_, i) => p.rates[i] ?? ""),
                slots: preset(n),
              })
            }
          >
            {n} zone{n === 1 ? "" : "s"}
          </button>
        ))}
        <button
          type="button"
          className={button}
          disabled={p.slots.length >= 1440 || !ok}
          onClick={() => patch(addZone(p))}
        >
          + Zone
        </button>
        <button
          type="button"
          className={button}
          onClick={() => patch({ rates: p.rates.map(() => "") })}
        >
          Clear prices
        </button>
      </div>
      <p className="text-xs text-muted-foreground">
        Presets replace the schedule. Prices per kWh may be blank (unpriced).
        Use 0 for free electricity.
      </p>
      <div className="grid gap-x-3 gap-y-2 @lg:grid-cols-2">
        {p.rates.map((r, i) => (
          <div key={i} className="flex items-center gap-2">
            <label className="flex min-w-0 flex-1 items-center gap-2">
              <span className="w-[9ch] shrink-0 whitespace-nowrap tabular-nums">
                Zone {i + 1}
              </span>
              <input
                className={field + " w-full"}
                inputMode="decimal"
                placeholder={p.currency + " / kWh"}
                value={r}
                onChange={(e) =>
                  patch({
                    rates: p.rates.map((x, j) =>
                      i === j ? e.target.value : x,
                    ),
                  })
                }
              />
            </label>
            {p.rates.length > 1 && (
              <button
                type="button"
                aria-label={"Remove zone " + (i + 1)}
                className={button + " w-8 shrink-0"}
                onClick={() => patch(removeZone(p, i))}
              >
                ×
              </button>
            )}
          </div>
        ))}
      </div>
      <strong>Daily schedule · local time (HH:MM)</strong>
      <p className="text-xs text-muted-foreground">
        Each interval ends at the next start. Split an interval to reuse a zone.
        Times must increase and cover the full day.
      </p>
      <div className="overflow-x-auto">
        <div className="grid min-w-[21rem] grid-cols-[1fr_0.8fr_1.5fr_3.5rem_2rem] items-center gap-x-2 gap-y-1.5 tabular-nums">
          <div className="col-span-full grid grid-cols-subgrid text-xs text-muted-foreground">
            <span>From</span>
            <span>Until</span>
            <span>Tariff zone</span>
          </div>
          {p.slots.map((slot, i) => (
            <div
              key={i}
              className="col-span-full grid grid-cols-subgrid items-center"
            >
              <input
                aria-label={"Start " + (i + 1)}
                type="text"
                maxLength={5}
                placeholder="HH:MM"
                className={field + " w-full"}
                disabled={!i}
                value={slot.start}
                onChange={(e) =>
                  patch({
                    slots: p.slots.map((s, j) =>
                      j === i ? { ...s, start: e.target.value } : s,
                    ),
                  })
                }
              />
              <span>{p.slots[i + 1]?.start ?? "24:00"}</span>
              {p.rates.length > 32 ? (
                <input
                  aria-label={"Zone for interval " + (i + 1)}
                  type="number"
                  min={1}
                  max={p.rates.length}
                  className={field + " w-full"}
                  value={slot.zone >= 0 ? slot.zone + 1 : ""}
                  onChange={(e) =>
                    patch({
                      slots: p.slots.map((s, j) =>
                        j === i
                          ? { ...s, zone: Number(e.target.value) - 1 }
                          : s,
                      ),
                    })
                  }
                />
              ) : (
                <select
                  aria-label={"Interval " + (i + 1)}
                  className={field + " w-full"}
                  value={slot.zone}
                  onChange={(e) =>
                    patch({
                      slots: p.slots.map((s, j) =>
                        j === i ? { ...s, zone: Number(e.target.value) } : s,
                      ),
                    })
                  }
                >
                  {p.rates.map((_, j) => (
                    <option key={j} value={j}>
                      Zone {j + 1}
                    </option>
                  ))}
                </select>
              )}
              <button
                type="button"
                className={button}
                disabled={splitSlot(p, i, slot.zone) === p.slots}
                onClick={() => patch({ slots: splitSlot(p, i, slot.zone) })}
              >
                Split
              </button>
              {i > 0 && (
                <button
                  type="button"
                  className={button}
                  aria-label={"Remove interval " + (i + 1)}
                  onClick={() =>
                    patch({ slots: p.slots.filter((_, j) => i !== j) })
                  }
                >
                  ×
                </button>
              )}
            </div>
          ))}
        </div>
      </div>
      {!ok && (
        <p role="alert">
          Use increasing times, assign every zone, enter valid prices, a
          three-letter currency and efficiency above 0 up to 100%.
        </p>
      )}
      <button
        type="button"
        className="rounded-md bg-primary px-4 py-2 text-primary-foreground disabled:opacity-40"
        disabled={!ok}
        onClick={apply}
      >
        Save electricity settings
      </button>
      <details>
        <summary className="cursor-pointer">Delete statistics</summary>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <label>
            From{" "}
            <input
              type="date"
              className={field}
              value={from}
              onChange={(e) => {
                start(e.target.value);
                ask(null);
              }}
            />
          </label>
          <label>
            Through{" "}
            <input
              type="date"
              className={field}
              value={to}
              onChange={(e) => {
                end(e.target.value);
                ask(null);
              }}
            />
          </label>
          <button
            type="button"
            className={button}
            disabled={!from || !to || from > to}
            onClick={() => ask("dates")}
          >
            Delete range
          </button>
          <button type="button" className={button} onClick={() => ask("all")}>
            Reset all
          </button>
        </div>
        {pending && (
          <div role="alert" className="mt-2 space-x-2">
            Permanently delete{" "}
            {pending === "all"
              ? "all statistics"
              : from + " through " + to + " inclusive"}
            ?{" "}
            <button type="button" className={button} onClick={() => ask(null)}>
              Cancel
            </button>
            <button type="button" className={button} onClick={clear}>
              Confirm deletion
            </button>
          </div>
        )}
      </details>
      <p role="status">{err || note}</p>
    </div>
  );
}
