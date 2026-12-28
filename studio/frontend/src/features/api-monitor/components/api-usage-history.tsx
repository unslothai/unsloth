// SPDX-License-Identifier: AGPL-3.0-only

import { authFetch } from "@/features/auth";
import { useEffect, useState } from "react";

type Count = { requests: number; tokens: number; errors: number };
type History = {
  days: (Count & { day: number })[];
  models: (Count & { model: string })[];
  other: (Count & { models: number }) | null;
};

const number = new Intl.NumberFormat();
const date = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", timeZone: "UTC" });

export function ApiUsageHistory() {
  const [days, setDays] = useState(30);
  const [data, setData] = useState<History | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    void authFetch(`/api/inference/monitor/history?days=${days}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("History unavailable");
        const result: History = await response.json();
        if (!controller.signal.aborted) setData(result);
      })
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [days]);
  const total = data?.days.reduce((sum, day) => sum + day.tokens, 0) ?? 0;
  const requests = data?.days.reduce((sum, day) => sum + day.requests, 0) ?? 0;
  const max = Math.max(1, ...(data?.days.map((day) => day.tokens) ?? []));
  return (
    <section className="rounded-xl bg-card p-4" aria-label="API usage history">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-ui-14 font-medium">API usage history</h2>
        <label className="flex items-center gap-2 text-ui-12">
          Range
          <select value={days} className="rounded border bg-background px-2 py-1" onChange={(event) => {
            setData(null);
            setError(false);
            setDays(Number(event.target.value));
          }}>
            {[7, 30, 90].map((value) => <option key={value} value={value}>{value} days</option>)}
          </select>
        </label>
      </div>
      <p className="mt-1 text-ui-12 text-muted-foreground">API-key requests with token counts, plus failed requests, across accounts · UTC</p>
      {error ? <p role="alert">Could not read API usage history.</p> : null}
      {!data && !error ? <p role="status">Reading API usage…</p> : null}
      {data ? (
        <>
          <p className="mt-3 text-ui-13 tabular-nums">{number.format(total)} tokens · {number.format(requests)} requests</p>
          {requests > 0 ? (
            <>
              <div className="mt-3 flex h-20 items-end gap-px" role="img" aria-label="Daily API token usage">
                {data.days.map((day) => <div
                  key={day.day}
                  title={`${date.format(day.day * 86_400_000)} · ${number.format(day.tokens)} tokens`}
                  style={{ height: `${Math.max(2, day.tokens / max * 100)}%` }}
                  className="min-w-0 flex-1 rounded-t-sm bg-primary/65"
                />)}
              </div>
              <div className="mt-1 flex justify-between text-ui-11 text-muted-foreground">
                <span>{date.format(data.days[0].day * 86_400_000)}</span>
                <span>{date.format(data.days[data.days.length - 1].day * 86_400_000)}</span>
              </div>
              <table className="mt-4 w-full text-left text-ui-12">
                <thead><tr><th>Model</th><th className="text-right">Requests</th><th className="text-right">Tokens</th><th className="text-right">Errors</th></tr></thead>
                <tbody>
                  {data.models.map((model) => <tr key={model.model} className="border-t">
                    <td className="break-all py-1">{model.model}</td><td className="text-right tabular-nums">{number.format(model.requests)}</td>
                    <td className="text-right tabular-nums">{number.format(model.tokens)}</td>
                    <td className="text-right tabular-nums">{number.format(model.errors)}</td>
                  </tr>)}
                  {data.other ? <tr className="border-t text-muted-foreground">
                    <td className="py-1">Other models ({number.format(data.other.models)})</td>
                    <td className="text-right tabular-nums">{number.format(data.other.requests)}</td>
                    <td className="text-right tabular-nums">{number.format(data.other.tokens)}</td>
                    <td className="text-right tabular-nums">{number.format(data.other.errors)}</td>
                  </tr> : null}
                </tbody>
              </table>
            </>
          ) : <p className="mt-1 text-ui-12 text-muted-foreground">No recorded usage in this range.</p>}
        </>
      ) : null}
    </section>
  );
}
