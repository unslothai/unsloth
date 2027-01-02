// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import type { HostRow } from "../src/features/monitor/energy-archive.ts";
import {
  sameUsage,
  usageCsv,
  usageQuery,
} from "../src/features/monitor/energy-usage.ts";

const row: HostRow = {
  kind: "user",
  label: "Алиса",
  tokens: 41,
  seconds: 0.125,
};

const invalid = /invalid/;

test("usage periods bind to the meter revision and keep inclusive civil dates verbatim", () => {
  for (const period of ["today", "month", "all"] as const) {
    assert.deepEqual(Object.fromEntries(usageQuery({ period }, 12)), {
      period,
      expected: "12",
    });
  }
  const custom = {
    period: "custom",
    first: "2024-02-29",
    last: "2024-02-29",
  } as const;
  assert.deepEqual(Object.fromEntries(usageQuery(custom, 0)), {
    ...custom,
    expected: "0",
  });
  for (const first of [
    "",
    "0000-01-01",
    "2024-02-30",
    "2024-03-01",
    "2024-02-29Z",
  ]) {
    assert.throws(() => usageQuery({ ...custom, first }, 12), invalid);
  }
});

test("unchanged activity reuses a snapshot, but renames and coverage changes invalidate it", () => {
  const host = { rows: [row] };
  assert.ok(sameUsage(host, structuredClone(host)));
  for (const change of [
    { label: "Bob" },
    { seconds: 0 },
    { tokens: 0 },
    { kind: "retired" as const },
  ]) {
    assert.ok(!sameUsage(host, { rows: [{ ...row, ...change }] }));
  }
  assert.ok(!sameUsage(host, { rows: [] }));
  assert.ok(!sameUsage(host, { ...host, incomplete: true }));
  assert.ok(!sameUsage(host, undefined));
});

test("usage CSV has a UTF-8 BOM, escaped names, anonymized deleted users and only three columns", async () => {
  const user = {
    ...row,
    label: 'Алиса, "A"\nsecond line',
    id: "private",
    cost: 4,
    kwh: 2,
    currency: "USD",
  };
  const file = usageCsv(
    { rows: [user, { ...row, label: "secret", kind: "retired" }] },
    "Удалённые",
  );
  assert.equal(file.type, "text/csv;charset=utf-8");
  assert.deepEqual(
    [...new Uint8Array(await file.slice(0, 3).arrayBuffer())],
    [0xef, 0xbb, 0xbf],
  );
  assert.equal(
    await file.text(),
    "username,output_tokens,active_seconds\r\n" +
      '"Алиса, ""A""\nsecond line",41,0.125\r\n"Удалённые",41,0.125\r\n',
  );
});

test("usage CSV protects formula prefixes even after invisible characters and rejects invalid statistics", async () => {
  for (const label of [
    "=1",
    "+2",
    "-2",
    "@a",
    "\tuser",
    "\nuser",
    "\ruser",
    " \uFEFF\u200B=1",
    "＝1",
    "＋1",
    "－1",
    "＠a",
  ]) {
    const file = usageCsv({ rows: [{ ...row, label }] }, "retired");
    assert.ok((await file.text()).endsWith(`\"'${label}",41,0.125\r\n`));
  }
  for (const rows of [
    [],
    [{ ...row, tokens: -1 }],
    [{ ...row, seconds: Number.POSITIVE_INFINITY }],
    [{ ...row, tokens: 1.5 }],
  ]) {
    assert.throws(() => usageCsv({ rows }, "retired"), invalid);
  }
});
