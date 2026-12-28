// SPDX-License-Identifier: AGPL-3.0-only
import test from "node:test";
import assert from "node:assert/strict";
import {
  type Archive, type ArchivePage, archiveCsv, allDates, checkPage, validDates,
} from "../src/features/monitor/energy-archive.ts";

const archive: Archive = {
  id: "a".repeat(32), revision: 3, source: "legacy", label: "=1+2", timezone: "+03:00",
  currency: "RUB", kwh: 9, cost: 15, missing: 0, unpriced: 0, tokens: 500,
};
function rows(offset: number, count = 203): ArchivePage {
  return {
    revision: archive.revision, count,
    days: Array.from({length: Math.min(100, count - offset)}, (_, i) => ({
      day: new Date(Date.UTC(2026, 11, 31 - offset - i)).toISOString().slice(0, 10),
      cpu: 0.02, gpu: 0.03, kwh: 0.05, cost: 0.3, tokens: offset + i, missing: 0, unpriced: 0,
    })),
  };
}

test("archive dates are real, inclusive and independent of the client time zone", () => {
  assert.ok(validDates(allDates));
  assert.ok(validDates({first:"2024-02-29",last:"2024-02-29"}));
  for (const first of ["", "0000-01-01", "2026-02-29", "2024-03-01", "2024-01-01T01:00Z"])
    assert.equal(validDates({first, last:"2024-02-29"}), false);
  assert.throws(() => checkPage(rows(0,1),archive,{first:"2023-01-01",last:"2023-12-31"},0));
});

test("CSV exports all selected pages once, without labels or spreadsheet formulas", async () => {
  const calls: number[] = [];
  const file = await archiveCsv(archive,allDates,async offset=>{
    calls.push(offset);
    const page=rows(offset);
    page.days[0].rows=[{kind:"user",label:"=secret()",cost:0.3,kwh:0.05,unpriced:0}];
    return page;
  });
  const csv = await file.text();
  assert.deepEqual(calls,[0,100,200]);
  assert.equal(csv.trim().split("\r\n").length,204);
  assert.match(csv,/2026-12-31,RUB,0.3,0.05,0.02,0.03,0,0,0\r\n/);
  assert.ok(csv.endsWith(",202\r\n"));
  assert.doesNotMatch(csv,/=1\+2|\+03:00|secret/);
});
test("CSV cannot combine revoked, corrupt, incomplete or repeated archive pages", async () => {
  for (const change of [
    (page: ArchivePage) => ({...page,revision:4}),
    (page: ArchivePage) => ({...page,count:202}),
    (page: ArchivePage) => ({...page,days:page.days.slice(0,1)}),
    () => rows(0),
    (page: ArchivePage) => {page.days[0].day="=1+2";return page;},
    (page: ArchivePage) => {page.days[0].cost=Infinity;return page;},
    (page: ArchivePage) => {page.days[0].rows=[{kind:"retired",label:"",cost:-1,kwh:0,unpriced:0}];return page;},
    () => {throw Error("revoked");},
  ]) {
    await assert.rejects(archiveCsv(archive,allDates,async n=>n ? change(rows(n)) : rows(0)));
  }
});
