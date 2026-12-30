// SPDX-License-Identifier: AGPL-3.0-only
import test from "node:test";
import assert from "node:assert/strict";
import {
  type Archive, type ArchivePage, archiveCsv, allDates, canReadArchiveDay, checkPage, validDates,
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
    page.days[0].rows=[{kind:"user",label:"=secret()",tokens:1234,seconds:0.05}];
    return page;
  });
  const csv = await file.text();
  assert.deepEqual(calls,[0,100,200]);
  assert.equal(csv.trim().split("\r\n").length,204);
  assert.match(csv,/2026-12-31,RUB,0.3,0.05,0.02,0.03,0,0,0,\r\n/);
  assert.ok(csv.endsWith(",202,\r\n"));
  assert.doesNotMatch(csv,/=1\+2|\+03:00|secret/);
  assert.doesNotMatch(csv,/1234/);
});
test("archive CSV keeps numeric costs and distinguishes estimated, measured and legacy rows", async () => {
  const page = rows(0, 3);
  page.days[0].estimated = true;
  page.days[1].estimated = false;
  const result = await archiveCsv(archive,allDates,async () => page);
  const [header, estimate, measured, legacy] = (await result.text()).split("\r\n");
  assert.match(header, /output_tokens,estimated$/);
  assert.match(estimate, /,RUB,0\.3,.*true$/);
  assert.match(measured, /,RUB,0\.3,.*false$/);
  assert.match(legacy, /,RUB,0\.3,.*,$/);
  Object.assign(page.days[0], { estimated: "false" });
  await assert.rejects(archiveCsv(archive,allDates,async () => page), /server/);
});
test("archived activity requires output tokens and active seconds, independent of daily charges", () => {
  const page=rows(0,1);
  const day=page.days[0];
  // An older day can have no activity data but must keep its energy and export.
  day.incomplete=true;
  checkPage(page, archive, allDates, 0);
  const row={kind:"user" as const,label:"Ada",tokens:0,seconds:0.125};
  day.rows=[row,{kind:"retired",label:"",tokens:7,seconds:0}];
  checkPage(page, archive, allDates, 0);
  for (const bad of [
    {kind:"user",label:"Ada",kwh:1,cost:5,unpriced:0},
    {...row,kind:"idle"}, {...row,kind:"unknown"}, {...row,tokens:0.5},
    {...row,tokens:-1}, {...row,tokens:Number.MAX_SAFE_INTEGER+1},
    {...row,seconds:-0.01}, {...row,seconds:Infinity}, {...row,seconds:null},
    {...row,label:5},
  ]) {
    const invalid={...page,days:[{...day,rows:[bad]}]} as ArchivePage;
    assert.throws(()=>checkPage(invalid, archive, allDates, 0),/server/);
  }
  Object.assign(day,{incomplete:"false"});
  assert.throws(()=>checkPage(page, archive, allDates, 0),/server/);
});
test("a damaged session still allows validated archived activity, never unknown totals", () => {
  const page = rows(0, 1);
  const day = page.days[0];
  assert.ok(canReadArchiveDay(day));
  day.damaged = true;
  assert.equal(canReadArchiveDay(day), false);
  day.knownTotals = true;
  checkPage(page, archive, allDates, 0);
  assert.ok(canReadArchiveDay(day)); // The summary has no user rows yet.
  day.rows = [{ kind: "user", label: "Ada", tokens: 15, seconds: 1 }];
  day.incomplete = true;
  checkPage(page, archive, allDates, 0);
  assert.ok(canReadArchiveDay(day));
  day.rows[0].tokens = -1;
  assert.throws(() => checkPage(page, archive, allDates, 0), /server/);
});
test("CSV cannot combine revoked, corrupt, incomplete or repeated archive pages", async () => {
  for (const change of [
    (page: ArchivePage) => ({...page,revision:4}),
    (page: ArchivePage) => ({...page,count:202}),
    (page: ArchivePage) => ({...page,days:page.days.slice(0,1)}),
    () => rows(0),
    (page: ArchivePage) => {page.days[0].day="=1+2";return page;},
    (page: ArchivePage) => {page.days[0].cost=Infinity;return page;},
    (page: ArchivePage) => {page.days[0].rows=[{kind:"retired",label:"",tokens:1,seconds:-1}];return page;},
    () => {throw Error("revoked");},
  ]) {
    await assert.rejects(archiveCsv(archive,allDates,async n=>n ? change(rows(n)) : rows(0)));
  }
});

test("an unreadable day exports no placeholder numbers and leaves other dates usable", async () => {
  const page = rows(0, 2);
  Object.assign(page.days[0], { damaged:true });
  const result = await archiveCsv(archive, allDates, async () => page);
  const [header, broken, known] = (await result.text()).split("\r\n");
  assert.equal(header.split(",").at(-1), "damaged");
  assert.deepEqual(broken.split(","), ["2026-12-31","RUB","","","","","","","","","true"]);
  assert.deepEqual(known.split(","), ["2026-12-30","RUB","0.3","0.05","0.02","0.03","0","0","1","","false"]);
  Object.assign(page.days[0], { damaged:"false" });
  await assert.rejects(archiveCsv(archive, allDates, async () => page), /server/);
});

test("a damaged auxiliary record preserves validated energy and prices in CSV", async () => {
  const page = rows(0, 2);
  Object.assign(page.days[0], {damaged:true,knownTotals:true});
  Object.assign(page.days[1], {damaged:true});
  const csv = await archiveCsv(archive, allDates, async () => page);
  const [,known,unknown] = (await csv.text()).split("\r\n");
  assert.equal(known,"2026-12-31,RUB,0.3,0.05,0.02,0.03,0,0,0,,true");
  assert.equal(unknown,"2026-12-30,RUB,,,,,,,,,true");
  Object.assign(page.days[0], {knownTotals:"true"});
  assert.throws(() => checkPage(page, archive, allDates, 0),/server/);
});

test("an unavailable summary is isolated without accepting malformed financial fields", async () => {
  const { validArchive } = await import("../src/features/monitor/energy-archive.ts");
  const unavailable = { id:archive.id, revision:1, source:"currency", damaged:true };
  assert.ok(validArchive(unavailable));
  assert.ok(validArchive({...archive, damaged:true}));
  assert.ok(!validArchive({...unavailable, damaged:false}));
  assert.ok(!validArchive({...unavailable, id:"../unsafe"}));
  assert.ok(!validArchive({...archive, damaged:true, currency:"=1"}));
  assert.ok(!validArchive({...archive, damaged:"yes"}));
});

test("a damaged day on a later page flags earlier CSV rows without dropping them", async () => {
  const csv = await archiveCsv(archive, allDates, async offset => {
    const page = rows(offset, 101);
    if (offset) Object.assign(page.days[0], {damaged:true});
    return page;
  });
  const lines = (await csv.text()).trim().split("\r\n");
  assert.equal(lines.length, 102);
  assert.ok(lines.every(row => row.split(",").length === 11));
  assert.ok(lines[1].endsWith(",false") && lines[101].endsWith(",true"));
});


test("CSV advances by date through sparse pages and rejects a reversed page", async () => {
  const first = rows(0, 101);
  first.days[99].day = "2024-03-01";
  const last = rows(100, 101);
  last.days[0].day = "2024-02-18";
  const ranges: string[] = [];
  const csv = await archiveCsv(archive, allDates, async (offset, remaining) => {
    ranges.push(remaining.last);
    return offset ? last : first;
  });
  assert.deepEqual(ranges, ["9999-12-31", "2024-02-29"]);
  assert.equal((await csv.text()).trim().split("\r\n").length, 102);
  await assert.rejects(archiveCsv(archive, allDates, async () => {
    const page = rows(0, 2);
    page.days.reverse();
    return page;
  }));
});
