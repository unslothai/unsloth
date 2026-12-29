// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  type MonitorSample, appendSample, packageChart, samplesInWindow, windowEnergy,
} from "../src/features/monitor/live-history.ts";
import { syncClock, translateGpuTrace } from "../src/features/monitor/sensor-energy.ts";

function row(t: number): MonitorSample {
  return {
    t, mono: t, cpu: 20, cpuTime: t, cpuPowerW: 100, cpuOffset: 0, cpuTempC: null,
    gpuStamp: t, gpuOffset: 0, gpuTime: t, ramUsedGb: null, diskRead: null, diskWrite: null,
    decode: null, prefill: null, netRecv: null, netSent: null,
    gpus: [{key:"0", powerW:40, load:10, vramUsedGb:null, temperatureC:null}],
  };
}
const close = (actual: number, expected: number) =>
  assert.ok(Math.abs(actual - expected) < 1e-7, `expected ${expected} J, received ${actual} J`);

const windows: {
  name: string; polls: number[]; package: [number, number | null][];
  gpuWatts: number; missingDrawAt: number | null; missingPackageAt?: number; cpuJ: number; gpuJ: number;
}[] = JSON.parse(readFileSync(new URL("../../backend/tests/fixtures/energy_windows.json", import.meta.url), "utf8"));

for (const fixture of windows) {
  test("shared sensor window: " + fixture.name, () => {
    let rows: MonitorSample[] = [];
    for (const t of fixture.polls) {
      const sample = row(t);
      const cpu = fixture.package.filter(([at]) => at <= t);
      [sample.cpuTime, sample.cpuPowerW] = cpu.at(-1)!;
      sample.cpuTrace = cpu.filter((pair): pair is [number, number] => pair[1] !== null);
      if (t === fixture.missingPackageAt) {
        sample.cpuPowerW = null;
        sample.cpuOffset = sample.cpuTrace = undefined;
      }
      sample.gpus[0].powerW = t === fixture.missingDrawAt ? null : fixture.gpuWatts;
      const trace: [number, number][] = [];
      for (let at = Math.max(0, t - 8000); at <= t; at += 100) trace.push([at, fixture.gpuWatts]);
      rows = appendSample(rows, sample, 60000, trace);
    }
    const sum = windowEnergy(rows, 0);
    close(sum.cpuWh! * 3600, fixture.cpuJ);
    close(sum.energyTotals["0"] * 3600, fixture.gpuJ);
    if (fixture.missingPackageAt !== undefined) {
      assert.deepEqual(packageChart(rows).map(p => [p.t, p.cpuPowerW]), fixture.package);
    }
  });
}

test("a missed read needs a matching anchor and continuous, trustworthy sensor history", () => {
  const missing = {...row(1000), cpuPowerW:null, cpuOffset:undefined};
  for (const trace of [[[0,120],[1000,300],[2000,100]],[[0,100],[1000,-10],[2000,100]],
    [[0,100],[1000,300],[1000,150],[2000,100]],[[0,100],[1000,300],[5000,100]]]) {
    const rows = appendSample([row(0), missing], {...row(trace.at(-1)![0]),cpuTrace:trace as [number,number][]});
    assert.equal(rows[1].cpuPowerW, null);
  }
  const cpuTrace: [number,number][] = [[0,100],[1000,300],[2000,100]];
  const paused = appendSample([row(0), {...missing,breakBefore:true}], {...row(2000),cpuTrace});
  assert.equal(paused[1].cpuPowerW, null);
  const rows = appendSample([row(0),missing],{...row(2000),cpuTrace});
  assert.equal(missing.cpuPowerW, null);
  close(windowEnergy(rows,1500).cpuWh!*3600,75);
});

test("a recovered package peak belongs to both the chart and the energy window", () => {
  for (const step of [1000, 2000, 5000]) {
    let rows: MonitorSample[] = [];
    for (let t = 0; t <= 10000; t += step) {
      const u = Math.floor(t / 2000) * 2000;
      const cpuTrace = [0,2000,6000,8000,10000].filter(k => k <= u)
        .map((k): [number,number] => [k, k === 6000 ? 300 : 100]);
      rows = appendSample(rows, {...row(t), cpuTime:u, cpuTrace,
        cpuPowerW:u === 4000 ? null : u === 6000 ? 300 : 100});
    }
    close(windowEnergy(rows, 0).cpuWh! * 3600, 800);
    close(windowEnergy(rows, 7000).cpuWh! * 3600, 350);
    const chart = packageChart(samplesInWindow(rows, 10000, 4500));
    assert.deepEqual(chart.map(p => [p.t, p.cpuPowerW]), [[6000,300],[8000,100],[10000,100]]);
    assert.ok(packageChart(rows).find(p => p.t === 6000)?.breakBefore);
  }
});
test("the first confirmed point after a break starts at the sensor publication", () => {
  const rows = [row(0), {...row(3000), cpuPowerW:null},
    {...row(6000),cpuTime:5000}, row(7000)];
  close(windowEnergy(rows,0).cpuWh!*3600,200);
});
test("a recovered ring cannot bridge a pause, long cadence hole or invalid power", () => {
  const prior = {...row(0), cpuPowerW:null};
  for (const cpuTrace of [[[2000,200]], [[6000,-1]], [[6000,100],[5000,100]]] as [number,number][][]) {
    const rows = appendSample([prior], {...row(8000),cpuTrace});
    assert.equal(windowEnergy(rows, 0).cpuWh, null);
  }
  const paused = appendSample([prior], {...row(8000),cpuTrace:[[6000,200]],breakBefore:true});
  assert.equal(windowEnergy(paused,0).cpuWh,null);
});
test("NVML covers a missing instantaneous GPU endpoint on either side", () => {
  for (const step of [1000,3000]) {
    let rows: MonitorSample[] = [];
    for (let t=0; t<=6000; t+=step) {
      const r = row(t);
      if (t===3000) r.gpus[0].powerW=null;
      const trace = Array.from({length:1+t/100},(_,i):[number,number]=>[i*100,40]);
      rows = appendSample(rows,r,60000,t ? trace : undefined);
    }
    close(windowEnergy(rows,0).energyTotals["0"] * 3600,240);
    close(windowEnergy(rows,2750).energyTotals["0"] * 3600,130);
  }
});
test("NVML recovery requires one unchanged device and uninterrupted coverage",()=>{
  const a=row(0), b=row(1000);
  a.gpus[0].powerW=null;
  for (const trace of [[[0,40],[1000,40]],[[100,40],[500,40],[1000,40]],[[0,40],[400,40]]] as [number,number][][])
    assert.deepEqual(windowEnergy(appendSample([a],b,60000,trace),0).energyTotals,{});
  b.gpus[0].key="1";
  assert.deepEqual(windowEnergy(appendSample([a],b,60000,[[0,40],[500,40],[1000,40]]),0).energyTotals,{});
});
test("a local clock correction cannot rescale remote sensor time",()=>{
  for (const correction of [0,-900,900]) {
    let rows:MonitorSample[]=[];
    let prior;
    for (let t=0;t<=10000;t+=1000) {
      const wall=t+20+(t>=3000 ? correction : 0);
      const sync=syncClock(prior,wall,40,t);
      prior=sync;
      const ring=Array.from({length:1+t/100},(_,i)=>[i*100,40]);
      rows=appendSample(rows,{...row(t),t:wall,mono:t+20,breakBefore:t===0,
        cpuTime:t+sync.offset,cpuOffset:sync.offset,gpuOffset:sync.offset,sync},
        60000,t ? translateGpuTrace(ring,sync.offset) : undefined);
    }
    const result=windowEnergy(rows,rows.at(-1)!.t-60000);
    // The first HTTP response arrived 20 ms into the measured interval.
    close(result.cpuWh!*3600,998);
    close(result.energyTotals["0"]*3600,399.2);
  }
});
