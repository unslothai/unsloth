// SPDX-License-Identifier: AGPL-3.0-only
import { register } from "node:module";
import assert from "node:assert/strict";
import test from "node:test";
import { initial, total, day } from "../src/features/monitor/electricity.ts";

test("the sampler distinguishes explicit pauses, concurrent replies and passive tabs", async t => {
  const effects: Array<() => (() => void) | undefined> = [];
  const callbacks = new Map<number, () => void>();
  const items = new Map<string,string>();
  let now = new Date(2026,1,1,12).getTime(), num = 0, entries: object[] = [];
  let scheduled=0,systemLatency=0;
  let gpuCache:{at:number;watts:number;reading:number}|undefined;
  const win = Object.assign(new EventTarget(), {
    setTimeout(fn: () => void,ms:number) { scheduled=ms; callbacks.set(++num,fn); return num; },
    clearTimeout(id: number) { callbacks.delete(id); },
  });
  let rejectWrite=false;
  let cpu:number|null=100;
  let stamp:number | undefined;
  const fixtures = {
    useEffect(fn: () => (() => void) | undefined) { effects.push(fn); },
    async fetchSystemInfo({gpuMaxAgeMs}:{gpuMaxAgeMs:number}) {
      if(gpuCache && now-gpuCache.at>=gpuMaxAgeMs) {
        now+=100;
        gpuCache.at=now;
        gpuCache.watts=gpuCache.reading;
      }
      if(systemLatency){ now+=systemLatency; stamp=now; }
      return {cpu:{power_draw_w:cpu,sampled_at_ms:stamp,sample_age_ms:stamp==null?undefined:now-stamp},gpu:{available:true,devices:[{power_draw_w:gpuCache?.watts??100}]}}; },
    async getApiMonitor() { return {server_time:now/1000,logging_enabled:true,entries}; },
    async getEnergyMonitor() {
      return {server_time:now/1000,logging_enabled:true,cursor:"epoch."+num,partial:false,entries};
    },
  };
  Object.assign(globalThis, {document:new EventTarget(), window:win, fixtures,
    localStorage: {getItem:(k:string)=>items.get(k)??null,
      setItem:(k:string,v:string)=>{if(rejectWrite) throw Error("quota");items.set(k,v);},removeItem:(k:string)=>items.delete(k)}});
  Object.defineProperty(navigator,"locks",{configurable:true,value:{
    request:async (_:string,options: {ifAvailable?:boolean;signal?:AbortSignal} | (()=>void),
      fn?:(lock:object)=>void) => {
        if(typeof options === "function") return options();
        if(options.signal && options.ifAvailable) throw Error("Incompatible Web Locks options");
        return fn!({});
    },
  }});
  t.mock.method(Date,"now",()=>now);
  t.mock.method(performance,"now",()=>now);
  const stubs = `export const {useEffect,fetchSystemInfo,getApiMonitor,getEnergyMonitor}=globalThis.fixtures;`;
  const store = `import {createStore} from "${import.meta.resolve("zustand/vanilla")}";
    export function create(init){const d=createStore(init);return Object.assign(f=>f(d.getState()),d)}`;
  const loader = `
    export function resolve(id,c,next){
      if(c.parentURL?.endsWith("/energy-collector.ts")){
        if(id==="./electricity")return next(id+".ts",c);
        if(id==="zustand")return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(store)}"};
        if(id==="react"||id.startsWith("@/"))
          return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(stubs)}"};
      }
      return next(id,c);
    }`;
  register("data:text/javascript,"+encodeURIComponent(loader),import.meta.url);
  const {EnergyCollector,usePower,changePlan} = await import("../src/features/monitor/energy-collector.ts");
  const state=usePower.getState;
  const wait=()=>new Promise<void>(resolve=>setImmediate(resolve));
  async function begin() {
    effects.length=0;
    EnergyCollector();
    const clean=effects.map(fn=>fn());
    await wait();
    return ()=>clean.forEach(fn=>fn?.());
  }
  async function advance() {
    now+=3000;
    const [key,fn]=callbacks.entries().next().value!;
    callbacks.delete(key);
    fn();
    await wait();
  }
  const plan=(enabled:boolean)=>changePlan({...initial,rates:["10"],enabled},state().revision);
  await plan(true);
  let stop=await begin();
  t.after(()=>stop());
  await advance();
  const reply={kind:"request",status:"completed",started_at:now/1000+0.5,finished_at:now/1000+2.5};
  entries=[{...reply,id:"ok",completion_tokens:50},{...reply,id:"missing",completion_tokens:null}];
  await advance();
  const cost=state().history.generation;
  entries=[];
  await plan(false);
  stop();
  now+=60000;
  await plan(true);
  stop=await begin();
  await advance();
  const sum=state().history.days[day(now)].sum;
  assert.equal(sum.missing,0);
  assert.equal(sum.seconds,9);
  assert.equal(cost.incomplete,true);
  assert.equal(sum.pricedTokens??0,0);
  // Very short completed requests must not collapse to empty intervals.
  entries=Array.from({length:1000},(_,i)=>({
    id:"q"+i,kind:"request",status:"completed",completion_tokens:10,
    started_at:now/1000+0.5+i*0.002,finished_at:now/1000+0.5003+i*0.002,
  }));
  await advance();
  assert.equal(state().history.days[day(now)].sum.pricedTokens,10000);
  stop();
  usePower.setState({session:"",tracking:false});
  EnergyCollector();
  const dispose=effects.at(-2)!();
  assert.equal(Math.round(total(state().history,"Session",state().session,now).seconds),12);
  dispose?.();

  async function reset(at:number,mode:"cpu"|"gpu"|"both",initialCpu:number|null=100) {
    stop();
    entries=[];
    now=at;
    cpu=initialCpu;
    stamp=undefined;
    rejectWrite=false;
    items.clear();
    await changePlan({...initial,mode,enabled:true,rates:["10"]},0);
    stop=await begin();
  }
  await t.test("a slow GPU probe must not reuse the previous poll as a fresh endpoint",async()=>{
    // The Studio server timestamps the cache when the hardware query completes.
    // 100 ms of probe time leaves the cached idle sample only 2.9 s old at t=3.
    gpuCache={at:0,watts:100,reading:100};
    try {
      await reset(now,"gpu");
      gpuCache.reading=300;
      const [id,fn]=callbacks.entries().next().value!;
      callbacks.delete(id);
      now+=scheduled;
      fn();
      await wait();
      const sum=state().history.days[day(now)].sum;
      assert.equal(state().sample?.gpu,300);
      assert.equal(sum.seconds,3);
      assert.ok(Math.abs(sum.kwh-1/6000)<1e-12);
    } finally { gpuCache=undefined; }
  });
  await t.test("slow startup must not poll the same CPU publication 100 ms later",async()=>{
    systemLatency=4000;
    await reset(now,"both");
    systemLatency=0;
    const first=now;
    const [id,fn]=callbacks.entries().next().value!;
    callbacks.delete(id);
    now+=scheduled;
    stamp=now-first>=2050?first+2050:first;
    fn();
    await wait();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.missing,0);
    assert.ok(s.seconds>=2.05 && s.seconds<=3);
    assert.ok(Math.abs(s.kwh-s.cpu-s.gpu)<1e-12);
  });
  await t.test("a delayed CPU reader starts combined metering at the first complete pair",async()=>{
    await reset(now,"both",null);
    await advance();
    cpu=100;
    await advance();
    await advance();
    const s=total(state().history,"Session",state().session,now);
    assert.equal(s.seconds,3);
    assert.equal(s.missing,0);
    assert.ok(Math.abs(s.kwh-1/6000)<1e-12);
    assert.ok(Math.abs(s.cost-1/600)<1e-12);
    assert.ok(Math.abs(s.kwh-s.cpu-s.gpu)<1e-12);
    cpu=null;
    await advance();
    cpu=100;
    await advance();
    assert.equal(state().history.days[day(now)].sum.missing,6);
  });
  await t.test("sensor startup cannot suppress real gaps or unmetered completions",async()=>{
    await reset(now,"both",null);
    for(let i=0;i<6;i++) await advance();
    assert.equal(state().history.days[day(now)].sum.missing,18);
    await reset(now,"cpu",null);
    entries=[{...reply,id:"warmup",started_at:now/1000+1,finished_at:now/1000+2,completion_tokens:12}];
    cpu=100;
    await advance();
    const sum=state().history.days[day(now)].sum;
    assert.equal(sum.missing,3);
    assert.equal(sum.tokens,12);
    assert.equal(sum.pricedTokens??0,0);
    assert.ok(state().history.generation.incomplete);
  });
  await t.test("GPU-only metering never waits for a CPU reader",async()=>{
    await reset(new Date(2026,1,1,13).getTime(),"gpu",null);
    await advance();
    assert.equal(state().history.days[day(now)].sum.seconds,3);
    cpu=100;
  });
  await t.test("one failed write retries energy and completions exactly once",async()=>{
    await reset(now,"gpu");
    await advance();
    rejectWrite=true;
    entries=[{...reply,id:"retry",started_at:now/1000+1,finished_at:now/1000+2,completion_tokens:12}];
    await advance();
    assert.ok(state().error);
    rejectWrite=false;
    await advance();
    entries=[];
    await advance();
    const s=total(state().history,"Today",state().session,now);
    assert.equal(s.seconds,12);
    assert.equal(s.tokens,12);
    assert.equal(s.missing,0);
    assert.equal(state().error,"");
  });
  await t.test("a prolonged write outage leaves a coverage warning",async()=>{
    await reset(now,"gpu");
    await advance();
    rejectWrite=true;
    for(let i=0;i<5;i++) await advance();
    rejectWrite=false;
    await advance();
    assert.equal(state().history.days[day(now)].sum.missing,18);
  });
  await t.test("a suspended tab splits missing time at midnight",async()=>{
    await reset(new Date(2026,1,1,23,59,27).getTime(),"gpu");
    await advance();
    document.dispatchEvent(new Event("freeze"));
    now+=60000;
    document.dispatchEvent(new Event("resume"));
    await wait();
    const days=state().history.days;
    assert.equal(days[day(now-60000)].sum.missing,30);
    assert.equal(days[day(now)].sum.missing,30);
  });
  await t.test("stale CPU stamps never add extra energy",async()=>{
    await reset(now,"cpu");
    stamp=now+3000;
    await advance();
    await advance();
    await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.seconds,3);
    assert.equal(s.missing,6);
    assert.ok(Math.abs(s.kwh-100*3/3600000)<1e-10);
    stamp=now+3000;
    await advance();
    assert.equal(state().history.days[day(now)].sum.seconds,6);
  });
});
