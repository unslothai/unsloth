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
  let rejectWrite=false, rejectBackup=false;
  let account="alice", epoch=1, role="owner";
  const locks=new Set<string>();
  let cpu:number|null=100;
  let stamp:number | undefined;
  const fixtures = {
    getAuthSessionEpoch:()=>epoch,
    getAuthSessionMark:()=>String(epoch),
    authFetch:async(path:string)=>{
      if(path!=="/api/auth/account") return new Response("",{status:404});
      // Let a session change span an event loop turn, as a real account fetch can.
      await new Promise<void>(resolve=>setImmediate(resolve));
      return Response.json({account_id:account,role,via_api_key:false});
    },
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
      setItem:(k:string,v:string)=>{if(rejectWrite || (rejectBackup && k.endsWith(".v1"))) throw Error("quota");items.set(k,v);},removeItem:(k:string)=>items.delete(k)}});
  Object.defineProperty(navigator,"locks",{configurable:true,value:{
    request:async (_:string,options: {ifAvailable?:boolean;signal?:AbortSignal} | (()=>void),
      fn?:(lock:object)=>void) => {
        locks.add(_);
        if(typeof options === "function") return options();
        if(options.signal && options.ifAvailable) throw Error("Incompatible Web Locks options");
        return fn!({});
    },
  }});
  t.mock.method(Date,"now",()=>now);
  t.mock.method(performance,"now",()=>now);
  const stubs = `export const {useEffect,getApiMonitor}=globalThis.fixtures;
    export const {authFetch,getAuthSessionEpoch,getAuthSessionMark}=globalThis.fixtures;
    export const isTauri=false, getApiPort=()=>null, isAccountOwner=()=>false;
    export const fetchAuthStatus=async()=>({login_mode:"multi"});
    export const AUTH_SESSION_CLEARED_EVENT="cleared", AUTH_SESSION_STORED_EVENT="stored", AUTH_SESSION_MARK_KEY="account";
    export const fetchSystemInfo=opts=>globalThis.fixtures.fetchSystemInfo(opts);
    export const getEnergyMonitor=cursor=>globalThis.fixtures.getEnergyMonitor(cursor);`;
  const store = `import {createStore} from "${import.meta.resolve("zustand/vanilla")}";
    export function create(init){const d=createStore(init);return Object.assign(f=>f(d.getState()),d)}`;
  const loader = `
    export function resolve(id,c,next){
      if(["/energy-collector.ts","/energy-demand.ts","/energy-browser.ts"].some(x=>c.parentURL?.endsWith(x))){
        if(id==="./electricity")return next(id+".ts",c);
        if(id==="zustand")return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(store)}"};
        if(id==="react"||id.startsWith("@/"))
          return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(stubs)}"};
      }
      return next(id,c);
    }`;
  register("data:text/javascript,"+encodeURIComponent(loader),import.meta.url);
  const {EnergyCollector,usePower,changePlan,removeDays} = await import("../src/features/monitor/energy-collector.ts");
  // Preload to keep the mocked scheduler deterministic on slow file systems.
  await import("../src/features/monitor/energy-browser.ts");
  const state=usePower.getState;
  const wait=()=>new Promise<void>(resolve=>setImmediate(resolve));
  async function waitForAccount() {
    if (state().source === "checking") {
      await new Promise<void>((resolve, reject) => {
        const unsubscribe = usePower.subscribe(next => {
          if (next.source === "checking" && !next.error) return;
          unsubscribe();
          clearTimeout(timeout);
          resolve();
        });
        const timeout = setTimeout(() => {
          unsubscribe();
          reject(new Error("Timed out waiting for the account meter"));
        }, 5000);
      });
    }
    assert.equal(state().source, "legacy");
    await wait();
  }
  async function begin() {
    effects.length=0;
    const checking=state().source==="checking";
    EnergyCollector();
    const clean=effects.map(fn=>fn());
    await waitForAccount();
    // React runs the sampler effect again when the account probe resolves.
    if (checking && state().plan.enabled) {
      EnergyCollector();
      clean.push(effects.at(-1)!());
      await wait();
    }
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
  await t.test("legacy archives and writes stay with the immutable account, including a queued edit",async()=>{
    const stop=await begin();
    try {
      await plan(false);
      const aliceKey=[...items.keys()].find(k=>k.endsWith(".v2"))!;
      const original=items.get(aliceKey);
      assert.equal(state().plan.rates[0],"10");
      const changed=async(id:string)=>{
        epoch++; account=id;
        win.dispatchEvent(new Event("cleared"));
        win.dispatchEvent(new Event("stored"));
        await waitForAccount();
      };
      const originalRequest=navigator.locks.request;
      let queued!:()=>void;
      navigator.locks.request=((_:string,fn:()=>void)=>new Promise<void>((ok,fail)=>{
        queued=()=>{try{fn();ok();}catch(e){fail(e);}};
      })) as typeof navigator.locks.request;
      const stale=plan(true);
      navigator.locks.request=originalRequest;
      await changed("bob");
      queued();
      await assert.rejects(stale,/revision/);
      assert.equal(state().revision,0);
      assert.deepEqual(state().plan.rates,initial.rates);
      win.dispatchEvent(Object.assign(new Event("storage"),{key:aliceKey,newValue:original}));
      assert.equal(state().revision,0);
      await changePlan({...initial,rates:["4"]},0);
      assert.equal(items.get(aliceKey),original);
      assert.equal(locks.size,2);
      await changed("alice");
      assert.equal(state().plan.rates[0],"10");
      await plan(true);
      const enabled=items.get(aliceKey);
      role="member";
      await changed("alice");
      assert.equal(state().ownerOnly,true);
      assert.equal(state().plan.enabled,false);
      assert.equal(state().plan.rates[0],"10");
      await assert.rejects(plan(true),/owner/);
      assert.equal(items.get(aliceKey),enabled);
      role="owner";
      await changed("alice");
      assert.equal(state().plan.enabled,true);
    } finally {stop();items.clear();}
  });
  await changePlan({...initial,rates:["10"],enabled:true},0);
  let stop=await begin();
  t.after(()=>stop());
  await advance();
  const reply={kind:"request",status:"completed",started_at:now/1000+0.5,finished_at:now/1000+2.5};
  entries=[{...reply,id:"ok",completion_tokens:50},{...reply,id:"missing",completion_tokens:null}];
  await advance();
  const cost=state().history.generation;
  entries=[];
  await plan(false);
  const pausedRevision=state().revision;
  stop();
  now+=60000;
  await changePlan({...initial,rates:["10"],enabled:true},pausedRevision);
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
  await waitForAccount();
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
  await t.test("a reply entirely past the latest CPU stamp waits instead of showing the previous quote",async()=>{
    const probe=fixtures.fetchSystemInfo;
    let delay=1000;
    fixtures.fetchSystemInfo=async options=>{
      stamp=now-delay;
      return probe(options);
    };
    try {
      await reset(now,"both");
      const finish=(id:string,tokens:number,offset:number)=>({...reply,id,completion_tokens:tokens,
        started_at:now/1000+offset,finished_at:now/1000+offset+0.5});
      entries=[finish("first",7,0.1)];
      await advance();
      assert.equal(state().history.generation.tokens,7);
      entries=[finish("second",150,2.1)];
      await advance();
      assert.equal(state().waiting,true);
      assert.equal(state().history.generation.tokens,7);
      entries=[];
      await advance();
      assert.equal(state().waiting,false);
      assert.equal(state().history.generation.tokens,150);
      // A repeated publication holds the whole interval for another tick.
      delay=4000;
      entries=[finish("third",30,0.4)];
      await advance();
      assert.equal(state().waiting,true);
      assert.equal(state().history.generation.tokens,150);
      delay=1000;
      await advance();
      assert.equal(state().waiting,false);
      assert.equal(state().history.generation.tokens,30);
      assert.equal(state().history.days[day(now)].sum.tokens,187);
    } finally { fixtures.fetchSystemInfo=probe; }
  });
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
  await t.test("slow system replies do not stretch a one-second completion",async()=>{
    await reset(now,"gpu");
    await advance();
    entries=[{...reply,id:"slow",started_at:now/1000+1,finished_at:now/1000+2,completion_tokens:10}];
    systemLatency=2000;
    try { await advance(); } finally {systemLatency=0;}
    const s=state().history.days[day(now)].sum;
    assert.equal(s.genSeconds,1);
    assert.ok(Math.abs(s.genCost-100/3600000*10)<1e-12);
  });
  await t.test("saving an unchanged plan cannot skip a poll or acknowledge an unbooked cursor",async()=>{
    await reset(now,"gpu");
    await advance();
    await plan(true);
    entries=[{...reply,id:"save",started_at:now/1000+1,finished_at:now/1000+2,completion_tokens:47}];
    await advance();
    entries=[];
    await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.seconds,9);
    assert.equal(s.tokens,47);
  });
  await t.test("a rate edit divides the interval without losing an active generation",async()=>{
    await reset(now,"gpu");
    await advance();
    now+=1000;
    await changePlan({...initial,rates:["20"],enabled:true},state().revision);
    entries=[{...reply,id:"edit",started_at:now/1000-0.5,finished_at:now/1000+1,completion_tokens:50}];
    await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.seconds,7);
    assert.equal(s.tokens,50);
    assert.ok(Math.abs(s.cost-100*(4*10+3*20)/3600000)<1e-12);
    assert.ok(Math.abs(s.genCost-100*(0.5*10+1*20)/3600000)<1e-12);
  });
  await t.test("a short freeze is missing coverage even below the long gap threshold",async()=>{
    await reset(now,"gpu");
    await advance();
    document.dispatchEvent(new Event("freeze"));
    now+=9000;
    document.dispatchEvent(new Event("resume"));
    await wait();
    await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.missing,9);
    assert.equal(s.seconds,6);
  });
  await t.test("two tariff changes between polls keep both boundaries",async()=>{
    await reset(now,"gpu");
    await advance();
    for(const rate of ["20","30"]){
      now+=1000;
      await changePlan({...initial,rates:[rate],enabled:true},state().revision);
    }
    await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.seconds,8);
    assert.ok(Math.abs(s.cost-100*(4*10+20+3*30)/3600000)<1e-12);
  });
  await t.test("a duplicate sensor delays both cursors and preserves the intermediate GPU reading",async()=>{
    await reset(now,"both");
    stamp=now+3000;
    await advance();
    const request={...reply,id:"hold",started_at:now/1000+1,finished_at:now/1000+2,completion_tokens:10};
    entries=[request];
    gpuCache={at:now,watts:100,reading:300};
    try {
      await advance();
      assert.equal(state().history.days[day(now)].sum.tokens,0);
      stamp=now+3000;
      gpuCache.reading=100;
      await advance();
      // The final 100 ms belong to the next package reading. They must be
      // deferred exactly once and keep the original GPU triangle intact.
      const partial=state().history.days[day(now)].sum;
      assert.equal(partial.seconds,9.1);
      assert.equal(partial.tokens,10);
      entries=[];
      stamp=now;
      await advance();
      const s=state().history.days[day(now)].sum;
      assert.equal(s.missing,0);
      assert.equal(s.tokens,10);
      assert.equal(s.pricedTokens,10);
      // Each simulated fresh GPU query includes 100 ms of hardware time.
      assert.equal(s.seconds,9.2);
      assert.ok(Math.abs(s.gpu-(3*100+2*3.1*200)/3600000)<1e-12);
    } finally {gpuCache=undefined;}
  });
  await t.test("recover buffered replies after an API timeout without duplicating them",async()=>{
    await reset(now,"gpu");
    await advance();
    const before=now, old=fixtures.getEnergyMonitor;
    const queued=[{...reply,id:"before",started_at:(before+500)/1000,finished_at:(before+2500)/1000,completion_tokens:65},
      {...reply,id:"after",started_at:(before+3500)/1000,finished_at:(before+5500)/1000,completion_tokens:45}];
    let last:string|undefined, polls=0;
    try {
      fixtures.getEnergyMonitor=async (cursor?:string)=>{
        if(!polls++){last=cursor;throw Error("timeout");}
        return {...await old(),entries:cursor && cursor===last?queued:[]};
      };
      await advance();
      await advance();
      await advance();
      const s=state().history.days[day(now)].sum;
      assert.equal(s.tokens,110);
      assert.equal(s.seconds,12);
      assert.equal(s.missing,0);
    } finally {fixtures.getEnergyMonitor=old;}
  });
  await t.test("deleting yesterday preserves the current interval and completion cursor",async()=>{
    const mid=new Date(2026,1,6).getTime();
    await reset(mid-5000,"gpu");
    await advance(); await advance(); await advance();
    now+=1000;
    await removeDays(day(mid-1),day(mid-1),state().revision);
    entries=[{...reply,id:"fresh",started_at:now/1000+0.1,finished_at:now/1000+2.1,completion_tokens:47}];
    await advance(); entries=[]; await advance();
    const h=state().history;
    assert.equal(h.days[day(mid-1)],undefined);
    assert.equal(h.days[day(now)].sum.seconds,11);
    assert.equal(h.days[day(now)].sum.pricedTokens,47);
  });
  await t.test("the first rate edit after enabling does not discard the baseline",async()=>{
    await reset(now,"gpu");
    now+=1000;
    await changePlan({...initial,rates:["20"],enabled:true},state().revision);
    entries=[{...reply,id:"first",started_at:now/1000+0.1,finished_at:now/1000+2.1,completion_tokens:22}];
    await advance(); entries=[]; await advance();
    const s=state().history.days[day(now)].sum;
    assert.equal(s.seconds,7);
    assert.equal(s.tokens,22);
    assert.ok(Math.abs(s.cost-100*(10+120)/3600000)<1e-12);
  });
  await t.test("a longer monitor outage recovers tokens without replaying the measured watts",async()=>{
    await reset(now,"gpu");
    await advance();
    const before=now, old=fixtures.getEnergyMonitor;
    const queued=[{...reply,id:"older",started_at:(before+500)/1000,finished_at:(before+2500)/1000,completion_tokens:65}];
    let last:string|undefined, polls=0;
    try {
      fixtures.getEnergyMonitor=async (cursor?:string)=>{
        if(polls++<2){last??=cursor;throw Error("timeout");}
        return {...await old(),entries:cursor && cursor===last?queued:[]};
      };
      for(let i=0;i<4;i++)await advance();
      const s=state().history.days[day(now)].sum;
      assert.equal(s.tokens,65);
      assert.equal(state().history.generation.tokens,65);
      assert.equal(state().history.generation.incomplete,true);
      assert.equal(s.pricedTokens,0);
      assert.equal(s.partialTokens,true);
      assert.equal(s.seconds,15);
      assert.ok(Math.abs(s.kwh-1500/3600000)<1e-12);
    } finally {fixtures.getEnergyMonitor=old;}
  });
  await t.test("the collector translates driver time and catches a burst between polls", async () => {
    const old = fixtures.fetchSystemInfo;
    const api = fixtures.getEnergyMonitor;
    const skew = 3600000;
    try {
      fixtures.fetchSystemInfo = async opts => {
        const base = await old(opts);
        return {...base, gpu_power_history: Array.from({length:13}, (_,i) =>
          [now+skew-3000+i*250,i>=4 && i<=8 ? 340 : 100])};
      };
      fixtures.getEnergyMonitor = async () => ({...await api(),server_time:(now+skew)/1000});
      await reset(now, "gpu");
      entries = [{...reply, id:"burst", completion_tokens:100,
        started_at:(now+skew+1000)/1000, finished_at:(now+skew+2000)/1000}];
      await advance();
      assert.equal(state().history.generation.tokens,100);
      assert.ok(Math.abs(state().history.generation.gpu - 340/3600000)<1e-12);
    } finally {fixtures.fetchSystemInfo=old;fixtures.getEnergyMonitor=api;}
  });
  await t.test("the collector invalidates a price if a second GPU disappears",async()=>{
    const old=fixtures.fetchSystemInfo;
    try {
      let count=2;
      fixtures.fetchSystemInfo=async opts=>{
        const s=await old(opts);
        return {...s,gpu:{available:true,devices:Array.from({length:count},(_,index)=>
          ({index,power_draw_w:index?360:40}))}};
      };
      await reset(now,"gpu");
      count=1;
      entries=[{...reply,id:"changed",completion_tokens:50,started_at:now/1000+0.1,finished_at:now/1000+2.9}];
      await advance();
      assert.equal(state().history.generation.incomplete,true);
      assert.equal(state().history.generation.cost,0);
    } finally {fixtures.fetchSystemInfo=old;}
  });
  await t.test("an initially delayed clock cannot suppress GPU pulses permanently",async()=>{
    const old=fixtures.fetchSystemInfo,api=fixtures.getEnergyMonitor;
    try {
      let first=true;
      fixtures.getEnergyMonitor=async()=>{
        if(first){now+=1200;first=false;}
        return api();
      };
      fixtures.fetchSystemInfo=async opts=>({...await old(opts),
        gpu_power_history:Array.from({length:25},(_,i)=>[now-6000+250*i,i===18?340:40])});
      await reset(now,"gpu");
      await advance();
      entries=[{...reply,id:"after",completion_tokens:50,started_at:now/1000+1,finished_at:now/1000+2}];
      await advance();
      assert.ok(Math.abs(state().history.generation.gpu*3600000-115)<1e-6);
    } finally {fixtures.fetchSystemInfo=old;fixtures.getEnergyMonitor=api;}
  });

  await t.test("replayed completions cannot recreate an erased date",async()=>{
    const mid=new Date(2026,1,7).getTime();
    await reset(mid-7000,"gpu");
    await advance();
    const old=fixtures.getEnergyMonitor;
    let misses=2;
    try {
      fixtures.getEnergyMonitor=async()=>{if(misses-->0)throw Error("offline");return old()};
      await advance(); await advance();
      await removeDays(day(mid-1),day(mid-1),state().revision);
      entries=[{...reply,id:"old",started_at:(mid-2500)/1000,finished_at:(mid-1800)/1000,completion_tokens:750}];
      await advance();
      assert.equal(state().history.days[day(mid-1)],undefined);
    } finally {fixtures.getEnergyMonitor=old;}
  });
  await t.test("the deletion boundary retains a new reply before the next poll",async()=>{
    await reset(now,"gpu"); await advance(); now+=100;
    await removeDays(day(now),day(now),state().revision);
    entries=[{...reply,id:"new",started_at:now/1000+0.2,finished_at:now/1000+2,completion_tokens:750}];
    await advance();
    assert.equal(state().history.days[day(now)]?.sum.tokens,750);
    assert.equal(state().history.generation.incomplete,true);
  });
  await t.test("tab handoff inherits the committed completion cursor",async()=>{
    await reset(now,"gpu"); await advance();
    const old=fixtures.getEnergyMonitor, request=navigator.locks.request;
    let cursor:string|undefined, emitted="";
    try {
      fixtures.getEnergyMonitor=async (after?:string)=>{cursor=after;const result=await old();emitted=result.cursor;return result};
      await advance();
      const last=emitted;
      stop();
      Object.defineProperty(navigator.locks,"request",{configurable:true,writable:true,value:
        async (_:string,opt:unknown,fn?:(lock:unknown)=>void)=>typeof opt==="function"?opt():fn!(null)});
      now+=400;
      entries=[{...reply,id:"handed",started_at:now/1000-0.3,finished_at:now/1000-0.1,completion_tokens:750}];
      stop=await begin();
      assert.equal(cursor,last);
      assert.equal(state().history.days[day(now)].sum.tokens,750);
    } finally {navigator.locks.request=request;fixtures.getEnergyMonitor=old;}
  });
  await t.test("backup failure leaves the successful primary save visible",async()=>{
    await reset(now,"gpu"); rejectBackup=true;
    try {
      await changePlan({...state().plan,rates:["11"]},state().revision);
      assert.equal(state().plan.rates[0],"11");
      assert.ok(state().backupFailed);
    } finally {rejectBackup=false;}
  });
  await t.test("a login change while unmounted cannot expose another browser meter",async()=>{
    await reset(now,"gpu");
    await advance();
    const date=day(now);
    const seconds=state().history.days[date].sum.seconds;
    assert.ok(seconds>0);
    stop();
    // An auth route removed the collector and its storage listener.
    epoch++; account="bob"; role="member";
    const beforeMount=state();
    stop=await begin();
    assert.deepEqual(beforeMount.plan.rates,initial.rates);
    assert.deepEqual(beforeMount.history.days,{});
    assert.equal(state().ownerOnly,true);
    assert.deepEqual(state().plan.rates,initial.rates);
    assert.deepEqual(state().history.days,{});
    assert.equal(callbacks.size,0);
    stop();
    epoch++; account="alice"; role="owner";
    stop=await begin();
    assert.equal(state().ownerOnly,false);
    assert.equal(state().plan.rates[0],"10");
    assert.equal(state().history.days[date].sum.seconds,seconds);
  });
});
