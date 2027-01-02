// SPDX-License-Identifier: AGPL-3.0-only
import { register } from "node:module";
import assert from "node:assert/strict";
import test from "node:test";
import { initial, book, empty, report } from "../src/features/monitor/electricity.ts";

test("the server owns accounting, migration and revisions", { timeout: 30_000 }, async (t) => {
  const effects: Array<() => (() => void) | undefined> = [];
  const timers = new Map<number, () => Promise<void>>();
  let onScheduled: (() => void) | undefined;
  const items = new Map<string,string>();
  let delay = 0;
  let seq = 0, epoch = 0, samples = 0, reads = 0, writes = 0;
  let owner = true, desktopPort: number | null = 12345;
  let markMissing = false;
  let multi = false;
  const calls: {path:string; method:string; body?:any}[] = [];
  const doc = Object.assign(new EventTarget(), {hidden:false});
  const win = Object.assign(new EventTarget(), {
    setTimeout(fn: () => Promise<void>, ms: number) {
      delay = ms;
      timers.set(++seq, fn);
      onScheduled?.();
      onScheduled = undefined;
      return seq;
    },
    clearTimeout(id:number){timers.delete(id)},
  });
  const plan = {...initial, enabled:true, rates:["4.61"]};
  function snapshot(revision=1) {
    const stats = {...empty(),tokens:135,seconds:10,cost:0.125};
    return {
      initialized:true, canImport:true, session:"session-123", revision, history:book(), plan,
      totals:{Session:stats, Today:stats, Month:stats,"All time":stats, Generation:stats},
      sample:{cpu:null,gpu:35,t:9000}, busy:false,error:false, rate:4.61,
      timezone:"Europe/Moscow",today:"2026-02-01"
    };
  }
  const fresh = () => Response.json({...snapshot(0),initialized:false,plan:initial});
  let respond: (path:string,init:RequestInit)=>Response|Promise<Response> = fresh;
  let browserLoads = 0;
  let requested!: () => void, release!: () => void;
  const browserRequested = new Promise<void>((resolve) => { requested = resolve; });
  const browserReady = new Promise<void>((resolve) => { release = resolve; });
  t.after(() => release());
  const fixtures = {
    beforeBrowserReady() {
      browserLoads++;
      requested();
      return browserReady;
    },
    useEffect(fn: () => (() => void) | undefined) {effects.push(fn);},
    authFetch:async(path:string, init:RequestInit={})=>{
      calls.push({path,method:init.method??"GET",body:init.body?JSON.parse(String(init.body)):undefined});
      return respond(path,init);
    },
    fetchSystemInfo:async()=>{samples++;return null;},
    getEnergyMonitor:async()=>{samples++;return null;},
    getApiPort:()=>desktopPort,
    isAccountOwner:()=>owner,
    fetchAuthStatus:async()=>({login_mode:multi?"multi":"single"}),
    getAuthSessionMark:()=>markMissing ? null : String(epoch),
    getAuthSessionEpoch:()=>epoch,
  };
  Object.assign(globalThis,{
    document:doc,window:win,fixtures,
    localStorage: {
      getItem:(k:string)=>{reads++;return items.get(k)??null;},
      setItem:(k:string,v:string)=>{writes++;items.set(k,v);},
      removeItem:(k:string)=>{writes++;items.delete(k);},
    }
  });
  const stubs = `
    export const {useEffect,authFetch,fetchSystemInfo,getEnergyMonitor,getApiPort,isAccountOwner,getAuthSessionEpoch,getAuthSessionMark,fetchAuthStatus}=globalThis.fixtures;
    export const isTauri=true,AUTH_SESSION_CLEARED_EVENT="cleared",AUTH_SESSION_STORED_EVENT="stored",AUTH_SESSION_MARK_KEY="account";`;
  const store = `import {createStore} from "${import.meta.resolve("zustand/vanilla")}";
    export function create(init){const d=createStore(init);return Object.assign(f=>f(d.getState()),d)}`;
  // Delay the real module to simulate a session change during a cold download.
  const browserModule = "data:text/javascript," + encodeURIComponent(`
    export * from "${new URL("../src/features/monitor/energy-browser.ts", import.meta.url).href}";
    await globalThis.fixtures.beforeBrowserReady();`);
  const loader = `
    export function resolve(id,c,next){
      if(["/energy-collector.ts","/energy-demand.ts","/energy-browser.ts"].some(x=>c.parentURL?.endsWith(x))){
        if(id==="./energy-browser.ts")return {shortCircuit:true,url:${JSON.stringify(browserModule)}};
        if(id==="./electricity")return next(id+".ts",c);
        if(id==="zustand")return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(store)}"};
        if(id==="react"||id.startsWith("@/"))
          return {shortCircuit:true,url:"data:text/javascript,${encodeURIComponent(stubs)}"};
      }
      return next(id,c);
    }`;
  register("data:text/javascript,"+encodeURIComponent(loader),import.meta.url);
  const {EnergyCollector,usePower,changePlan,removeDays,readGaps,readArchive,removeArchiveDays} = await import("../src/features/monitor/energy-collector.ts");
  const {retainMeterView} = await import("../src/features/monitor/energy-demand.ts");
  let releaseView=retainMeterView();
  t.after(()=>releaseView());
  const state=usePower.getState;
  const wait=async()=>{for(let i=0;i<3;i++)await new Promise<void>(r=>setImmediate(r));};
  // A dynamic import may take any number of event-loop turns. Await the
  // real poll, except when a race test deliberately holds its response.
  const advance=()=>{
    assert.equal(timers.size,1);
    const [id,tick]=timers.entries().next().value!;
    timers.delete(id);
    return tick();
  };
  const changeUser=async()=>{
    ++epoch;
    win.dispatchEvent(new Event("cleared"));
    const scheduled = new Promise<void>(resolve => { onScheduled = resolve; });
    win.dispatchEvent(new Event("stored"));
    await scheduled;
    assert.equal(timers.size, 1);
  };
  const key="studio.electricity.v2";
  const disk={plan,revision:7,history:book()};
  const last=Date.parse("2026-02-01T10:00:00Z");
  const live={...book(),last,cursor:"private",pending:true,running:["secretId"],days:{
    "2026-02-01":{sum:{...empty(),seconds:7},run:empty(),session:"abc"}
  }};
  items.set(key,JSON.stringify(disk));
  items.set(key+".current",JSON.stringify({revision:7,history:live}));
  const local=new Map(items);
  respond=()=>new Response("",{status:503});
  EnergyCollector();
  const clean=effects.map(fn=>fn());
  t.after(()=>clean.forEach(fn=>fn?.()));
  await wait();

  await t.test("503 cannot activate browser billing or expose local data", async()=>{
    assert.match(calls[0].path,/^\/api\/energy\?/);
    assert.equal(reads,0);
    assert.equal(samples,0);
    assert.equal(state().plan.enabled,false);
    assert.ok(state().error);
    await assert.rejects(changePlan(plan,0));
    assert.equal(writes,0);
  });
  await t.test("the browser engine loads only for a local archive and respects a login change", {
    timeout: 10_000,
  }, async () => {
    assert.equal(browserLoads, 0);
    items.clear();
    respond = fresh;
    await advance();
    assert.equal(state().source, "server");
    assert.equal(browserLoads, 0);
    for (const [k, value] of local) items.set(k, value);
    const loading = advance();
    await browserRequested;
    assert.equal(browserLoads, 1);
    owner = false;
    respond = () => Response.json(snapshot(6));
    await changeUser();
    const atLogin = reads;
    release();
    await loading;
    assert.equal(reads, atLogin);
    assert.equal(writes, 0);
    assert.equal(state().revision, 6);
    assert.equal(samples, 0);
    assert.ok(calls.every((call) => call.method === "GET"));
    owner = true;
  });
  await t.test("import the persisted active day with the archive once for the local Desktop owner",async()=>{
    calls.length=0;
    respond=path=>path==="/api/energy/import"?Response.json(snapshot()):fresh();
    await advance();
    assert.equal(calls.length,2);
    const imp=calls[1];
    assert.equal(imp.path,"/api/energy/import");
    assert.equal(imp.method,"POST");
    assert.equal(imp.body.history.days["2026-02-01"].sum.seconds,7);
    assert.equal(imp.body.plan.rates[0],"4.61");
    assert.equal(imp.body.history.generation.incomplete,true);
    assert.doesNotMatch(JSON.stringify(imp.body),/private|secretId/);
    assert.deepEqual(items,local);
    assert.equal(state().source,"server");
    assert.equal(state().totals?.Month.tokens,135);
    assert.equal(state().sample?.gpu,35);
    assert.equal(state().rate,4.61);
    respond=()=>Response.json(snapshot());
    await advance();
    assert.equal(calls.filter(x=>x.method==="POST").length,1);
    assert.equal(samples,0);
    assert.equal(browserLoads,1);
  });
  await t.test("server polling follows visible report consumers without double polling",async()=>{
    const second=retainMeterView();
    releaseView();
    assert.equal(timers.size,1);
    second();
    assert.equal(timers.size,0);
    assert.equal(state().awaitingView,true,"do not mount a form with cached prices after a pause");
    const count=calls.length;
    document.dispatchEvent(new Event("visibilitychange"));
    await wait();
    assert.equal(calls.length,count);
    releaseView=retainMeterView();
    assert.equal(state().awaitingView,true);
    await wait();
    assert.equal(calls.length,count+1);
    assert.equal(state().awaitingView,false);
    assert.equal(timers.size,1);
    assert.equal(samples,0);
  });
  await t.test("stale polls and browser storage events cannot overwrite a confirmed save",async()=>{
    let release!:(r:Response)=>void;
    respond=path=>path==="/api/energy/settings"
      ? Response.json({...snapshot(2),plan:{...plan,rates:["10"]}})
      : new Promise<Response>(r=>{release=r;});
    const stale = advance();
    await changePlan({...plan,rates:["10"]},1);
    const edit=calls.at(-1)!;
    assert.equal(edit.method,"PUT");
    assert.equal(edit.body.expected,1);
    assert.equal(edit.body.archiveOnChange,true);
    assert.equal(edit.body.timezone,"Europe/Moscow");
    release(Response.json(snapshot(1)));
    win.dispatchEvent(Object.assign(new Event("storage"),{key}));
    await stale;
    assert.equal(state().revision,2);
    assert.equal(state().plan.rates[0],"10");
    assert.deepEqual(items,local);
  });
  await t.test("a stale deletion refreshes from the server and never erases browser history",async()=>{
    respond=path=>path==="/api/energy/delete"?new Response("",{status:409}):Response.json(snapshot(3));
    await assert.rejects(removeDays("2026-01-01","2026-01-10",2),/revision/);
    const call=calls.find(x=>x.path==="/api/energy/delete")!;
    assert.equal(call.method,"POST");
    assert.deepEqual(call.body,{from:"2026-01-01",to:"2026-01-10",expected:2});
    assert.equal(state().revision,3);
    assert.deepEqual(items,local);
    respond=()=>Response.json(snapshot(4));
    await removeDays("2026-01-01","2026-01-10",3);
    assert.equal(state().revision,4);
    respond=()=>Response.json({detail:"currency"},{status:400});
    await assert.rejects(changePlan({...plan,currency:"USD"},4),/currency/);
    assert.equal(state().revision,4);
  });
  await t.test("a server outage and later 404 never restart browser billing",async()=>{
    respond=()=>new Response("",{status:404});
    await advance();
    assert.ok(state().error);
    assert.equal(state().sample,null);
    assert.equal(state().source,"server");
    assert.equal(samples,0);
    assert.equal(writes,0);
  });
  await t.test("a hidden document stops refreshing and resumes without another writer",async()=>{
    doc.hidden=true;doc.dispatchEvent(new Event("visibilitychange"));
    assert.equal(timers.size,0);
    respond=()=>Response.json(snapshot(4));
    doc.hidden=false;doc.dispatchEvent(new Event("visibilitychange"));
    await wait();
    assert.equal(state().revision,4);
    assert.equal(timers.size,1);
  });
  await t.test("a different account or remote server cannot import local history",async()=>{
    const initialReads=reads;
    calls.length=0;
    owner=false;respond=fresh;
    await changeUser();
    assert.equal(state().revision,0);
    assert.equal(state().plan.enabled,false);
    desktopPort=null;owner=true;
    await changeUser();
    assert.equal(reads,initialReads);
    assert.ok(calls.every(x=>x.method==="GET"));
    assert.equal(writes,0);
  });
  await t.test("unattributed browser history cannot auto-import in a shared Desktop installation",async()=>{
    desktopPort=8888;multi=true;calls.length=0;respond=fresh;
    await changeUser();
    assert.ok(calls.every(x=>x.method==="GET"));
    assert.equal(state().revision,0);
    multi=false;
  });
  await t.test("legacy v1 import survives a race with another window",async()=>{
    desktopPort=8888;items.clear();items.set("studio.electricity.v1",JSON.stringify(disk));
    let imported=false;
    respond=path=>{
      if(path==="/api/energy/import"){imported=true;return new Response("",{status:409});}
      return imported?Response.json(snapshot(6)):fresh();
    };
    await changeUser();
    assert.ok(imported);
    assert.equal(state().revision,6);
    assert.equal(writes,0);
  });
  await t.test("a late response from a previous user is discarded",async()=>{
    let release!:(r:Response)=>void;
    respond=()=>new Promise<Response>(r=>{release=r;});
    const stale = advance();
    respond=()=>Response.json(snapshot(1));
    await changeUser();
    release(Response.json(snapshot(99)));
    await stale;
    assert.equal(state().revision,1);
    assert.equal(timers.size,1);
  });
  await t.test("an account without import rights cannot read a local backup",async()=>{
    const initialReads=reads;
    respond=()=>Response.json({...snapshot(0),initialized:false,canImport:false});
    await changeUser();
    assert.equal(reads,initialReads);
    assert.equal(state().source,"server");
  });
  await t.test("invalid local data and failed imports cannot overwrite a backup",async()=>{
    items.clear();
    items.set(key,"{");
    respond=fresh;
    await changeUser();
    assert.equal(state().error,"import");
    assert.equal(state().source,"checking");
    assert.equal(items.get(key),"{");
    items.set(key,JSON.stringify(disk));
    respond=path=>path==="/api/energy/import"?new Response("",{status:422}):fresh();
    await advance();
    assert.equal(calls.at(-1)!.path, "/api/energy/import");
    assert.equal(timers.size, 1);
    assert.equal(delay, 10000);
    assert.equal(state().error,"import");
    assert.equal(items.get(key),JSON.stringify(disk));
    assert.equal(writes,0);
    respond=()=>Response.json(snapshot(1));
    await advance();
    assert.equal(state().error,"");
  });
  await t.test("a successful enable promptly resumes updates and validation preserves edits",async()=>{
    respond=()=>Response.json({...snapshot(2),plan:initial});
    await advance();
    assert.ok(delay>=10000);
    respond=()=>Response.json(snapshot(3));
    await changePlan(plan,2);
    assert.equal(delay,3000);
    respond=()=>new Response("",{status:422});
    await assert.rejects(changePlan({...plan,rates:["-1"]},3),/invalid/);
    assert.equal(state().revision,3);
  });
  await t.test("malformed snapshots and failed writes retain committed server data",async()=>{
    respond=()=>Response.json({plan,revision:99});
    await advance();
    assert.ok(state().error);
    assert.equal(state().revision,3);
    assert.equal(state().totals?.Month.tokens,135);
    respond=()=>new Response("",{status:503});
    await assert.rejects(removeDays("0000-01-01","9999-12-31",3),/server/);
    assert.equal(state().revision,3);
    assert.equal(writes,0);
  });
  await t.test("a session mark created during a write does not leave polling and editing locked", async()=>{
    markMissing=true;
    respond=()=>Response.json(snapshot(3));
    await advance();
    respond=()=>{
      markMissing=false;
      return Response.json(snapshot(4));
    };
    await assert.rejects(changePlan(plan,3),/revision/);
    assert.equal(state().revision,3);
    await advance();
    assert.equal(state().revision,4);
    respond=()=>Response.json(snapshot(5));
    await changePlan(plan,4);
    assert.equal(state().revision,5);
    respond=()=>Response.json(snapshot(3));
    await changeUser();
  });
  await t.test("switching accounts discards a late save and unlocks the editor",async()=>{
    let release!:(r:Response)=>void;
    respond=()=>new Promise<Response>(r=>{release=r;});
    const save=changePlan(plan,3);
    await wait();
    respond=()=>Response.json(snapshot(1));
    await changeUser();
    release(Response.json(snapshot(4)));
    await assert.rejects(save,/revision/);
    assert.equal(state().revision,1);
    respond=()=>Response.json(snapshot(2));
    await changePlan(plan,1);
    assert.equal(state().revision,2);
    assert.equal(samples,0);
  });
  await t.test("unchanged revisions keep the tariff form stable while totals refresh",async()=>{
    const active=state().plan;
    const updated=snapshot(2);
    updated.totals.Today.tokens=900;
    respond=()=>Response.json(updated);
    await advance();
    assert.equal(state().totals?.Today.tokens,900);
    assert.equal(state().plan,active);
  });
  await t.test("a malformed period cannot crash the report or keep a stale live price",async()=>{
    const raw=snapshot(2);
    for (const bad of [
      {totals:{...raw.totals,Today:{}}},
      {totals:{...raw.totals,Today:{...raw.totals.Today,estimated:"yes"}}},
      {waiting:1},
      {ownerOnly:"yes"},
      {archives:[{currency:"RUB",cost:-1}]},
      {host:{currency:"USD",cost:10,rows:[{}]}},
      {host:{rows:[],incomplete:1}},
      {host:{rows:[{kind:"user",label:"Ada",seconds:1,tokens:-1}]}},
      {host:{rows:[{kind:"user",label:"Ada",seconds:-1,tokens:123}]}},
      {host:{currency:"USD",cost:2,kwh:0.5,unpriced:0,missing:0,
        rows:[{kind:"user",label:"Ada",cost:2,kwh:0.5,unpriced:0}]}},
    ]) {
      respond=()=>Response.json({...raw,...bad});
      await advance();
      assert.ok(state().error);
      assert.equal(state().sample,null);
      assert.equal(state().rate,null);
      assert.equal(state().totals?.Today.tokens,900);
    }
    respond=()=>Response.json(snapshot(2));
    await advance();
  });
  const health = {
    savedAt:12345, delayed:true, yesterday:"2026-01-31", previousMonth:"2026-01",
    dayBefore:null, monthBefore:empty(),
  };
  await t.test("gap reads are owner-only and bound to the current session and revision",async()=>{
    const signal=new AbortController().signal;
    const report={day:"2026-02-01",revision:2,timezone:"Europe/Moscow",missing:0,measured:3,rows:[],truncated:false};
    assert.equal(state().health,undefined);
    await assert.rejects(readGaps(report.day,signal),/revision/);
    respond=()=>Response.json({...snapshot(2),health});
    await advance();
    assert.deepEqual(state().health,health);
    const sent=calls.length;
    for(const bad of ["","2026-02-29","2026-02-02"]) await assert.rejects(readGaps(bad,signal),/invalid/);
    assert.equal(calls.length,sent);
    respond=()=>Response.json(report);
    assert.deepEqual(await readGaps(report.day,signal),report);
    assert.equal(calls.at(-1)?.path,"/api/energy/gaps?day=2026-02-01&expected=2");
    for(const action of ["deletion","logout"]) {
      let release!:(r:Response)=>void;
      respond=()=>new Promise<Response>(r=>{release=r;});
      const late=readGaps(report.day,signal);
      respond=()=>Response.json({...snapshot(action==="deletion"?3:2),health});
      if(action==="deletion") await removeDays(report.day,report.day,2);
      else await changeUser();
      release(Response.json({...report,revision:action==="deletion"?2:3}));
      await assert.rejects(late,/revision/);
    }
    respond=()=>new Response("",{status:403});
    await assert.rejects(readGaps(report.day,signal),/server/);
    assert.equal(state().health,undefined);
    respond=()=>Response.json({...snapshot(2),health:{...health,dayBefore:{cost:-1}}});
    await changeUser();
    assert.equal(state().health,undefined);
    assert.equal(state().totals?.Today.cost,0.125);
  });
  await t.test("a new currency keeps old totals distinct and owner activity clears on session changes",async()=>{
    const archives=[{id:"f".repeat(32),revision:1,source:"currency",currency:"RUB",timezone:"UTC",first:"2026-03-01",last:"2026-03-31",kwh:1,cost:8,unpriced:0,missing:0,tokens:100}];
    const row={label:"", kind:"retired",tokens:112,seconds:0.5};
    const host={rows:[row,{kind:"user",label:"Ada",tokens:12,seconds:3.75}],incomplete:true};
    const next={...plan,currency:"USD",rates:["4"]};
    respond=()=>Response.json({...snapshot(3),plan:next,archives,host});
    await changePlan(next,2);
    assert.equal(state().plan.currency,"USD");
    assert.deepEqual(state().archives,archives);
    assert.deepEqual(state().host,host);
    const archive=state().archives![0];
    const dates={first:"2026-03-01",last:"2026-03-31"};
    const signal=new AbortController().signal;
    const day={day:dates.first,kwh:1,cpu:0.6,gpu:0.4,cost:8,unpriced:0,missing:0,tokens:100,...host};
    respond=()=>Response.json({revision:1,count:1,days:[day]});
    // Older servers can ignore detail=false. Never keep personal rows in list/CSV pages.
    const summary=await readArchive(archive,dates,0,signal,false);
    assert.match(calls.at(-1)!.path,/detail=false/);
    assert.equal(summary.days[0].rows,undefined);
    assert.equal(summary.days[0].incomplete,undefined);
    assert.equal(summary.days[0].cost,8);
    const page=await readArchive(archive,dates,0,signal);
    assert.equal(page.days[0].cost,8);
    assert.deepEqual(page.days[0].rows,host.rows);
    assert.equal(page.days[0].incomplete,true);
    assert.match(calls.at(-1)!.path,/archive\/f{32}\?first=2026-03-01&last=2026-03-31&offset=0&limit=100$/);
    respond=()=>Response.json({revision:2,count:1,days:[day]});
    await assert.rejects(readArchive(archive,dates,0,signal),/revision/);
    respond=()=>Response.json({revision:1,count:1,days:[{...day,cost:-1}]});
    await assert.rejects(readArchive(archive,dates,0,signal),/server/);
    let release!:(r:Response)=>void;
    respond=()=>new Promise<Response>(r=>{release=r;});
    const late=readArchive(archive,dates,0,signal);
    respond=()=>Response.json(snapshot(3));
    await changeUser();
    release(Response.json({revision:1,count:1,days:[day]}));
    await assert.rejects(late,/revision/);
    await assert.rejects(removeArchiveDays(archive,dates),/revision/);
    assert.equal(state().archives,undefined);
    assert.equal(state().host,undefined);
    assert.equal(state().plan.currency,"RUB");
  });
  await t.test("members never receive owner activity in the display store or archive view", async()=>{
    const archive={id:"e".repeat(32),revision:1,source:"zone",currency:"RUB",timezone:"UTC",kwh:1,cost:8,unpriced:0,missing:0,tokens:100};
    const host={rows:[{kind:"user",label:"other",tokens:112,seconds:2}],incomplete:true};
    owner=false;
    try {
      respond=()=>Response.json({...snapshot(3),ownerOnly:true,host,health,archives:[archive]});
      await changeUser();
      assert.equal(state().host,undefined);
      assert.equal(state().ownerOnly,true);
      assert.equal(state().plan.enabled,false);
      assert.equal(state().tracking,false);
      assert.equal(state().sample,null);
      assert.equal(state().totals?.Today.cost,0.125);
      const sent=calls.length;
      assert.equal(state().health,undefined);
      await assert.rejects(readGaps("2026-02-01",new AbortController().signal),/revision/);
      await assert.rejects(changePlan(plan,3),/owner/);
      assert.equal(calls.length,sent);
      const day={day:"2026-03-01",kwh:1,cpu:0.6,gpu:0.4,cost:8,unpriced:0,missing:0,tokens:100};
      respond=()=>Response.json({revision:1,count:1,days:[{...day,...host}]});
      const page=await readArchive(state().archives![0],{first:day.day,last:day.day},0,new AbortController().signal);
      assert.deepEqual(page.days,[day]);
    } finally {
      owner=true;
      respond=()=>Response.json(snapshot(3));
      await changeUser();
    }
  });
  await t.test("a bad archive summary leaves the live meter available but cannot be read or deleted", async () => {
    const broken = { id:"d".repeat(32), revision:1, source:"currency", damaged:true };
    respond = () => Response.json({...snapshot(3), archives:[broken]});
    await advance();
    assert.equal(state().source, "server");
    assert.equal(state().revision, 3);
    const archived = state().archives![0];
    assert.deepEqual(archived, broken);
    const dates = {first:"2026-01-02", last:"2026-01-03"};
    const sent = calls.length;
    await assert.rejects(readArchive(archived, dates, 0, new AbortController().signal), /revision/);
    await assert.rejects(removeArchiveDays(archived, dates), /revision/);
    assert.equal(calls.length, sent);
  });
  await t.test("archive deletion uses its own revision, handles a conflict and leaves the active plan intact",async()=>{
    const archive={id:"e".repeat(32),revision:7,source:"legacy",currency:"RUB",timezone:"UTC",kwh:1,cost:8,unpriced:0,missing:0,tokens:100};
    respond=()=>Response.json({...snapshot(3),archives:[archive]});
    await advance();
    const next={...archive,revision:8};
    respond=path=>path.endsWith("delete")?new Response("",{status:409}):Response.json({...snapshot(3),archives:[next]});
    const dates={first:"2026-01-02",last:"2026-01-03"};
    await assert.rejects(removeArchiveDays(state().archives![0],dates),/revision/);
    assert.equal(state().archives![0].revision,8);
    respond=()=>Response.json(snapshot(3));
    await removeArchiveDays(state().archives![0],dates);
    assert.equal(calls.at(-1)?.path,"/api/energy/archive/"+archive.id+"/delete");
    assert.deepEqual(calls.at(-1)?.body,{from:dates.first,to:dates.last,expected:8});
    assert.equal(state().revision,3);
    assert.equal(state().totals?.Today.tokens,135);
  });
  await t.test("compact polling reuses only a matching configuration and requests activity on demand", async () => {
    const {readUsage} = await import("../src/features/monitor/energy-collector.ts");
    const snap = {...snapshot(31), activity:true, config:"page-one", archives:[]};
    respond = () => Response.json(snap);
    await advance();
    assert.match(calls.at(-1)!.path, /compact=/);
    const previous = state().plan;
    const small = {...snap, plan:undefined, archives:undefined};
    respond = () => Response.json({...small, rate:7});
    await advance();
    assert.match(calls.at(-1)!.path, /compact=page-one/);
    assert.equal(state().plan, previous);
    assert.equal(state().rate, 7);
    assert.ok(state().host);
    respond = () => Response.json({revision:31, today:snap.today, timezone:snap.timezone,
      rows:[{kind:"user",label:"Ada",tokens:70,seconds:1}]});
    const report = await readUsage(state().host!, {period:"all"}, new AbortController().signal);
    assert.equal(report.rows[0].tokens,70);
    assert.match(calls.at(-1)!.path,/usage\?period=all/);
    respond = () => Response.json({...small, session:"other",rate:9});
    await advance();
    assert.ok(state().error);
    assert.equal(state().rate,null);
    respond = () => Response.json(snapshot(3));
    await advance();
    assert.doesNotMatch(calls.at(-1)!.path,/compact=page-one/);
  });
  await t.test("a slow usage read survives changing counts but never a renamed account", async () => {
    const { readUsage } = await import("../src/features/monitor/energy-collector.ts");
    const snap = snapshot(3);
    const host = (label: string, tokens: number) => ({
      rows: [{ kind:"user", label, tokens, seconds:1 }],
    });
    const poll = async (label: string, tokens: number) => {
      respond=()=>Response.json({ ...snap, host:host(label,tokens) });
      await advance();
    };
    await poll("Ada",1);
    for (const label of ["Ada", "Renamed"]) {
      let release!:(r:Response)=>void;
      respond=()=>new Promise<Response>(r=>{release=r;});
      const read=readUsage(state().host!, {period:"today"}, new AbortController().signal);
      await wait();
      await poll(label,2);
      release(Response.json({...host("Ada",1),today:snap.today,timezone:snap.timezone,revision:3}));
      if(label==="Ada") assert.equal((await read).rows[0].tokens,1);
      else await assert.rejects(read,/revision/);
    }
  });
  await t.test("a reply waiting on sensors hides an old group, including an unsettled group", async () => {
    const prior = { ...empty(), tokens: 7, genCost: 0.02, genSeconds: 1, seconds: 1, cost: 0.02 };
    const snap = snapshot(2);
    for (const pending of [false, true]) {
      respond = () => Response.json({
        ...snap, busy: true, waiting: true, history: { ...snap.history, pending },
        totals: { ...snap.totals, Generation: prior, Session: { ...prior, estimated: true } },
      });
      await advance();
      const s = state();
      const generation = report(s.totals!.Generation, "Generation", s.busy, s.history.pending, s.waiting);
      assert.equal(s.waiting, true);
      assert.equal(generation.sum.tokens, 0);
      assert.equal(generation.sum.cost, 0);
      assert.equal(generation.genCost, null);
      assert.equal(generation.tokenPrice, null);
      const session = report(s.totals!.Session, "Session", s.busy, s.history.pending, s.waiting);
      assert.equal(session.sum.estimated, true);
      assert.equal(session.genCost, 0.02);
    }
    respond = () => Response.json({ ...snap, totals: { ...snap.totals, Generation: { ...prior, tokens: 150 } } });
    await advance();
    const s = state();
    assert.equal(s.waiting, false);
    assert.equal(report(s.totals!.Generation, "Generation", s.busy, s.history.pending, s.waiting).sum.tokens, 150);
  });
  await t.test("lost credentials clear private totals before any subsequent retry",async()=>{
    for(const status of [401,403]) {
      respond=()=>new Response("",{status});
      if(status===401) await advance();
      else await assert.rejects(removeDays("0000-01-01","9999-12-31",2));
      assert.equal(state().source,"checking");
      assert.equal(state().session,"");
      assert.equal(state().totals,undefined);
      assert.equal(state().plan.enabled,false);
      assert.deepEqual(state().history,book());
      if (status===403) {
        respond=()=>new Response("",{status:404});
        await advance();
        assert.equal(state().source,"checking");
        assert.equal(samples,0);
      }
      respond=()=>Response.json(snapshot(2));
      await advance();
      assert.equal(state().session,"session-123");
    }
  });
  await t.test("clearing site storage from another tab invalidates an in-flight read",async()=>{
    let reply!:(r:Response)=>void;
    respond=()=>new Promise<Response>(r=>{reply=r;});
    const stale = advance();
    win.dispatchEvent(Object.assign(new Event("storage"),{key:null}));
    reply(Response.json(snapshot(3)));
    await stale;
    assert.equal(state().session,"");
    assert.equal(state().totals,undefined);
    assert.equal(timers.size,0);
  });
});
