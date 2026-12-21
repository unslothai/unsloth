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
  const win = Object.assign(new EventTarget(), {
    setTimeout(fn: () => void) { callbacks.set(++num,fn); return num; },
    clearTimeout(id: number) { callbacks.delete(id); },
  });
  const fixtures = {
    useEffect(fn: () => (() => void) | undefined) { effects.push(fn); },
    async fetchSystemInfo() { return {gpu:{available:true,devices:[{power_draw_w:100}]}}; },
    async getApiMonitor() { return {server_time:now/1000,logging_enabled:true,entries}; },
    async getEnergyMonitor() {
      return {server_time:now/1000,logging_enabled:true,cursor:"epoch."+num,partial:false,entries};
    },
  };
  Object.assign(globalThis, {document:new EventTarget(), window:win, fixtures,
    localStorage: {getItem:(k:string)=>items.get(k)??null,
      setItem:(k:string,v:string)=>items.set(k,v),removeItem:(k:string)=>items.delete(k)}});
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
});
