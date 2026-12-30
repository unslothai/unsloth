// SPDX-License-Identifier: AGPL-3.0-only
// Full settings dialog with isolated data. Run with CHROMIUM set to Edge or Chrome.
import { build } from "vite";
import { createServer } from "node:http";
import {
  mkdtempSync,
  rmSync,
  mkdirSync,
} from "node:fs";
import { resolve, join, extname } from "node:path";
import { tmpdir } from "node:os";
import { promisify } from "node:util";
import { execFile } from "node:child_process";
import assert from "node:assert/strict";
const base = mkdtempSync(join(tmpdir(), "studio-system-"));
const output = process.env.SCREEN_DIR;
if (output) mkdirSync(output, { recursive: true });
// Runs in the same page as the real collector and authenticated fetch wrapper.
const activityTests = String.raw`
  const diagnosticCapture=location.search.includes("diagnostics");
  const gapCalls=[];
  let gapHold=false, releaseGap, gapFault, estimatedReply=false, interpolated=false, dailyMissing=36, dailySeconds=3600, paused=false;
  const measured=(kwh,cost,missing=0)=>({...empty(),meter:"gpu/0/100",seconds:3600,kwh,cost,missing});
  const healthSnapshot=()=>capture&&!diagnosticCapture?{}:{
    health:{
      savedAt:Date.parse(today+"T10:27:30Z"), delayed:true,
      yesterday:new Date(Date.parse(today)-86400000).toISOString().slice(0,10),
      previousMonth:"2026-02",dayBefore:{...measured(1.16,4.64),estimated:true},monthBefore:measured(24,96)
    }
  };
  function gapResponse(url,init) {
    const query=Object.fromEntries(url.searchParams);
    gapCalls.push({query,signal:init.signal});
    if(typeof gapFault==="number")return new Response("",{status:gapFault});
    const rows=["cpu","gpu","both","pause","clock","recovery"].map((reason,i)=>{
      const start=Date.parse(query.day+"T05:10:00Z")+i*1720000;
      return {start,end:start+(i+1)*1000,seconds:i+1,reason};
    });
    const data={day:query.day,timezone:"Europe/Moscow",revision,missing:dailyMissing,
      measured:3600,estimated:interpolated,truncated:!capture,rows,...gapFault};
    if(!gapFault){
      const seconds=3600+dailyMissing;
      const start=Date.parse(query.day+"T06:00:00Z");
      Object.assign(data,{
        estimated:true,
        quality:{measured:3594,interpolated:6,missing:dailyMissing,
          cpu:{measured:3600.75,interpolated:1.25,missing:seconds-3602},
          gpu:{measured:3596.25,interpolated:4.75,missing:seconds-3601}},
        interpolations:[
          {start,end:start+1250,source:"cpu",reason:"cadence",seconds:1.25},
          {start:start+13500000,end:start+13504750,source:"gpu",reason:"fallback",seconds:4.75}],
        interpolationTruncated:!capture,
      });
    }
    if(gapHold)return new Promise(resolve=>{releaseGap=()=>resolve(Response.json(data))});
    return Response.json(data);
  }
  async function checkHealth(){
    const area=container.querySelector(".energy-health");
    const [compare,gaps]=area.querySelectorAll("details");
    const find=selector=>gaps.querySelector(selector);
    const check=(ok,name)=>{if(!ok)throw Error(name)};
    const frame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
    const until=async(test,name)=>{
      for(let i=0;i<80;i++){if(test())return;await frame()}
      throw Error(name);
    };
    const tick=()=>document.dispatchEvent(new Event("visibilitychange"));
    const msg=name=>translate("electricity."+name,{},getLocale());
    const date=async value=>{
      const input=find("input");
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(input,value);
      input.dispatchEvent(new Event("input",{bubbles:true}));
      await frame();
    };
    check(area.innerText.includes("13:27:30")&&area.innerText.includes(msg("lastSaved"))&&
      area.querySelector("[role=alert]")?.innerText===msg("saveDelayed"),"last save or delay");
    check(!gapCalls.length,"eager gap query");
    estimatedReply=true;tick();
    const cardText=()=>container.innerText.replaceAll(",",".");
    await until(()=>cardText().includes("≈ 0.20 $"),"interpolated price per thousand");
    check(cardText().split("≈ 0.03 $").length===3&&cardText().includes(msg("estimated"))&&
      !cardText().includes("≈ 0.40 $"),"estimated generation, not hourly price");
    if(!diagnosticCapture){
      const period=container.querySelector("select");
      period.value="Today";
      period.dispatchEvent(new Event("change",{bubbles:true}));
      await until(()=>cardText().includes("≈ 0.20 $")&&cardText().includes("2.32 $"),"period retains estimate for generation");
      check(!cardText().includes("≈ 2.32 $"),"estimated generation need not imply estimated daily energy");
      paused=true;revision++;tick();
      await until(()=>cardText().includes(msg("paused")),"paused history");
      check(period.isConnected&&cardText().includes("2.32 $")&&!cardText().includes("100.0 W"),"pause keeps dates and hides live power");
      paused=false;revision=1;
      period.value="Generation";
      period.dispatchEvent(new Event("change",{bubbles:true}));
      estimatedReply=false;tick();
      await until(()=>!cardText().includes("≈ 0.20 $")&&cardText().includes("100.0 W"),"subsequent measured generation");
    }
    compare.querySelector("summary").click();
    find("summary").click();
    if(diagnosticCapture) {
      await until(()=>find("input"),"diagnostic date");
      await date("2026-01-30");
    }
    await until(()=>compare.querySelectorAll("table").length===2&&find("tbody"),"health panels");
    const tableFor=key=>[...gaps.querySelectorAll("table")].find(el=>el.getAttribute("aria-label")===msg(key));
    const details=tableFor("missing").querySelector("tbody");
    const coverage=tableFor("quality");
    const events=tableFor("interpolationLog");
    const ratio=n=>new Intl.NumberFormat(language,{style:"percent",maximumFractionDigits:2}).format(n);
    const cells=[...coverage.querySelectorAll("tbody td")].map(el=>el.innerText);
    check(cells.length===9&&cells[0]===ratio(3594/3636)&&cells[4]===ratio(1.25/3636)&&cells[8]===ratio(35/3636),
      "separate meter, CPU and GPU denominators");
    check(events.innerText.includes(msg("interpolationCadence"))&&events.innerText.includes(msg("interpolationFallback"))&&
      events.innerText.includes("09:00:00")&&!details.innerText.includes("09:00:00"),"interpolation log separate from missing time");
    if(diagnosticCapture) {
      container.querySelector(".energy-usage summary").click();
      await document.fonts.ready;
      await frame();await frame();
      return;
    }
    check(compare.innerText.includes("2026-02-28")&&compare.innerText.includes("2026-02")&&
      compare.innerText.includes("50")&&!compare.innerText.includes("2.32"),"calendar periods or invalid price");
    const priceCells=compare.querySelectorAll("table")[0].querySelectorAll("tbody tr");
    const visiblePrice=row=>row.lastElementChild.innerText.replaceAll(",",".");
    check(priceCells.length===2&&visiblePrice(priceCells[1])==="≈ 4.64 $"&&
      priceCells[1].innerText.includes(msg("estimated"))&&!priceCells[1].innerText.includes(msg("missing")),
      "interpolated price and no percent change");
    check(visiblePrice(priceCells[0])==="—"&&priceCells[0].innerText.includes(msg("missing")),
      "unmeasured intervals cannot be priced as interpolation");
    check(gapCalls.length===1&&gapCalls[0].query.day===today&&gapCalls[0].query.expected==="1"&&
      find("input").value===today&&details.innerText.includes("08:10:00")&&
      details.innerText.includes(msg("gapClock"))&&details.innerText.includes("CPU + GPU")&&
      gaps.innerText.includes(msg("gapUnknown")),"meter date, source or missing details");
    check(gaps.innerText.split(msg("gapTruncated")).length===3,"truncation reported separately");
    for(const width of [320,390,540,768,1024,1366]) {
      container.style.width=width+"px";
      await frame();
      if(width>=768)check(Math.abs(details.getBoundingClientRect().top-
        events.querySelector("tbody").getBoundingClientRect().top)<1,"aligned event tables");
      check([area,...area.querySelectorAll("input,button,table,summary")].every(el=>
        el.scrollWidth<=el.clientWidth+1&&el.getBoundingClientRect().right<=width+1),"health overflow "+width);
    }
    find("input").focus();
    check(document.activeElement===find("input"),"date keyboard focus");
    tick();await frame();await frame();
    check(gapCalls.length===1,"poll triggered gap query");
    dailyMissing=41;tick();
    await until(()=>gapCalls.length===2&&gaps.innerText.includes("41"),"today missing refresh");
    await date("");
    check(!find("table")&&!!find("[role=alert]")&&gapCalls.length===2,"empty date");
    await date("2026-03-04");
    check(!find("table")&&gapCalls.length===2,"future date");
    gapHold=true;
    await date("2026-02-27");
    await until(()=>gapCalls.length===3&&find("output"),"missing loading");
    gapHold=false;gapFault={rows:[],measured:0,missing:0,truncated:false};
    await date("2026-02-28");
    await until(()=>gaps.innerText.includes(msg("noReadings")),"day without readings");
    check(gapCalls[2].signal.aborted,"late date change");
    releaseGap();await frame();await frame();
    check(!find("table"),"late gap data");
    gapFault.measured=123;
    await date("2026-02-26");
    await until(()=>gaps.innerText.includes(msg("gapEmpty")),"measured day with no gaps");
    check(gaps.innerText.includes(msg("qualityUnknown"))&&!tableFor("quality"),"legacy day without invented coverage");
    gapFault=503;
    find("button").click();
    await until(()=>find("[role=alert] button"),"gap error");
    gapFault=undefined;
    find("[role=alert] button").click();
    await until(()=>find("table"),"gap retry");
    gapHold=true;dailyMissing++;tick();
    await until(()=>gapCalls.length===8,"gap cancellation setup");
    dailyMissing++;tick();
    await until(()=>usePower.getState().totals.Today.missing===dailyMissing,"slow poll");
    await frame();await frame();
    check(gapCalls.length===8&&!gapCalls.at(-1).signal.aborted,"slow query starved");
    const releaseSlow=releaseGap;
    releaseSlow();
    await until(()=>gapCalls.length===9,"coalesced refresh");
    find("summary").click();
    await until(()=>gapCalls.at(-1).signal.aborted,"closed gap panel");
    releaseGap();gapHold=false;
    dailySeconds=dailyMissing=0;gapFault={measured:0,missing:0,rows:[],truncated:false};tick();
    await until(()=>usePower.getState().totals.Today.seconds===0,"meter reset");
    find("summary").click();
    await until(()=>gaps.innerText.includes(msg("noReadings")),"today empty");
    dailySeconds=gapFault.measured=3;tick();
    await until(()=>gaps.innerText.includes(msg("gapEmpty")),"first reading");
    const afterFirst=gapCalls.length;
    dailySeconds=6;tick();
    await until(()=>usePower.getState().totals.Today.seconds===6,"second reading");
    await frame();await frame();
    check(gapCalls.length===afterFirst,"refresh after ordinary reading");
    interpolated=gapFault.estimated=true;tick();
    await until(()=>gaps.innerText.includes(msg("estimated")),"interpolation after a complete reading");
    check(gapCalls.length===afterFirst+1&&gaps.innerText.includes(msg("gapEmpty"))&&
      !find("tbody")&&visiblePrice(priceCells[0])==="≈ 2.32 $","interpolation is not a missing interval");
    const newer={measured:24,interpolated:1,missing:0};
    dailySeconds=gapFault.measured=30;
    gapFault.quality={...newer,partial:true,cpu:null,gpu:newer};
    gapFault.interpolations=[];gapFault.interpolationTruncated=true;tick();
    await until(()=>gaps.innerText.includes(msg("qualityPartial")),"coverage refresh after 30 seconds");
    check(gaps.innerText.includes(msg("interpolationLog"))&&gaps.innerText.includes(msg("gapTruncated"))&&
      !tableFor("interpolationLog"),"interpolation detail unavailable after recovery");
    const updated=[...tableFor("quality").querySelectorAll("tbody td")].map(el=>el.innerText);
    check(updated[0]===ratio(24/25)&&updated[1]==="—"&&updated[5]===ratio(1/25),"partial day uses only available intervals");
    find("summary").click();
    compare.querySelector("summary").click();
    container.style.width="320px";
    await frame();
  }
  const usageCalls=[];
  let hold=false, releaseUsage, fault, revision=1;
  let today=diagnosticCapture?"2026-03-15":"2026-03-01", mark=0;
  const retired=()=>translate("electricity.retired",{},getLocale());
  function usageResponse(url,init) {
    const query=Object.fromEntries(url.searchParams);
    usageCalls.push({query,signal:init.signal});
    if(typeof fault==="number") {
      const status=fault;
      fault=undefined;
      if(status===409)revision++;
      return new Response("",{status});
    }
    const rows=query.period==="custom"?[
      {label:capture?"alex":"=SUM(1,2)",kind:"user",tokens:234,seconds:6.25},
      {label:"mira",kind:"user",tokens:1078,seconds:32.75},
      {label:"never-display",kind:"retired",tokens:31,seconds:0.125},
    ]:[{label:query.period,kind:"user",tokens:123+mark,seconds:4.125}];
    const data={today,timezone:"Europe/Moscow",revision,rows,incomplete:!capture,...fault};
    if(hold)return new Promise(resolve=>{releaseUsage=()=>resolve(Response.json(data));});
    return Response.json(data);
  }
  async function checkActivity() {
    const panel=container.querySelector(".energy-usage");
    const find=selector=>panel.querySelector(selector);
    const check=(ok,name)=>{if(!ok)throw Error(name)};
    const frame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
    const until=async(test,name)=>{
      for(let i=0;i<80;i++){if(test())return;await frame()}
      throw Error(name);
    };
    const change=async(el,value)=>{
      const proto=el instanceof HTMLSelectElement?HTMLSelectElement.prototype:HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto,"value").set.call(el,value);
      el.dispatchEvent(new Event("input",{bubbles:true}));
      el.dispatchEvent(new Event("change",{bubbles:true}));
      await frame();
    };
    const select=value=>change(find("select"),value);
    const csv=()=>[...panel.querySelectorAll("button")].find(b=>b.textContent.includes("CSV"));
    const has=name=>find("tbody")?.innerText.includes(name);
    const tick=()=>document.dispatchEvent(new Event("visibilitychange"));
    check(!usageCalls.length && find("select").value==="all" && csv(),"unexpected initial fetch");
    check(panel.innerText.includes("Europe/Moscow"),"meter zone");
    if(!capture) {
      // Advance the periodic revalidation independently of the live power poll.
      const interval=window.setInterval.bind(window);
      let revalidate;
      window.setInterval=(callback,ms,...args)=>{
        if(ms===30000)revalidate=callback;
        return interval(callback,ms,...args);
      };
      hold=true;
      await select("today");
      await until(()=>usageCalls.length===1,"today request");
      check(!csv()&&!find("table")&&!!find("output"),"stale rows during load");
      hold=false;
      await select("month");
      await until(()=>has("month"),"month rows");
      check(usageCalls[0].signal.aborted,"late request cancellation");
      releaseUsage();
      tick();
      await frame(); await frame();
      check(has("month")&&!has("today")&&usageCalls.length===2,"late response or repeated read");
      check(usageCalls.every(({query},i)=>query.period===(i?"month":"today")&&
        query.expected==="1"&&Object.keys(query).length===2),"bound presets");
      mark=1;tick();
      await until(()=>has("124"),"refresh activity");
      check(usageCalls.length===3,"activity refresh count");
      today="2026-03-02";tick();
      await until(()=>usageCalls.length===4&&has("month"),"meter midnight");
      revision=2;tick();
      await until(()=>usageCalls.at(-1)?.query.expected==="2"&&has("month"),"revision change");
      check(find("output")&&csv(),"incomplete known rows");
      const n=usageCalls.length;
      hold=true;fault={incomplete:false};
      revalidate();revalidate();
      await frame();
      check(usageCalls.length===n+1&&has("month")&&csv().disabled,"duplicate refresh or flicker");
      releaseUsage();hold=false;
      await until(()=>has("month")&&!find("output")&&!csv().disabled,"coverage change without new totals");
      Object.defineProperty(document,"hidden",{configurable:true,value:true});
      tick();revalidate();
      await frame();
      check(usageCalls.length===n+1,"read in hidden tab");
      delete document.hidden;fault=undefined;
      tick();
      await until(()=>usageCalls.length===n+2&&find("output"),"visible tab did not revalidate");
      hold=true;mark=2;tick();
      await until(()=>usageCalls.length===n+3,"start a slow request");
      const slow=usageCalls.at(-1);
      mark=3;tick();
      await until(()=>usePower.getState().host.rows[0].tokens===738,"newer totals");
      await frame();
      check(!slow.signal.aborted&&usageCalls.length===n+3,"ordinary totals cancelled a slow read");
      releaseUsage();
      await until(()=>has("125")&&usageCalls.length===n+4,"show completed read while refreshing");
      check(!csv().disabled,"completed rows must remain exportable during a slow refresh");
      hold=false;releaseUsage();
      await until(()=>has("126")&&!csv().disabled,"latest totals after coalescing");
      window.setInterval=interval;
      fault=503;
      await select("today");
      await until(()=>find("[role=alert] button"),"server error");
      check(!csv()&&!find("table"),"stale export on failure");
      for (fault of [{revision:1},{timezone:"UTC"},{today:"2026-03-01"},{rows:[{label:"hidden"}]}]) {
        const calls=usageCalls.length;
        hold=true;
        find("[role=alert] button").click();
        await until(()=>usageCalls.length>calls&&find("output"),"retry loading");
        hold=false;releaseUsage();
        await until(()=>find("[role=alert] button"),"bad usage accepted");
        check(!csv()&&!find("table"),"invalid response exported");
      }
      fault=409;
      find("[role=alert] button").click();
      await until(()=>has("today")&&usageCalls.at(-1)?.query.expected==="3","retry after revision conflict");
      await select("all");
      await until(()=>has("example_really_long_account_name"),"restore all");
    }
    await select("custom");
    const [first,last]=panel.querySelectorAll("input[type=date]");
    check(first.value===today&&last.value===first.value,"browser clock used");
    if(!capture) {
      find("button").click();
      await until(()=>has("mira")&&csv(),"default custom dates");
      const calls=usageCalls.length;
      today="2026-03-03";tick();
      await until(()=>usageCalls.length>calls&&has("mira")&&csv(),"custom midnight refresh");
      const fixed=usageCalls.at(-1).query;
      check(first.value===fixed.first&&last.value===fixed.last&&fixed.first==="2026-03-02"&&
        fixed.last===fixed.first,"applied dates drifted at midnight");
      await change(last,"2026-03-01");
      await change(first,"2026-03-02");
      check(find("[role=alert]")&&find("button").disabled,"reversed range");
      await change(first,"");
      check(find("button").disabled,"empty date");
    }
    const before=usageCalls.length;
    await change(first,"2026-02-27");
    check(!find("table")&&!csv()&&usageCalls.length===before,"draft fetch");
    find("button").click();
    await until(()=>has("mira")&&csv(),"custom results");
    const {query}=usageCalls.at(-1);
    check(query.period==="custom"&&query.first==="2026-02-27"&&query.last==="2026-03-01"&&
      query.expected===String(revision)&&usageCalls.length===before+1,"inclusive query");
    check(!panel.innerText.includes("never-display")&&panel.innerText.includes(retired())&&
      container.querySelector("select").value==="Generation","private fields or shared period");
    await document.fonts.ready;
    if(capture)return;
    for(const width of [320,390,540,768,1024,1366]) {
      container.style.width=width+"px";
      await frame();
      check([panel,...panel.querySelectorAll("input,button,select,table")].every(el=>
        el.scrollWidth<=el.clientWidth+1&&el.getBoundingClientRect().right<=width+1),"usage overflow "+width);
    }
    let file,filename;
    const createUrl=URL.createObjectURL;
    URL.createObjectURL=blob=>{file=blob;return createUrl.call(URL,blob)};
    document.addEventListener("click",event=>{
      if(event.target instanceof HTMLAnchorElement){
        event.preventDefault();
        filename=event.target.download;
      }
    },true);
    csv().focus();
    check(document.activeElement===csv(),"export keyboard focus");
    csv().click();
    await until(()=>file&&filename,"download");
    check(filename==="unsloth-activity-2026-02-27-2026-03-01.csv"&&
      (await file.text())==='username,output_tokens,active_seconds\r\n"\'=SUM(1,2)",234,6.25\r\n"mira",1078,32.75\r\n"'+
      retired()+'",31,0.125\r\n'&&usageCalls.length===before+1,"filtered download");
    await change(first,"2026-03-01");
    check(!csv()&&!find("table"),"edited dates leave stale export");
    hold=true;
    find("button").click();
    await until(()=>usageCalls.length===before+2,"single day request");
    find("summary").click();
    await until(()=>usageCalls.at(-1).signal.aborted,"collapse cancellation");
    releaseUsage();tick();
    await frame();await frame();
    check(!find("table")&&usageCalls.length===before+2,"read while collapsed");
    find("summary").click();
    await until(()=>usageCalls.length===before+3,"reopen period");
    localStorage.removeItem("unsloth_auth_token");
    window.dispatchEvent(new Event("unsloth:auth-session-cleared"));
    await until(()=>usageCalls.at(-1).signal.aborted,"logout cancellation");
    releaseUsage();
    await frame();await frame();
    check(!container.querySelector(".energy-usage")&&!usePower.getState().host,"logout leak");
  }
`;
// Headless Edge exposes a fine pointer. Substitute only the form's coarse
// pointer media condition. The viewport and all container sizes remain real.
// Render the owner-visible tab with a local display identity and no remote backend.
const entry = `
import React from "react";
import {createRoot} from "react-dom/client";
import {createRouter,createRootRoute,createMemoryHistory,RouterProvider} from "@tanstack/react-router";
import {TooltipProvider} from "./src/components/ui/tooltip";
import {SettingsDialog} from "./src/features/settings/settings-dialog";
import {useSettingsDialogStore} from "./src/features/settings/stores/settings-dialog-store";
import {usePower,EnergyCollector,changePlan} from "./src/features/monitor/energy-collector";
import {EnergyCard} from "./src/features/monitor/electricity-ui";
import {ElectricitySettings} from "./src/features/monitor/electricity-settings";
import {getLocale,setLocale,translate} from "./src/i18n";
import {initial,preset,addZone,empty,book} from "./src/features/monitor/electricity";
import "./src/index.css";
const member=location.search.includes("member");
localStorage.setItem("unsloth_auth_token","fixture."+btoa(JSON.stringify({
  role:member?"member":"owner",sub:"fixture"
}))+".fixture");
if(location.search.includes("server")) {
  const language=location.search.includes("ru")?"ru":"en";
  const capture=location.search.includes("capture");
  const compact=location.search.includes("compact");
  ${activityTests}
  let sampled=false, waiting=true, stage=0;
  const stats={...empty(),seconds:3600,kwh:1,gpu:1,cost:12.34,estimated:true};
  window.fetch=async (input,init)=>{
    const url=new URL(input.url??input,location.href);
    if(url.pathname==="/api/energy/gaps"&&!member)return gapResponse(url,init);
    if(url.pathname==="/api/energy/usage"&&!member)return usageResponse(url,init);
    if(url.pathname !== "/api/energy") {sampled=true;return new Response("",{status:500});}
    const latest=waiting?stats:{...empty(),tokens:150,pricedTokens:150,seconds:270,kwh:0.0075,gpu:0.0075,cost:0.03,genCost:0.03,genSeconds:270,estimated:estimatedReply};
    return Response.json({
      initialized:true,canImport:false,revision,session:"test",history:{...book(),pending:waiting},
      plan:{...initial,enabled:!paused,currency:"USD",rates:["1"]},
      ownerOnly:member,damagedPlan:member&&location.search.includes("corrupt"),
      activity:compact,
      host:compact?undefined:{rows:[
        {label:capture?"alex":"example_really_long_account_name",kind:"user",tokens:735+mark,seconds:18.25},
        {label:"mira",kind:"user",tokens:1208,seconds:36.5},
        {label:"",kind:"retired",tokens:64,seconds:0.125}]},
      ...healthSnapshot(),
      totals:{Session:stats,Today:{...measured(0.58,2.32,diagnosticCapture?0:dailyMissing),seconds:dailySeconds,estimated:interpolated,
        ...(estimatedReply?{genEstimated:1,genCost:0.03,genSeconds:270,tokens:150,pricedTokens:150}:{})},Month:measured(12,48),"All time":stats,Generation:latest},
      busy:waiting,waiting,error:false,sample:{cpu:null,gpu:100,t:1000},
      rate:4,timezone:"Europe/Moscow",today,
    });
  };
  const container=document.querySelector("#root");
  container.className="@container/monitor p-3";
  container.style.width=diagnosticCapture?new URLSearchParams(location.search).get("width")+"px":capture?"100%":"320px";
  if(capture)document.body.className="@container/page";
  Promise.resolve(setLocale(language)).then(()=>
    createRoot(container).render(<><EnergyCollector/><EnergyCard/>{member&&<ElectricitySettings/>}</>)
  );
  let tries=0;
  const timer=setInterval(async()=>{
    // Deliberately divergent client clock, price and empty local history.
    const text=document.querySelector("#root").innerText.replaceAll(",",".");
    const warning=text.includes(translate("electricity.estimated",{},getLocale()));
    const sensing=text.includes(translate("electricity.waiting",{},getLocale()));
    if(member&&text.includes(translate("electricity.ownerOnly",{},getLocale()))&&text.includes("12.34 $")) {
      const deletes=container.querySelectorAll(".energy-delete button");
      document.title=container.querySelector(".energy-form")&&
        deletes.length===2&&[...deletes].every(b=>!b.disabled)&&
        !container.querySelector("input[type=checkbox],.energy-meter,section details")&&
        !text.includes("example_really_long_account_name")&&!text.includes("100.0 W")&&!sampled
        ?"member":"failed";
      clearInterval(timer);
      navigator.sendBeacon("/settled");
      return;
    }
    if(!stage&&warning&&text.includes("100.0 W")&&text.includes("≈ 12.34 $")&&text.includes("0.40 $")) {
      // The session keeps its estimate while a newer reply waits behind a pending group.
      const period=document.querySelector("select");
      period.value="Generation";
      period.dispatchEvent(new Event("change",{bubbles:true}));
      stage=1;
      return;
    }
    if(stage===1&&sensing&&!warning&&!text.includes("12.34 $")) {
      waiting=false;
      document.dispatchEvent(new Event("visibilitychange"));
      stage=2;
      return;
    }
    if(stage===2&&!sensing&&!warning&&text.includes("0.03 $")&&text.includes("150")&&!sampled) {
      if(compact && usageCalls.length)throw Error("prefetched user list");
      container.querySelector(".energy-usage summary")?.click();
      stage=3;
      return;
    }
    if(compact && stage===3 && text.includes("123") && container.querySelector(".energy-usage table")) {
      clearInterval(timer);
      const panel=container.querySelector(".energy-usage");
      const passed=usageCalls.length===1 && usageCalls[0].query.period==="all";
      panel.querySelector("summary").click();
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      document.dispatchEvent(new Event("visibilitychange"));
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      document.title=passed && !panel.querySelector("table") && usageCalls.length===1?"compact":"failed";
      navigator.sendBeacon("/settled");
      return;
    }
    if(stage===3&&text.includes(capture?"alex":"example_really_long_account_name")&&
       text.includes(translate("electricity.retired",{},getLocale()))&&!sampled) {
      const table=container.querySelector(".energy-usage table");
      const cells=[...table.querySelectorAll("tbody td")].map(x=>x.innerText);
      const seconds=new Intl.NumberFormat(language,{style:"unit",unit:"second"});
      const usage=table.querySelectorAll("thead th").length===3&&
        table.innerText.includes(translate("electricity.tokens",{},getLocale()))&&
        table.innerText.includes(translate("electricity.activeTime",{},getLocale()))&&
        cells.length===6&&cells[0]==="735"&&cells[1]===seconds.format(18.25)&&
        cells[4]==="64"&&cells[5]===seconds.format(0.125)&&
        !/[$€₽]|Wh/.test(table.innerText)&&table.parentElement.scrollWidth<=table.parentElement.clientWidth+1;
      const price=[...container.querySelectorAll("strong")].find(el=>
        el.innerText.replaceAll(",",".")==="0.20 $");
      const range=document.createRange();
      if(price)range.selectNodeContents(price);
      document.title=getLocale()===language&&usage&&price&&range.getClientRects().length===1&&
        container.scrollWidth<=container.clientWidth+1?"testing":"layout";
      clearInterval(timer);
      if(document.title==="testing") {
        try {
          if(!capture||diagnosticCapture)await checkHealth();
          if(!diagnosticCapture)await checkActivity();
          document.title="server";
        } catch(e) {document.title=e.message}
      }
    } else if(++tries<60)return;
    else document.title="failed";
    clearInterval(timer);
    navigator.sendBeacon("/settled");
  },50);
} else if(location.search.includes("sampler")) {
  const view=createRoot(document.querySelector("#root"));
  usePower.subscribe(s=>{
    if (s.error || (s.tracking && s.sample?.gpu === 75)) {
      document.title=s.error?"failed":"sampling";
      navigator.sendBeacon("/settled");
    }
  });
  changePlan({...initial,enabled:true},0).then(()=>view.render(<EnergyCollector/>));
} else {
const plan=addZone({...initial,enabled:true,rates:["8.50","9.25","11.00"],slots:preset(3)});
const init=location.search.includes("edit")?changePlan(plan,0):Promise.resolve(usePower.setState({
  source:"server",timezone:"America/Argentina/ComodRivadavia",plan,
  archives:[{id:"b".repeat(32),revision:1,source:"legacy",currency:"EUR",timezone:"America/Argentina/ComodRivadavia",first:"2025-01-03",last:"2026-01-03",cost:6.16,kwh:0.7,tokens:19,missing:4,unpriced:0.03,estimated:true}],
}));
init.then(()=>{
useSettingsDialogStore.getState().openDialog("resources");
const route=createRootRoute({component:()=> <TooltipProvider><SettingsDialog/></TooltipProvider>});
const router=createRouter({routeTree:route,history:createMemoryHistory({initialEntries:["/"]})});
createRoot(document.querySelector("#root")).render(<RouterProvider router={router}/>);
});
}
`;
const page = `<!doctype html><html class="dark"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">CSS<style>*{animation:none!important;transition:none!important}</style><body><div id="root"></div><script>
// Include a real lock and a usable first sensor value. An absent sensor
// intentionally stays in warmup longer than the fixture timeout.
const archiveReads=[];
window.fetch=async input=>{
 const path=new URL(input.url??input,location.href).pathname;
 if(path==="/api/energy")return new Response("",{status:404});
 if(path==="/api/auth/account")return Response.json({account_id:"fixture",role:"owner",via_api_key:false});
 if(path==="/api/energy/archive/"+"b".repeat(32)){
   const params=new URL(input.url??input,location.href).searchParams;
   const summary=params.get("detail")==="false";
   const day={day:"2026-01-03",kwh:0.7,cpu:0.2,gpu:0.5,cost:6.16,tokens:19,missing:4,unpriced:0.03,estimated:true};
   archiveReads.push(summary?"summary":params.get("first")+":"+params.get("last"));
   if(!summary){
     day.incomplete=true;
     day.rows=[{kind:"user",label:window.archiveName||"history_test_user",tokens:161,seconds:5.25}];
   }
   return Response.json({revision:1,count:1,days:[day]});
 }
 if(location.search.includes("sampler")){
   if(path==="/api/system")return Response.json({gpu:{available:true,devices:[{power_draw_w:75}]}});
   if(path==="/api/inference/monitor/energy")return Response.json({
     server_time:Date.now()/1000, logging_enabled:true, entries:[],cursor:"test.0"});
 }
 return new Response("{}",{status:503});
};
window.onerror=(msg)=>parent.postMessage({error:String(msg)},location.origin);
window.onunhandledrejection=e=>parent.postMessage({error:String(e.reason)},location.origin);
let n=0;
const poll=/sampler|server/.test(location.search)?null:setInterval(()=>{
 const form=document.querySelector(".energy-form"),scroll=document.querySelector("[data-settings-main-scroll]");
 if(!form||!scroll){if(++n>80){clearInterval(poll);parent.postMessage({error:document.body.innerText.slice(0,200)||"no dialog"},location.origin)}return}
 clearInterval(poll);
 // Let the mounted tab finish its layout effect and font-dependent scroll.
 // A fixed delay under Chromium virtual time can elapse before the first paint.
 requestAnimationFrame(async()=>{
 await document.fonts.ready;
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
 if(location.search.includes("edit")) {
   const frame=()=>new Promise(r=>requestAnimationFrame(r));
   const click=async button=>{button.click();await frame()};
   const zones=()=>form.querySelectorAll("button[aria-pressed]")[1];
   const change=async (field,value)=>{
     Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,"value").set.call(field,value);
     field.dispatchEvent(new Event("input",{bubbles:true}));
     await frame();
   };
   try {
     await click(form.querySelectorAll(".energy-presets button")[2]);
     await click(zones());
     const fields=form.querySelectorAll("textarea");
     for(const field of fields) await change(field,field.value.replaceAll("07:00","08:00"));
     const save=form.querySelector(":scope > button");
     await click(save);
     const saved=()=>JSON.parse(localStorage.getItem("studio.electricity.id%3Afixture.v2"))?.plan.slots[1].start;
     for(let i=0;i<60 && saved()!=="08:00";i++) await frame();
     if(saved()!=="08:00") throw Error("schedule did not save");
     await change(fields[0],"");
     await click(zones().nextElementSibling);
     const start=form.querySelectorAll(".energy-row input")[1].value;
     await click(zones());
     await click(form.querySelectorAll(".energy-presets button")[3]);
     await click(zones().nextElementSibling);
     const result={start,rates:form.querySelectorAll(".energy-rate input").length,disabled:save.disabled};
     const times=()=>form.querySelectorAll(".energy-row input");
     const time=times()[1];
     time.focus();
     Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(time,"0830");
     time.dispatchEvent(new Event("input",{bubbles:true}));
     await frame();
     if(times()[1]!==time||time.value!=="08:30"||document.activeElement!==time)throw Error("time mask lost focus");
     await click(form.querySelector(".energy-row button"));
     if(times()[2]!==time)throw Error("split lost the following time field");
     const row=time.closest(".energy-row");
     const zone=row.querySelector("select");
     zone.value="2";
     zone.dispatchEvent(new Event("change",{bubbles:true}));
     await frame();
     if(zone.value!=="2"||times()[2]!==time)throw Error("changed the wrong slot");
     await click(form.querySelectorAll(".energy-row")[1].querySelector("button:last-child"));
     if(times()[1]!==time||zone.value!=="2"||!form.querySelector(".energy-row").innerText.includes("08:30"))
       throw Error("stale interval after removal");
     const second=form.querySelectorAll(".energy-rate input")[1];
     await click(form.querySelector(".energy-rate").nextElementSibling);
     if(form.querySelector(".energy-rate input")!==second)throw Error("delete replaced the following price field");
     parent.postMessage(result,location.origin);
   } catch (error) {parent.postMessage({error:String(error)},location.origin)}
   return;
 }
 const archive=form.querySelector(".energy-archives");
 const frame=()=>new Promise(r=>requestAnimationFrame(r));
 archive.open=true;
 for(let i=0;i<60&&!archive.querySelector("button");i++)await frame();
 archive.querySelector("button").click();
 for(let i=0;i<60&&!archive.querySelector("time");i++)await frame();
 if(archiveReads.join()!=="summary")throw Error("archive prefetched account details");
 // Restrict the click to the nested day. A plain "details summary" also
 // matches the summary of the outer archive disclosure itself.
 const dayActivity=archive.querySelector(":scope > div details");
 dayActivity?.querySelector("summary")?.click();
 for(let i=0;i<60&&!archive.innerText.includes("history_test_user");i++)await frame();
 if(archiveReads.join()!=="summary,2026-01-03:2026-01-03")throw Error("wrong activity date range");
 const activity=dayActivity?.querySelector("table");
 if(!activity?.innerText.includes("history_test_user")||!activity.innerText.includes("161")||
    !activity.innerText.replaceAll(",",".").includes("5.25")||/EUR|Wh/.test(activity.innerText)||
    !dayActivity.querySelector("output")||dayActivity.querySelector("button,input,select")||
    archive.querySelector("time")?.textContent!=="2026-01-03"||archive.scrollWidth>archive.clientWidth+1)
   throw Error("archive display or overflow");
 if(archive.innerText.split("≈").length!==3)throw Error("archive lost estimated price marker");
 if(!location.search.includes("archive")){
   window.archiveName="updated_test_user";
   Object.defineProperty(document,"hidden",{configurable:true,value:true});
   document.dispatchEvent(new Event("visibilitychange"));
   delete document.hidden;
   document.dispatchEvent(new Event("visibilitychange"));
   for(let i=0;i<60&&!archive.innerText.includes(window.archiveName);i++)await frame();
   if(archive.innerText.includes("history_test_user")||!archive.innerText.includes(window.archiveName))
     throw Error("archive retained an old label after tab activation");
   dayActivity.open=false;
   for(let i=0;i<60&&dayActivity.querySelector("table");i++)await frame();
   if(dayActivity.querySelector("table"))throw Error("closed day retained user details");
   let file;
   const createUrl=URL.createObjectURL;
   const preventDownload=event=>{if(event.target instanceof HTMLAnchorElement)event.preventDefault()};
   document.addEventListener("click",preventDownload,true);
   URL.createObjectURL=blob=>{file=blob;return createUrl.call(URL,blob)};
   const before=archiveReads.length;
   try {
     [...archive.querySelectorAll("button")].find(b=>b.textContent.includes("CSV")).click();
     for(let i=0;i<60&&!file;i++)await frame();
     const csv=await file?.text();
     if(archiveReads.slice(before).join()!=="summary"||
        !csv?.includes("2026-01-03,EUR,6.16,0.7,0.2,0.5,0.03,4,19,true")||csv.includes("test_user"))
       throw Error("archive CSV unexpectedly fetched activity or lost totals");
   } finally {
     URL.createObjectURL=createUrl;
     document.removeEventListener("click",preventDownload,true);
   }
 }
 const rows=[...form.querySelectorAll(".energy-row")], rect=x=>x.getBoundingClientRect();
 const box=rect(form),pane=rect(scroll),dialog=rect(document.querySelector('[role=dialog]'));
 const cuts=[...form.querySelectorAll('input,button,select,.energy-grid')].filter(x=>x.offsetWidth&&(x.scrollWidth>x.clientWidth+1||x.scrollHeight>x.clientHeight+1)).map(x=>x.outerHTML.slice(0,80));
 const button=document.querySelector('[data-testid="settings-tab-resources"]'),rail=rect(button.closest("nav")),tab=rect(button);
 // Older Desktop builds placed the close control inside main. The newer two-panel
 // layout moves it next to main, with a back control above the scroll area.
 const modern=scroll.closest("[data-energy-settings]").querySelector(":scope > button");
 const close=rect(modern || scroll.previousElementSibling);
 const back=scroll.previousElementSibling?.querySelector("button");
 const nav=button.offsetWidth ? tab.left>=rail.left-1&&tab.right<=rail.right+1
   : !!back?.offsetWidth && rect(back).right<=close.left+1;
 const arrow=getComputedStyle(rows[0].querySelector("span"),"::before").content;
 const r={clear:close.bottom<=pane.top+1||close.right<=pane.left+1,arrow:(arrow==="none"&&getComputedStyle(form.querySelector(".energy-head")).display!=="none")||arrow.includes("\\u2192"),nav,touch:matchMedia("(pointer:coarse)").matches,none:matchMedia("(pointer:none)").matches,w:innerWidth,h:innerHeight,rows:rows.length,outer:Math.round(dialog.left),left:Math.round(box.left-pane.left),right:Math.round(pane.right-box.right),overflow:scroll.scrollWidth-scroll.clientWidth,cuts,actions:new Set(rows.map(x=>rect(x.querySelector("button")).left)).size,min:Math.min(...[...form.querySelectorAll("button,select,input:not([type=checkbox])")].filter(x=>x.offsetWidth).map(x=>rect(x).height))};
 const heading=form.querySelector(":scope > strong");
 const presets=form.querySelector(".energy-presets");
 r.scheduleGap=rect(heading.nextElementSibling).top-rect(heading).bottom;
 // At tablet widths the preset label and buttons share a row.
 r.presetGap=parseFloat(getComputedStyle(presets).rowGap);
 if(location.search.includes("ranges")) {
   form.querySelectorAll("button[aria-pressed]")[1].click();
   setTimeout(()=>{
     const ranges=form.querySelector(".energy-ranges");
     if(!ranges||ranges.scrollWidth>ranges.clientWidth+1) throw Error("ranges overflow");
     scroll.scrollTop+=rect(form.querySelector(":scope > strong")).top-pane.top-18;
   },60);
 }
 const anchor=location.search.includes("schedule")?form.querySelector(":scope > strong"):form.closest("section");
 if(location.search.includes("schedule"))scroll.scrollTop+=rect(anchor).top-pane.top-18;
 if(location.search.includes("archive"))scroll.scrollTop+=rect(archive).top-pane.top-18;
 setTimeout(()=>parent.postMessage(r,location.origin),150);
 });
},50)
</script><script type=module src="/entry.js"></script>`;
let css = "";
const assets = new Map();
// Keep Chrome loading until layout and fonts settle or a real lock is granted.
// Virtual time may expire before the next animation frame or lock callback.
let release = () => {};
const server = createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  if (url.pathname === "/") {
    const [w, h] = url.searchParams.get("size").split("x").map(Number);
    res.setHeader("Content-Type", "text/html;charset=utf-8");
    res.end(
      '<body style="margin:0;overflow:hidden"><img hidden alt="" src="/wait-for-sample"><script>addEventListener("message",e=>{if(e.origin===location.origin){document.title=JSON.stringify(e.data);navigator.sendBeacon("/settled")}})</script><iframe style="border:0;width:' +
        w +
        "px;height:" +
        h +
        'px" src="/test?' +
        url.searchParams.get("view") +
        '"></iframe>',
    );
    return;
  }
  if (url.pathname === "/wait-for-sample") {
    const timeout = setTimeout(() => res.end(), 6000);
    release = () => { clearTimeout(timeout); res.end(); release = () => {}; };
    return;
  }
  if (url.pathname === "/settled") {
    release();
    res.end();
    return;
  }
  if (url.pathname === "/test") {
    res.setHeader("Content-Type", "text/html");
    const html = page.replace("CSS", () => css);
    res.end(/sampler|server/.test(url.search)
      ? html.replace("<body>", '<body><img alt="" src="/wait-for-sample">') : html);
    return;
  }
  const asset = assets.get(url.pathname);
  if (!asset) {
    res.writeHead(404).end();
    return;
  }
  res.setHeader("Content-Type", asset.type);
  res.end(asset.body);
});
try {
  const result = await build({
    logLevel: "error",
    cacheDir: join(base, "vite-cache"),
    plugins: [
      {
        name: "settings-test",
        enforce: "pre",
        transform(code, id) {
          if (id.endsWith("/monitor/electricity.css"))
            return code.replaceAll(
              /\(pointer:\s*coarse\)/g,
              "(min-width: 1px)",
            );
          if (
            id.endsWith("/features/settings/settings-dialog.tsx") ||
            id.endsWith("/features/settings/tabs/resources-tab.tsx")
          )
            return code.replace(
              "const isOwner = useIsAccountOwner();",
              "const isOwner = true;",
            );
        },
        resolveId(id) {
          if (id === resolve("dialog-test.jsx")) return id;
        },
        load(id) {
          if (id === resolve("dialog-test.jsx")) return entry;
        },
      },
    ],
    build: {
      write: false,
      copyPublicDir: false,
      cssCodeSplit: false,
      rolldownOptions: {
        input: resolve("dialog-test.jsx"),
        output: { entryFileNames: "entry.js" },
      },
    },
  });
  // Serve only the assets emitted by this build, without mapping request URLs
  // to paths on disk or copying the bundle into a second temporary directory.
  for (const asset of [result].flat().flatMap(x => x.output)) {
    const type = { ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2" };
    assets.set("/" + asset.fileName, {
      type: type[extname(asset.fileName)] || "application/octet-stream",
      body: asset.type === "chunk" ? asset.code : asset.source,
    });
  }
  css = [result]
    .flat()
    .flatMap((x) => x.output)
    .filter((x) => x.fileName.endsWith(".css"))
    .map((x) => '<link rel="stylesheet" href="/' + x.fileName + '">')
    .join("");
  const boot = [result]
    .flat()
    .flatMap((x) => x.output)
    .find((x) => x.fileName.includes("viewport-media"));
  assert(boot);
  css = '<script src="/' + boot.fileName + '"></script>' + css;
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const run = promisify(execFile);
  const pairs = [
    [320, 568],
    [360, 800],
    [390, 844],
    [412, 915],
    [480, 854],
    [768, 1024],
    [820, 1180],
    [1024, 1366],
  ];
  const results = [];
  for (const pair of pairs)
    for (const [w, h] of [pair, [...pair].reverse()]) {
      const size = w + "x" + h;
      if (process.env.ONLY && !process.env.ONLY.split(",").includes(size))
        continue;
      const url =
        "http://127.0.0.1:" +
        server.address().port +
        "/?size=" +
        size +
        "&view=";
      const args = [
        "--headless=new",
        "--touch-events=enabled",
        "--no-first-run",
        "--disable-extensions",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--user-data-dir=" + join(base, "profile"),
        "--window-size=" + w + "," + h,
      ];
      const options = { windowsHide: true, timeout: 30000, maxBuffer: 5000000 };
      if (!results.length) {
        // Keep the saved schedule separate from the revision-zero sampler.
        const editArgs = args.map(arg => arg.startsWith("--user-data-dir=")
          ? "--user-data-dir=" + join(base, "edit-profile") : arg);
        const edit = await run(process.env.CHROMIUM, [...editArgs, "--dump-dom", url + "edit"], options);
        assert.deepEqual(JSON.parse(edit.stdout.match(/<title>(.*?)<\/title>/)?.[1] ?? "{}"),
          {start:"08:00",rates:3,disabled:false}, "cancel restores the last saved schedule and rates");
        const smoke = await run(process.env.CHROMIUM,
          [...args, "--dump-dom", new URL("/test?sampler", url).href], options);
        assert.equal(smoke.stdout.match(/<title>(.*?)<\/title>/)?.[1], "sampling",
          "sampler must acquire a real browser lock");
        const compact = await run(process.env.CHROMIUM,
          [...args, "--dump-dom", new URL("/test?server&compact", url).href], options);
        assert.equal(compact.stdout.match(/<title>(.*?)<\/title>/)?.[1], "compact",
          "read owner activity only while expanded");
        for (const suffix of ["", "&corrupt"]) {
          const member = await run(process.env.CHROMIUM,
            [...args, "--dump-dom", new URL("/test?server&member" + suffix, url).href], options);
          assert.equal(member.stdout.match(/<title>(.*?)<\/title>/)?.[1], "member",
            "members keep their own history controls without a second meter" + suffix);
        }
        for (const language of ["en", "ru"]) {
          const card = await run(process.env.CHROMIUM,
            [...args, "--dump-dom", new URL("/test?server&" + language, url).href], options);
          assert.equal(card.stdout.match(/<title>(.*?)<\/title>/)?.[1], "server",
            language + " server totals, waiting generation, narrow prices and owner usage");
          if (output) for(const [w,h] of [[980,1050],[390,language==="ru"?1560:1440]]) await run(process.env.CHROMIUM, [
            ...args.filter(x => !x.startsWith("--window-size=")), "--window-size="+w+","+h,
            "--screenshot=" + join(output, "health-" + language + "-" + w + ".png"),
            new URL("/test?server&capture&diagnostics&" + language+"&width="+w, url).href,
          ], options);
          if (output) await run(process.env.CHROMIUM, [
            ...args.filter(x => !x.startsWith("--window-size=")), "--window-size=900,760",
            "--screenshot=" + join(output, "usage-" + language + ".png"),
            new URL("/test?server&capture&" + language, url).href,
          ], options);
        }
      }
      const { stdout } = await run(
        process.env.CHROMIUM,
        [...args, "--dump-dom", url + "form"],
        options,
      );
      const value = stdout.match(/<title>(.*?)<\/title>/)?.[1];
      if (!value) throw Error(stdout.slice(0, 350));
      const r = JSON.parse(value);
      console.log(size, JSON.stringify(r));
      results.push(r);
      if (output)
        for (const view of ["form", "schedule", "ranges", "archive"])
          await run(
            process.env.CHROMIUM,
            [
              ...args,
              "--screenshot=" + join(output, size + "-" + view + ".png"),
              url + view,
            ],
            options,
          );
      if (r.error) throw Error(r.error);
    }
  assert(results.length);
  for (const r of results)
    assert(
      r.clear &&
        r.arrow &&
        r.nav &&
        r.scheduleGap > 0 &&
        Math.abs(r.scheduleGap - r.presetGap) < 1 &&
        r.rows === 7 &&
        r.actions === 1 &&
        !r.cuts.length &&
        r.overflow <= 1 &&
        Math.abs(r.left - r.right) <= 1 &&
        r.left >= 15 &&
        r.min >= 44,
      JSON.stringify(r),
    );
} finally {
  server.close();
  rmSync(base, {
    recursive: true,
    force: true,
    maxRetries: 5,
    retryDelay: 300,
  });
}
