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
import {EnergyCard,ElectricitySettings} from "./src/features/monitor/electricity-ui";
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
  let sampled=false, waiting=true, stage=0;
  const stats={...empty(),seconds:3600,kwh:1,gpu:1,cost:12.34,estimated:true};
  window.fetch=async input=>{
    const url=new URL(input.url??input,location.href);
    if(url.pathname !== "/api/energy") {sampled=true;return new Response("",{status:500});}
    const latest=waiting?stats:{...empty(),tokens:150,pricedTokens:150,seconds:270,kwh:0.0075,gpu:0.0075,cost:0.03,genCost:0.03,genSeconds:270};
    return Response.json({
      initialized:true,canImport:false,revision:1,session:"test",history:{...book(),pending:waiting},
      plan:{...initial,enabled:true,currency:"USD",rates:["1"]},
      ownerOnly:member,
      host:{rows:[
        {label:capture?"alex":"example_really_long_account_name",kind:"user",tokens:735,seconds:18.25},
        {label:"mira",kind:"user",tokens:1208,seconds:36.5},
        {label:"",kind:"retired",tokens:64,seconds:0.125}]},
      totals:{Session:stats,Today:stats,Month:stats,"All time":stats,Generation:latest},
      busy:waiting,waiting,error:false,sample:{cpu:null,gpu:100,t:1000},
      rate:4,timezone:"Europe/Moscow",today:"2026-03-01",
    });
  };
  const container=document.querySelector("#root");
  container.className="@container/monitor p-3";
  container.style.width=capture?"100%":"320px";
  if(capture)document.body.className="@container/page";
  Promise.resolve(setLocale(language)).then(()=>
    createRoot(container).render(<><EnergyCollector/><EnergyCard/>{member&&<ElectricitySettings/>}</>)
  );
  let tries=0;
  const timer=setInterval(()=>{
    // Deliberately divergent client clock, price and empty local history.
    const text=document.querySelector("#root").innerText.replaceAll(",",".");
    const warning=text.includes(translate("electricity.estimated",{},getLocale()));
    const sensing=text.includes(translate("electricity.waiting",{},getLocale()));
    if(member&&text.includes(translate("electricity.ownerOnly",{},getLocale()))&&text.includes("12.34 $")) {
      document.title=container.querySelector(".energy-form")&&
        !container.querySelector("input[type=checkbox],.energy-meter,section details")&&
        !text.includes("example_really_long_account_name")&&!text.includes("100.0 W")&&!sampled
        ?"member":"failed";
      clearInterval(timer);
      navigator.sendBeacon("/settled");
      return;
    }
    if(!stage&&warning&&text.includes("100.0 W")&&text.includes("12.34 $")&&text.includes("0.40 $")) {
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
      container.querySelector("details summary")?.click();
      stage=3;
      return;
    }
    if(stage===3&&text.includes(capture?"alex":"example_really_long_account_name")&&
       text.includes(translate("electricity.retired",{},getLocale()))&&!sampled) {
      const table=container.querySelector("details table");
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
        container.scrollWidth<=container.clientWidth+1?"server":"layout";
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
  archives:[{id:"b".repeat(32),revision:1,source:"legacy",currency:"EUR",timezone:"America/Argentina/ComodRivadavia",first:"2025-01-03",last:"2026-01-03",cost:6.16,kwh:0.7,tokens:19,missing:4,unpriced:0.03}],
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
window.fetch=async input=>{
 const path=new URL(input.url??input,location.href).pathname;
 if(path==="/api/energy")return new Response("",{status:404});
 if(path==="/api/auth/account")return Response.json({account_id:"fixture",role:"owner",via_api_key:false});
 if(path==="/api/energy/archive/"+"b".repeat(32))return Response.json({
   revision:1,count:1,days:[{day:"2026-01-03",kwh:0.7,cpu:0.2,gpu:0.5,cost:6.16,tokens:19,missing:4,unpriced:0.03,
     incomplete:true,rows:[{kind:"user",label:"history_test_user",tokens:161,seconds:5.25}]}]});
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
     parent.postMessage({start,rates:form.querySelectorAll(".energy-rate input").length,disabled:save.disabled},location.origin);
   } catch (error) {parent.postMessage({error:String(error)},location.origin)}
   return;
 }
 const archive=form.querySelector(".energy-archives");
 const frame=()=>new Promise(r=>requestAnimationFrame(r));
 archive.open=true;
 for(let i=0;i<60&&!archive.querySelector("button");i++)await frame();
 archive.querySelector("button").click();
 for(let i=0;i<60&&!archive.querySelector("time");i++)await frame();
 // Restrict the click to the nested day. A plain "details summary" also
 // matches the summary of the outer archive disclosure itself.
 archive.querySelector(":scope > div details > summary")?.click();
 for(let i=0;i<60&&!archive.innerText.includes("history_test_user");i++)await frame();
 const activity=archive.querySelector("details table");
 if(!activity?.innerText.includes("history_test_user")||!activity.innerText.includes("161")||
    !activity.innerText.replaceAll(",",".").includes("5.25")||/EUR|Wh/.test(activity.innerText)||
    !archive.querySelector("details [role=status]")||
    archive.querySelector("time")?.textContent!=="2026-01-03"||archive.scrollWidth>archive.clientWidth+1)
   throw Error("archive display or overflow");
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
        const member = await run(process.env.CHROMIUM,
          [...args, "--dump-dom", new URL("/test?server&member", url).href], options);
        assert.equal(member.stdout.match(/<title>(.*?)<\/title>/)?.[1], "member",
          "members can view past totals without the owner table or a second meter");
        for (const language of ["en", "ru"]) {
          const card = await run(process.env.CHROMIUM,
            [...args, "--dump-dom", new URL("/test?server&" + language, url).href], options);
          assert.equal(card.stdout.match(/<title>(.*?)<\/title>/)?.[1], "server",
            language + " server totals, waiting generation, narrow prices and owner usage");
          if (output) await run(process.env.CHROMIUM, [
            ...args.filter(x => !x.startsWith("--window-size=")), "--window-size=900,570",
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
