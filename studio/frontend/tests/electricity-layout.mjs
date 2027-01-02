// SPDX-License-Identifier: AGPL-3.0-only
// Run from studio/frontend after npm run build, with CHROMIUM pointing to Chrome/Edge.
import { build } from "vite";
import {
  readFileSync,
  readdirSync,
  mkdtempSync,
  writeFileSync,
  rmSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import assert from "node:assert/strict";

const browser = process.env.CHROMIUM;
assert(browser, "Set CHROMIUM to a Chromium executable");
const assets = resolve("dist/assets");
// Load startup styles in the order emitted by Vite. Global utilities can
// live in startup-*.css while the form's own rules land in index-*.css.
const html = readFileSync(join(assets, "..", "index.html"), "utf8");
const startup = [...html.matchAll(/<link\b[^>]*href="\/assets\/([^"]+\.css)"[^>]*>/g)]
  .filter(([tag]) => tag.includes('rel="stylesheet"'))
  .map(([, name]) => name);
assert(startup.length, "Build Studio first");
const css = [
  ...startup,
  ...readdirSync(assets).filter(
    (name) =>
      name.endsWith(".css") && !startup.includes(name) &&
      readFileSync(join(assets, name), "utf8").includes(".energy-grid"),
  ),
];
const fixture = `
import React from "react";
import {createRoot} from "react-dom/client";
import {flushSync} from "react-dom";
import {ElectricitySettings} from "./src/features/monitor/electricity-settings";
import {en} from "./src/i18n/locales/en";
import {ru} from "./src/i18n/locales/ru";
const main=document.querySelector("main");
const root=createRoot(main);
const all=s=>[...main.querySelectorAll(s)];
const check=(ok,name)=>{if(!ok)throw Error(name)};
const checkScheduleGap=tag=>{
  const first=main.querySelector("button[aria-pressed]");
  const group=first.parentElement;
  const title=group.previousElementSibling;
  const gap=group.getBoundingClientRect().top-title.getBoundingClientRect().bottom;
  const expected=parseFloat(getComputedStyle(group).columnGap)*Number(main.style.zoom||1);
  check(gap>0 && Math.abs(gap-expected)<1,tag+" schedule gap "+gap+" expected "+expected);
};
let count=0;
try{
 check(document.characterSet==="UTF-8","fixture encoding");
 for(const lang of [en,ru]){
  window.revision=0;
  window.messages=lang.electricity;
  flushSync(()=>root.render(React.createElement(ElectricitySettings,{key:lang===en?"en":"ru"})));
  const click=text=>flushSync(()=>all("button").find(b=>b.textContent.trim()===text).click());
  click("3");click("+ "+lang.electricity.zone);
  check(all(".energy-row").length===7,"schedule");
  const starts=all(".energy-row input[placeholder='HH:MM']");
  const setTime=value=>flushSync(()=>{
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(starts[1],value);
    starts[1].dispatchEvent(new Event('input',{bubbles:true}));
  });
  setTime("0730");
  check(starts[1].value==="07:30" && all(".energy-row span")[0].textContent==="07:30","time mask");
  setTime("0700");
  check(starts[1].value==="07:00","time restore");
  click(lang.electricity.split);
  check(all(".energy-row").length===8,"split");
  flushSync(()=>all(".energy-row button[aria-label]")[0].click());
  check(all(".energy-row").length===7,"undo");
  click(lang.electricity.byZone);
  const fields=all(".energy-ranges textarea");
  check(fields.length===4,"by zone");
  const original=fields[0].value;
  const setRange=value=>flushSync(()=>{
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,"value").set.call(fields[0],value);
    fields[0].dispatchEvent(new Event('input',{bubbles:true}));
  });
  setRange("00:00-24:00");
  check(main.querySelector("[role=alert]")?.textContent.includes(lang.electricity.overlap),"overlap");
  setRange(original);
  check(!main.querySelector("[role=alert]"),"coverage");
  click(lang.electricity.timeline);
  main.querySelector("details").open=true;
  click(lang.electricity.reset);
  click(lang.electricity.cancel);
  check(!main.querySelector("[role=alert]"),"cancel");
  const key=lang===en?"en":"ru";
  const update=()=>flushSync(()=>root.render(React.createElement(ElectricitySettings,{key})));
  window.revision++;
  update();
  check(main.querySelector("[role=alert]"),"conflict");
  click(lang.electricity.keep);
  check(all(".energy-row").length===7,"draft lost");
  window.revision++;
  update();
  click(lang.electricity.reload);
  check(all(".energy-row").length===1,"reload");
  click("3");click("+ "+lang.electricity.zone);
  for(const zoom of [true,false])for(const scale of [.5,.8,1,1.25,1.5,2])
   for(const width of (zoom?[320,360,400,480,600,788,960,1200]:[220,280,320,360,400,480,600,788])){
    document.documentElement.style.setProperty("--ui-interface-scale",String(zoom?1:scale));
    main.style.zoom=zoom?scale:1;
    main.style.width=Math.floor(width/(zoom?scale:1))+"px";
    const tag=[lang.electricity.title,zoom,scale,width].join("/");
    check(main.scrollWidth<=main.clientWidth+1,tag+" main");
    check(new Set(all(".energy-row button:not([aria-label])").map(b=>b.offsetLeft)).size===1,tag+" actions");
    for(const el of all(".energy-grid,input,button,select")){
      check(el.scrollWidth<=el.clientWidth+1 && el.scrollHeight<=el.clientHeight+1,tag+" "+el.outerHTML.slice(0,120));
    }
    checkScheduleGap(tag+" timeline");
    click(lang.electricity.byZone);
    checkScheduleGap(tag+" by zone");
    for (const el of all(".energy-ranges,textarea")){
      check(el.scrollWidth<=el.clientWidth+1,tag+" by zone overflow");
    }
    click(lang.electricity.timeline);
    count++;
   }
 }
 document.body.textContent="passed "+count;
}catch(e){document.body.textContent=String(e)}
`;
const out = await build({
  configFile: false,
  logLevel: "error",
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  plugins: [
    {
      name: "electricity-fixture",
      enforce: "pre",
      resolveId(id) {
        if (id === "test-entry" || id === resolve("test-entry"))
          return resolve("test-entry.jsx");
        if (
          id === "@/i18n" ||
          id === "@/lib/native-files" ||
          id === "@/features/settings" ||
          id === "./energy-demand.ts" ||
          id === "./energy-collector"
        )
          return "\0" + id;
      },
      load(id) {
        if (id === resolve("test-entry.jsx")) return fixture;
        if (id === "\0@/i18n")
          return 'export const getLocale=()=>"en",useT=()=>k=>window.messages[k.split(".")[1]]';
        if (id === "\0@/lib/native-files")
          return 'export const downloadBlobStreaming=()=>{throw Error("unexpected export")},isDownloadCancelled=()=>false';
        if (id === "\0@/features/settings")
          return "export const useSettingsDialogStore={}";
        if (id === "\0./energy-demand.ts")
          return "export const useMeterView=()=>{}";
        if (id === "\0./energy-collector")
          return 'export const usePower=f=>f({revision:window.revision||0,plan:{currency:"RUB",enabled:false,mode:"gpu",efficiency:100,extra:0,rates:["8.50"],slots:[{start:"00:00",zone:0}]}});export const removeDays=()=>{throw Error("unexpected deletion")};export const changePlan=()=>{}; export const guardArchive=removeDays,readArchive=removeDays,removeArchiveDays=removeDays,guardUsage=removeDays,readUsage=removeDays,readGaps=removeDays';
      },
    },
  ],
  build: {
    write: false,
    lib: { entry: "test-entry", name: "electricity", formats: ["iife"] },
  },
});
const js = [out]
  .flat()
  .flatMap((x) => x.output)
  .find((x) => x.type === "chunk").code;
const dir = mkdtempSync(join(tmpdir(), "studio-electricity-"));
try {
  const file = join(dir, "test.html");
  writeFileSync(
    file,
    '<!doctype html><html class="dark"><meta charset="utf-8">' +
      css
        .map(
          (x) =>
            '<link rel="stylesheet" href="' +
            pathToFileURL(join(assets, x)).href +
            '">',
        )
        .join("") +
      '<body><main class="settings-surface"></main><script>' +
      js.replaceAll("</script", "<\\/script") +
      "</script>",
  );
  const child = spawnSync(
    browser,
    [
      "--headless=new",
      "--disable-extensions",
      "--no-first-run",
      "--user-data-dir=" + join(dir, "profile"),
      "--dump-dom",
      pathToFileURL(file).href,
    ],
    {
      encoding: "utf8",
      timeout: 60000,
      windowsHide: true,
      maxBuffer: 16000000,
    },
  );
  assert.equal(
    child.status,
    0,
    child.error?.message ?? child.stderr.slice(-500),
  );
  assert.match(child.stdout.slice(-500), /passed 192/);
  console.log("192 energy layout scenarios passed");
} finally {
  rmSync(dir, { recursive: true, force: true, maxRetries: 4, retryDelay: 300 });
}
