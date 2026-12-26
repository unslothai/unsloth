// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Harness for tests/studio/playwright_live_drawing.py; vite entry, no backend. Replies with fixed
// drawings in the real thread, and the drawing code itself for checks of single pixels.

/* eslint-disable no-restricted-imports -- a test entry point, not app code. */
// Import this store first: entering the import cycle from the renderer leaves a constant in TDZ.
import "@/features/chat/stores/sidebar-organization-store";
import { ChatActiveContext } from "@/features/chat/runtime-provider";
import { loadPicture } from "@/features/chat/live/drawing-picture";
import { withDrawingPictures } from "@/features/chat/live/drawing-png";
import {
  drawingAddress,
  drawingMoves,
  needsWhite,
  type LiveColorSet,
  styledDrawing,
} from "@/features/chat/live/drawing-style";
import { type Drawing, readDrawing } from "@/features/chat/live/drawing-svg";
/* eslint-enable no-restricted-imports */

import { Thread } from "@/components/assistant-ui/thread";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import {
  AssistantRuntimeProvider,
  type ChatModelAdapter,
  ExportedMessageRepository,
  useAui,
  useLocalRuntime,
} from "@assistant-ui/react";
import {
  RouterProvider,
  createMemoryHistory,
  createRootRoute,
  createRouter,
} from "@tanstack/react-router";
import { type ReactElement, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./src/index.css";

const realFetch = window.fetch.bind(window);
window.fetch = (input, init) => {
  const url = typeof input === "string" ? input : ((input as Request).url ?? String(input));
  if (!url.includes("/api/")) return realFetch(input, init);
  return Promise.resolve(
    new Response(url.includes("/api/mcp/servers") ? "[]" : "{}", {
      status: 200,
      headers: { "content-type": "application/json" },
    }),
  );
};

const COLORS: LiveColorSet = {
  ink: "#111111",
  muted: "#666666",
  line: "#808080",
  surface: "#f0f0f0",
  accent: "#17b88b",
  good: "#1f9d55",
  bad: "#d64545",
  flow: "#2f7fd6",
};

const SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 60">';
const DOT = '<circle cx="80" cy="30" r="10" fill="var(--bad)"/>';
const PLATE = 'height="60" fill="var(--bad)" stroke="none"';

const DRAWINGS: Record<string, string> = {
  correct: `${SVG}<rect x="10" y="10" width="80" height="40"/>${DOT}</svg>`,
  "no namespace": `<svg viewBox="0 0 100 60">${DOT}</svg>`,
  "bare ampersand": `${SVG}<text x="5" y="35">A & B</text>${DOT}</svg>`,
  "html entity": `${SVG}<text x="5" y="35">A&nbsp;B</text>${DOT}</svg>`,
  "open tags": `${SVG}<g>${DOT}<text x="5" y="35">Hello`,
  "sub in a label": `${SVG}<text x="5" y="35">H<sub>2</sub>O</text>${DOT}</svg>`,
  "sub in a broken label": `${SVG}<text x="5" y="35">H<sub>2</sub>O & air</text>${DOT}</svg>`,
  "shape in a shape": `${SVG}<rect width="50" height="50"><text x="5" y="35">Hi</text></rect></svg>`,
  "shape after the end": `${SVG}<rect width="50" height="50"/></svg>${DOT}`,
  "no drawing": "Here is the drawing.",
  "no viewBox": `<svg width="200" height="80">${DOT}</svg>`,
  "no size": `<svg>${DOT}</svg>`,
  "coloured group": `${SVG}<g fill="var(--bad)"><text x="5" y="50" font-size="60" font-weight="900">I</text></g></svg>`,
  arrowheads:
    `${SVG}<defs><marker id="a" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="8" markerHeight="8">` +
    '<path d="M0 0L10 5L0 10z"/></marker><marker id="b" viewBox="0 0 10 10" refX="5" refY="5" ' +
    'markerWidth="8" markerHeight="8"><path d="M0 0L10 5L0 10z" fill="var(--bad)"/></marker></defs>' +
    '<path d="M10 15H50" marker-end="url(#a)"/><path d="M10 45H50" marker-end="url(#b)"/></svg>',
  "own colours": `${SVG}<rect width="100" height="60" fill="#333"/></svg>`,
  "own size": '<svg width="600" height="300" viewBox="0 0 100 60"><style>rect{animation: none}</style></svg>',
  "smaller size": '<svg width="24" viewBox="0 0 100 60"></svg>',
  "counted shapes": `${SVG}<style>circle:nth-child(2){fill:var(--bad)}</style><circle cx="20" cy="30" r="10"/>${DOT.replace(/ fill="[^"]*"/, "")}</svg>`,
  "rule for all": `${SVG}<style>*{fill:var(--bad)!important;opacity:.9}</style>${DOT}</svg>`,
  "own page": `${SVG.replace(">", ' style="background:var(--bad)">')}<circle cx="80" cy="30" r="10" fill="var(--surface)"/></svg>`,
  "own page, counted": `${SVG}<style>svg{background:linear-gradient(#d64545,#d64545)}i:first-child{x:0}</style></svg>`,
  "own accent": `${SVG}<style>:root{--accent:#d64545}</style>${DOT.replace("--bad", "--accent")}</svg>`,
  dots:
    '<svg viewBox="0 0 640 80"><path class="flow" d="M7 20H633"/>' +
    '<path class="flow" d="M7 60H633" style="--t:0.5s"/></svg>',
};

/** Each has to look like the moving drawing does after five seconds. */
const MOVING: Record<string, string> = {
  "css, faded in": `<style>@keyframes f{from{opacity:0}}.a{animation:f 1s both}</style><rect class="a" width="90" ${PLATE}/>`,
  "css, still to come": `<style>@keyframes f{to{transform:translateX(50px)}}.a{animation:f 1s 9s both}</style><rect class="a" width="50" ${PLATE}/>`,
  "css, inline": `<style>@keyframes f{to{transform:translateX(50px)}}</style><rect style="animation:f 1s both" width="50" ${PLATE}/>`,
  "svg, ended and kept": `<rect width="10" ${PLATE}><animate attributeName="width" to="90" dur="1s" fill="freeze"/></rect>`,
  "svg, ended and gone": `<rect width="10" ${PLATE}><animate attributeName="width" to="90" dur="1s"/></rect>`,
  "svg, waits for another":
    `<rect width="10" ${PLATE}><animate id="a" attributeName="height" to="30" dur="1s" fill="freeze"/>` +
    '<animate attributeName="width" to="90" begin="a.end+1s" dur="1s" fill="freeze"/></rect>',
  "svg, along a path": '<circle r="10" fill="var(--bad)" stroke="none"><animateMotion path="M10 30H90" dur="4s" fill="freeze"/></circle>',
};

const read = (name: string, writing = false): Drawing => {
  const drawing = readDrawing(DRAWINGS[name] ?? name, writing);
  if (typeof drawing === "string") throw new Error(`${name}: ${drawing}`);
  return drawing;
};

const pause = (ms: number) => new Promise((done) => setTimeout(done, ms));

function paint(image: HTMLImageElement, [, , width, height]: Drawing["viewBox"]): CanvasRenderingContext2D {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("no canvas");
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0, width, height);
  return context;
}

const picture = (drawing: Drawing, as?: { still?: boolean; file?: boolean }) =>
  loadPicture(drawingAddress(styledDrawing(drawing, COLORS, as)));

const colorAt = (context: CanvasRenderingContext2D, x: number, y: number) =>
  `#${Array.from(context.getImageData(x, y, 1, 1).data.slice(0, 3), (value) => value.toString(16).padStart(2, "0")).join("")}`;

/** Only a picture in view is sure to move. */
async function movingPicture(drawing: Drawing): Promise<HTMLImageElement> {
  const image = await picture(drawing);
  image.style.cssText = "position:fixed;top:0;right:0;z-index:99";
  document.body.append(image);
  return image;
}

const next = { text: "", chunk: 0, gap: 0 };

const adapter: ChatModelAdapter = {
  async *run() {
    const { text, chunk, gap } = next;
    for (let end = chunk; end < text.length + chunk; end += chunk) {
      yield {
        content: [{ type: "text" as const, text: text.slice(0, end) }],
        metadata: { custom: { liveReplies: "drawings" } },
      };
      await pause(gap);
    }
  },
};

const api = {
  drawings: DRAWINGS,
  /** The reason why a drawing can't be shown, or what it says and names. */
  read(name: string, writing = false) {
    const drawing = readDrawing(DRAWINGS[name] ?? name, writing);
    if (typeof drawing === "string") return { fault: drawing };
    return {
      viewBox: drawing.viewBox.join(" "),
      width: drawing.width,
      text: drawing.svg.textContent,
      ownColors: needsWhite(drawing),
      moves: drawingMoves(drawing),
    };
  },
  /** The colours at some points of the drawing on white, as in a reply or as a file. */
  async pixels(name: string, points: [number, number][], file = false): Promise<string[]> {
    const drawing = read(name);
    const context = paint(await picture(drawing, { file }), drawing.viewBox);
    return points.map(([x, y]) => colorAt(context, x, y));
  },
  /** A reply as HTML and PDF exports get it: its text, and the size and two colours of each picture. */
  async exported(text: string, maxBytes: number, incomplete = false) {
    const metadata = { liveReplies: "drawings", ...(incomplete && { incomplete: { reason: "cancelled" } }) };
    const [part] = await withDrawingPictures([{ type: "text", text }], metadata, maxBytes);
    const out = String(part.text);
    const pictures = await Promise.all(
      (out.match(/data:image[^)]+/g) ?? []).map(async (src) => {
        const image = await loadPicture(src);
        const { naturalWidth: width, naturalHeight: height } = image;
        const context = paint(image, [0, 0, width, height]);
        return { type: src.slice(0, 14), width, height, corner: colorAt(context, 1, 1), middle: colorAt(context, width / 2, height / 2) };
      }),
    );
    return { text: out.replace(/data:image[^)]+/g, "PNG"), pictures };
  },
  /** How many of the 6,000 pixels of each still picture differ from the moving one after five seconds. */
  async stills(): Promise<Record<string, { differ: number; inked: number }>> {
    const moving = await Promise.all(
      Object.entries(MOVING).map(async ([name, inside]) => {
        const drawing = read(`${SVG}${inside}</svg>`);
        return { name, drawing, image: await movingPicture(drawing) };
      }),
    );
    await pause(5000);
    const result: Record<string, { differ: number; inked: number }> = {};
    for (const { name, drawing, image } of moving) {
      const real = paint(image, drawing.viewBox).getImageData(0, 0, 100, 60).data;
      const still = paint(await picture(drawing, { still: true }), drawing.viewBox).getImageData(0, 0, 100, 60).data;
      let differ = 0;
      let inked = 0;
      for (let at = 0; at < real.length; at += 4) {
        const distance = [0, 1, 2].reduce((sum, i) => sum + Math.abs(real[at + i] - still[at + i]), 0);
        if (distance > 60) differ += 1;
        if (still[at] + still[at + 1] + still[at + 2] < 700) inked += 1;
      }
      image.remove();
      result[name] = { differ, inked };
    }
    return result;
  },
  /** How far the dots of the two lines have come after some time, in units of the drawing. */
  async dots(after: number): Promise<number[]> {
    const drawing = read("dots");
    const image = await movingPicture(drawing);
    const edges = () => {
      const context = paint(image, drawing.viewBox);
      return [20, 60].map((y) => {
        const { data } = context.getImageData(300, y - 3, 28, 1);
        const flow = Array.from({ length: 28 }, (_, x) => data[x * 4 + 2] - data[x * 4] > 60);
        return flow.findIndex((on, x) => on && !flow[(x + 27) % 28]);
      });
    };
    const before = edges();
    const start = performance.now();
    await pause(after);
    const now = edges();
    const seconds = (performance.now() - start) / 1000;
    image.remove();
    // Speeds in dots per second. The dots pass the same place again after 28 units.
    return now.map((edge, i) => {
      const expected = [28, 56][i] * seconds;
      const moved = (edge - before[i] + 28) % 28;
      return Math.abs(((moved - expected) % 28) + 28) % 28;
    });
  },
};

type Smoke = typeof api & {
  seed(replies: string[]): void;
  stream(text: string, chunk: number, gap: number): void;
  running(): boolean;
  addButton(): void;
};

declare global {
  interface Window {
    __liveDrawing: Smoke;
  }
}

function SmokeApi(): null {
  const aui = useAui();
  useEffect(() => {
    window.__liveDrawing = {
      ...api,
      seed(replies) {
        aui.thread().import(
          ExportedMessageRepository.fromArray(
            replies.flatMap((text, i) => [
              { role: "user" as const, content: [{ type: "text" as const, text: `Question ${i}` }] },
              {
                role: "assistant" as const,
                content: [{ type: "text" as const, text }],
                metadata: { custom: { liveReplies: "drawings" } },
              },
            ]),
          ),
        );
      },
      stream(text, chunk, gap) {
        Object.assign(next, { text, chunk, gap });
        aui.thread().append({ role: "user", content: [{ type: "text", text: "Draw it" }] });
      },
      running: () => aui.thread().getState().isRunning,
      /** As a running reply adds an Allow button that takes the keyboard. */
      addButton() {
        const button = document.createElement("button");
        button.dataset.smoke = "allow";
        button.textContent = "Allow";
        document.querySelector("#root")?.append(button);
        button.focus();
      },
    };
  }, [aui]);
  return null;
}

function Harness(): ReactElement {
  const runtime = useLocalRuntime(adapter);
  const [chatShown, setChatShown] = useState(true);
  return (
    <TooltipProvider>
      <AssistantRuntimeProvider runtime={runtime}>
        <SmokeApi />
        <div className="flex h-screen flex-col">
          {/* As high as the desktop app's on Windows and Linux, which the expanded view leaves free. */}
          <div data-slot="window-titlebar" className="flex h-10 shrink-0 gap-4 px-4">
            <button type="button" onClick={() => document.documentElement.classList.toggle("dark")}>
              Theme
            </button>
            <button type="button" onClick={() => setChatShown((shown) => !shown)}>
              Other page
            </button>
          </div>
          <div className="flex min-h-0 flex-1 flex-col">
            <ChatActiveContext.Provider value={chatShown}>
              <Thread hideWelcome={true} />
            </ChatActiveContext.Provider>
          </div>
        </div>
        <Toaster />
      </AssistantRuntimeProvider>
    </TooltipProvider>
  );
}

document.documentElement.style.setProperty("--studio-custom-titlebar-height", "2.5rem");
const router = createRouter({
  routeTree: createRootRoute({ component: Harness }),
  history: createMemoryHistory({ initialEntries: ["/"] }),
});
const root = document.getElementById("root");
if (!root) throw new Error("missing #root");
createRoot(root).render(<RouterProvider router={router as unknown as never} />);
