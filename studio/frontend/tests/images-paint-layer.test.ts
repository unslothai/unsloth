// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as conditioning from "../src/features/images/edit-conditioning.ts";
import * as maskFromText from "../src/features/images/lib/mask-from-text.ts";
import * as paintOps from "../src/features/images/lib/paint-ops.ts";

type Layer = { preview: string; png: () => string } | null;
type Point = readonly [number, number];
const [WIDTH, HEIGHT] = [4096, 3072];

/** Keeps what was drawn as a list, and "encodes" it as text. */
class Canvas {
  static encoded: string[] = [];
  static scanned: string[] = [];
  static alpha: Record<string, number> = {};
  static failing = false;
  drawn: unknown[] = [];
  #width = 300;
  height = 150;
  get width() {
    return this.#width;
  }
  set width(value: number) {
    this.#width = value;
    this.drawn = [];
  }
  getBoundingClientRect = () => ({ left: 0, top: 0, width: WIDTH, height: HEIGHT });
  setPointerCapture = () => undefined;
  toDataURL() {
    if (Canvas.failing) return "data:,";
    Canvas.encoded.push(`${this.width}x${this.height}`);
    return JSON.stringify([this.width, this.height, this.drawn]);
  }
  getContext() {
    const draw = (...call: unknown[]) => void this.drawn.push(call);
    let path: unknown[] = [];
    const ctx = {
      canvas: this,
      globalCompositeOperation: "",
      strokeStyle: "",
      lineWidth: 0,
      save: () => undefined,
      restore: () => void (ctx.globalCompositeOperation = ""),
      beginPath: () => void (path = []),
      moveTo: (...at: number[]) => void path.push(at),
      lineTo: (...at: number[]) => void path.push(at),
      stroke: () => draw(ctx.globalCompositeOperation, ctx.strokeStyle, ctx.lineWidth, path),
      fillRect: (...at: number[]) => draw("rect", ...at),
      clearRect: () => void (this.drawn = []),
      drawImage: (from: Canvas) => draw("image", [...from.drawn]),
      getImageData: () => {
        const size = `${this.width}x${this.height}`;
        Canvas.scanned.push(size);
        return { data: [0, 0, 0, Canvas.alpha[size] ?? 0] };
      },
    };
    return ctx;
  }
}

async function stage() {
  Canvas.encoded = [];
  Canvas.scanned = [];
  const canvas = new Canvas();
  const jsx = (type: unknown, props: Record<string, unknown>, key?: string) => {
    if (type === "canvas") (props.ref as { current: Canvas }).current = canvas;
    return jsxRuntime.jsx(type, props, key);
  };
  Object.assign(globalThis, {
    window: { addEventListener: () => undefined, removeEventListener: () => undefined },
    document: { createElement: () => new Canvas() },
    Image: class {
      naturalWidth = WIDTH;
      naturalHeight = HEIGHT;
      onload = () => undefined;
      set src(_: string) {
        queueMicrotask(() => this.onload());
      }
    },
  });
  const { PaintStage } = loadWithStubs<{ PaintStage: (props: object) => unknown }>(
    new URL("../src/features/images/paint-stage.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": { ...jsxRuntime, jsx, jsxs: jsx },
      "./edit-conditioning": conditioning,
      "./lib/mask-from-text": maskFromText,
      "./lib/paint-ops": paintOps,
    }),
  );
  const memoryRef = { current: null };
  let layer: Layer = null;
  const view = open(PaintStage, () => ({
    image: "data:source",
    mode: "mask",
    hidden: false,
    memoryRef,
    applyMask: null,
    onMaskApplied: () => undefined,
    onLayerChange,
  }));
  const onLayerChange = (next: Layer) => void (layer = next);
  await view.settle();
  const pointer = async (name: string, [clientX, clientY]: Point) => {
    view.find("canvas")[0].props[name]({ type: name, button: 0, pointerId: 1, pointerType: "mouse", clientX, clientY, currentTarget: canvas });
    await view.settle();
  };
  const down = async (...points: Point[]) => {
    await pointer("onPointerDown", points[0]);
    for (const point of points.slice(1)) await pointer("onPointerMove", point);
  };
  const stroke = async (...points: Point[]) => {
    await down(...points);
    await pointer("onPointerUp", points[points.length - 1]);
  };
  const press = (label: string) => {
    view.find("button", { "aria-label": label })[0].props.onClick();
    return view.settle();
  };
  return { view, down, stroke, press, layer: () => layer };
}

const full = () => Canvas.encoded.filter((size) => size === `${WIDTH}x${HEIGHT}`).length;

test("strokes report paint and a small preview, and the full layer is encoded once, when it is asked for", async () => {
  const { layer, stroke } = await stage();
  assert.equal(layer(), null);
  await stroke([10, 10], [400, 300]);
  await stroke([900, 900], [1000, 1100], [1200, 900]);
  assert.deepEqual(Canvas.encoded, ["512x384", "512x384"]);
  assert.ok(layer()!.preview.startsWith("[512,384"));
  const png = layer()!.png();
  assert.ok(png.startsWith(`[${WIDTH},${HEIGHT}`) && png.includes("[1000,1100]"));
  assert.equal(layer()!.png(), png);
  assert.equal(full(), 1);
});

test("a layer stays the one that was finished: during the next stroke, after it, and without its canvas", async () => {
  const expected = async () => {
    const { layer, stroke } = await stage();
    await stroke([10, 10], [400, 300], [500, 200]);
    return layer()!.png();
  };
  const during = await stage();
  await during.stroke([10, 10], [400, 300], [500, 200]);
  const kept = during.layer()!;
  await during.down([700, 700], [800, 900]);
  assert.equal(during.layer(), kept);
  assert.equal(kept.png(), await expected());

  const after = await stage();
  await after.stroke([10, 10], [400, 300], [500, 200]);
  const earlier = after.layer()!;
  await after.stroke([700, 700], [800, 900]);
  assert.equal(earlier.png(), await expected());
  assert.ok(after.layer()!.png().includes("[800,900]"));

  const left = await stage();
  await left.stroke([10, 10], [400, 300], [500, 200]);
  left.view.find("canvas")[0].props.ref.current = null;
  assert.equal(left.layer()!.png(), await expected());
});

test("after an erase the whole layer is read only when the small one looks blank", async () => {
  const { layer, press, stroke } = await stage();
  await stroke([10, 10], [400, 300]);
  await press("Eraser");
  Canvas.alpha = { "512x384": 9 };
  await stroke([10, 10], [20, 20]);
  assert.ok(layer());
  assert.deepEqual(Canvas.scanned, ["512x384"]);
  Canvas.alpha = { [`${WIDTH}x${HEIGHT}`]: 1 };
  await stroke([10, 10], [20, 20]);
  assert.ok(layer(), "a faint speck still counts as paint");
  Canvas.alpha = {};
  await stroke([10, 10], [20, 20]);
  assert.equal(layer(), null);
});

test("a layer the browser cannot encode is an error, and the next try encodes it", async () => {
  const { layer, stroke } = await stage();
  await stroke([10, 10], [400, 300]);
  Canvas.failing = true;
  assert.throws(() => layer()!.png(), /encode/);
  Canvas.failing = false;
  assert.ok(layer()!.png().includes("[400,300]"));
});
