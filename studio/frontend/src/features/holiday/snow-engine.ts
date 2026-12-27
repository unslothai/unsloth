// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { surface2D } from "./canvas-2d.ts";
import { compositorSteps } from "./compositor-steps.ts";
import { holidayFrameMs, onHolidayFrame } from "./frame-clock.ts";
import { holidayTime } from "./hold.ts";
import { createSnowSprites } from "./snow-sprites.ts";

export type SnowOptions = {
  color: string;
  still: boolean;
  software: boolean;
  band?: boolean;
  sparse?: boolean;
};

export type Snow = {
  update: (next: Partial<SnowOptions>) => void;
  destroy: () => void;
  readonly renderer: "webgl" | "2d" | "sprites";
};

const MAX_DPR = 1.5;
const DENSITY = 1 / 10000;
const BAND_DENSITY = 1 / 12000;
const SPARSE_DENSITY = 1 / 90000;
const SPARSE_MAX = 18;
const LAND = 10;
const MAX_FLAKES = 180;
const PAD = 30;
const SPRITE = 64;

export type Flake = { x: number; seed: number; depth: number; speed: number };

export function makeFlakes(n: number, band = false, sparse = false): Flake[] {
  return Array.from({ length: n }, () => {
    const depth = Math.random() ** 1.6;
    return {
      x: Math.random(),
      seed: Math.random(),
      depth,
      speed: band
        ? 14 + depth * 30 + Math.random() * 8
        : sparse
          ? 10 + depth * 35 + Math.random() * 8
          : 22 + depth * 85 + Math.random() * 18,
    };
  });
}

export function flakeSize(depth: number): number {
  return 5 + depth * 6;
}

export function landing(y: number, h: number): number {
  return Math.min(1, Math.max(0, (h - y) / LAND));
}

function drawFlake(ctx: CanvasRenderingContext2D, size: number, color: string) {
  const c = size / 2;
  const r = size * 0.42;
  ctx.save();
  ctx.translate(c, c);
  ctx.strokeStyle = color;
  ctx.lineCap = "round";
  ctx.lineWidth = size * 0.09;
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3;
    const s = Math.sin(a);
    const co = Math.cos(a);
    const pt = (px: number, py: number): [number, number] => [
      px * co - py * s,
      px * s + py * co,
    ];
    ctx.moveTo(0, 0);
    ctx.lineTo(...pt(0, -r));
    for (const [at, len] of [[0.55, 0.26]] as const) {
      ctx.moveTo(...pt(0, -r * at));
      ctx.lineTo(...pt(-r * len, -r * (at + len)));
      ctx.moveTo(...pt(0, -r * at));
      ctx.lineTo(...pt(r * len, -r * (at + len)));
    }
  }
  ctx.stroke();
  ctx.restore();
}

function sprite(color: string): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = SPRITE;
  const ctx = c.getContext("2d");
  if (ctx) {
    drawFlake(ctx, SPRITE, color);
  }
  return c;
}

function mod(a: number, n: number): number {
  return a - n * Math.floor(a / n);
}

const HEX = /^#?([0-9a-f]{6})$/i;

function rgb(color: string): [number, number, number] {
  const m = HEX.exec(color.trim());
  const n = m ? Number.parseInt(m[1], 16) : 0xffffff;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function gust(t: number): number {
  return Math.sin(t * 0.11 + 1.3) * 70 + Math.sin(t * 0.27) * 22;
}

export function flakeAt(
  f: Flake,
  t: number,
  w: number,
  h: number,
  g: number = gust(t),
): [number, number] {
  const sw = w + 2 * PAD;
  const sh = h + 2 * PAD;
  const y = mod(f.seed * sh + t * f.speed, sh) - PAD;
  const sway =
    Math.sin(t * (0.6 + f.depth * 0.7) + f.seed * 40) * (5 + f.depth * 16);
  const x = mod(f.x * sw + g * (0.35 + f.depth) + sway, sw) - PAD;
  return [x, y];
}

const VERT = `
attribute vec4 aFlake; // x (0..1), seed, depth (0 far..1 near), speed (px/s)
uniform float uTime, uPx, uPad, uLand;
uniform vec2 uSize;
varying float vDepth, vSpin, vLand;
void main() {
  float depth = aFlake.z, seed = aFlake.y;
  vec2 span = uSize + 2.0 * uPad;
  float y = mod(seed * span.y + uTime * aFlake.w, span.y) - uPad;
  float gust = sin(uTime * 0.11 + 1.3) * 70.0 + sin(uTime * 0.27) * 22.0;
  float sway = sin(uTime * (0.6 + depth * 0.7) + seed * 40.0) * (5.0 + depth * 16.0);
  float x = mod(aFlake.x * span.x + gust * (0.35 + depth) + sway, span.x) - uPad;
  gl_Position = vec4(x / uSize.x * 2.0 - 1.0, 1.0 - y / uSize.y * 2.0, 0.0, 1.0);
  gl_PointSize = (5.0 + depth * 6.0) * uPx;
  vLand = uLand > 0.5 ? clamp((uSize.y - y) / ${LAND.toFixed(1)}, 0.0, 1.0) : 1.0;
  vDepth = depth;
  vSpin = uTime * (0.25 + seed * 0.8) + seed * 6.28;
}`;

const FRAG = `
precision mediump float;
uniform sampler2D uSprite;
uniform vec3 uColor;
varying float vDepth, vSpin, vLand;
void main() {
  vec2 p = gl_PointCoord - 0.5;
  float s = sin(vSpin), c = cos(vSpin);
  float a = texture2D(uSprite, vec2(c * p.x - s * p.y, s * p.x + c * p.y) + 0.5).a;
  float alpha = a * mix(0.4, 0.95, vDepth) * vLand;
  gl_FragColor = vec4(uColor * alpha, alpha);
}`;

function createWebGL(
  canvas: HTMLCanvasElement,
  opts: SnowOptions,
  flakes: Flake[],
): Snow | null {
  const gl = canvas.getContext("webgl", {
    alpha: true,
    antialias: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: true,
    powerPreference: "low-power",
  });
  if (!gl) {
    return null;
  }
  const shader = (type: number, src: string) => {
    const s = gl.createShader(type);
    if (!s) {
      return null;
    }
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null;
  };
  const vs = shader(gl.VERTEX_SHADER, VERT);
  const fs = shader(gl.FRAGMENT_SHADER, FRAG);
  const prog = gl.createProgram();
  if (!(vs && fs && prog)) {
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    return null;
  }
  // biome-ignore lint/correctness/useHookAtTopLevel: WebGL, not a React hook.
  gl.useProgram(prog);

  const data = new Float32Array(
    flakes.flatMap((f) => [f.x, f.seed, f.depth, f.speed]),
  );
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "aFlake");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 0, 0);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    sprite("#ffffff"),
  );

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const u = (n: string) => gl.getUniformLocation(prog, n);
  const uTime = u("uTime");
  const uSize = u("uSize");
  const uPx = u("uPx");
  const uColor = u("uColor");
  gl.uniform1i(u("uSprite"), 0);
  gl.uniform1f(u("uPad"), PAD);
  gl.uniform1f(u("uLand"), opts.band ? 1 : 0);

  return loop(
    canvas,
    canvas,
    opts,
    "webgl",
    (t, w, h, px, color) => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(uTime, t);
      gl.uniform2f(uSize, w, h);
      gl.uniform1f(uPx, px);
      gl.uniform3fv(uColor, color);
      gl.drawArrays(gl.POINTS, 0, flakes.length);
    },
    () => {
      gl.deleteBuffer(buf);
      gl.deleteTexture(tex);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    },
  );
}

function tintedSprite(color: [number, number, number]): HTMLCanvasElement {
  const [r, g, b] = color.map((c) => Math.round(c * 255));
  return sprite(`rgb(${r} ${g} ${b})`);
}

function flakeAlpha(depth: number): number {
  return 0.4 + depth * 0.55;
}

// Snow drawn at a random point of its cycle, as if it had been falling for a while.
function snowStart(): number {
  return holidayTime() - Math.random() * 60_000;
}

function createSprites(
  host: HTMLElement,
  opts: SnowOptions,
  flakes: Flake[],
): Snow {
  const sprites = createSnowSprites(
    host,
    flakes.map((f) => ({
      size: flakeSize(f.depth),
      alpha: flakeAlpha(f.depth),
      path: (t, w, h) => flakeAt(f, t, w, h),
    })),
    snowStart(),
    MAX_DPR,
  );
  sprites.paint(tintedSprite(rgb(opts.color)));
  return {
    renderer: "sprites",
    update(next) {
      if (next.color !== undefined) {
        sprites.paint(tintedSprite(rgb(next.color)));
      }
    },
    destroy: sprites.destroy,
  };
}

function create2D(
  canvas: HTMLCanvasElement,
  opts: SnowOptions,
  flakes: Flake[],
): Snow | null {
  const surface = surface2D(canvas);
  if (!surface) {
    return null;
  }
  const { ctx, buffer } = surface;
  let tint = "";
  let img = sprite("#ffffff");
  return loop(
    canvas,
    buffer,
    opts,
    "2d",
    (t, w, h, px, color) => {
      const hex = color.join();
      if (hex !== tint) {
        tint = hex;
        img = tintedSprite(color);
      }
      ctx.setTransform(px, 0, 0, px, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const g = gust(t);
      for (const f of flakes) {
        const [x, y] = flakeAt(f, t, w, h, g);
        const fade = opts.band ? landing(y, h) : 1;
        if (fade <= 0) {
          continue;
        }
        const s = flakeSize(f.depth);
        ctx.globalAlpha = flakeAlpha(f.depth) * fade;
        ctx.drawImage(img, x - s / 2, y - s / 2, s, s);
      }
      ctx.globalAlpha = 1;
    },
    () => {
    },
  );
}

function loop(
  canvas: HTMLCanvasElement,
  buffer: { width: number; height: number },
  initial: SnowOptions,
  renderer: "webgl" | "2d",
  draw: (
    t: number,
    w: number,
    h: number,
    px: number,
    color: [number, number, number],
  ) => void,
  dispose: () => void,
): Snow {
  let opts = initial;
  let color = rgb(opts.color);
  let w = 0;
  let h = 0;
  let px = 1;
  let stop: (() => void) | null = null;
  let last = 0;
  const start = snowStart();

  const paint = (now: number) => {
    last = now;
    if (w > 0 && h > 0) {
      draw((now - start) / 1000, w, h, px, color);
    }
  };
  const tick = (now: number) => {
    if (document.hidden || opts.still) {
      stop?.();
      stop = null;
      return;
    }
    if (now - last >= holidayFrameMs() - 1) {
      paint(now);
    }
  };
  const run = () => {
    if (!(stop || document.hidden || opts.still)) {
      stop = onHolidayFrame(tick);
    }
  };
  const resize = () => {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    px = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    buffer.width = Math.max(1, Math.round(w * px));
    buffer.height = Math.max(1, Math.round(h * px));
    paint(holidayTime());
  };
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  document.addEventListener("visibilitychange", run);
  resize();
  run();

  return {
    renderer,
    update(next) {
      opts = { ...opts, ...next };
      color = rgb(opts.color);
      paint(holidayTime());
      run();
    },
    destroy() {
      stop?.();
      stop = null;
      ro.disconnect();
      document.removeEventListener("visibilitychange", run);
      dispose();
    },
  };
}

export function createSnow(host: HTMLElement, opts: SnowOptions): Snow | null {
  const area =
    (host.clientWidth || window.innerWidth) *
    (host.clientHeight || window.innerHeight);
  const band = opts.band === true;
  const sparse = !band && opts.sparse === true;
  const n = sparse
    ? Math.min(SPARSE_MAX, Math.max(6, Math.round(area * SPARSE_DENSITY)))
    : Math.min(
        MAX_FLAKES,
        Math.max(
          band ? 10 : 24,
          Math.round(area * (band ? BAND_DENSITY : DENSITY)),
        ),
      );
  const mount = () => {
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.cssText = "display:block;width:100%;height:100%";
    host.appendChild(canvas);
    return canvas;
  };
  const wrap = (snow: Snow | null, canvas: HTMLCanvasElement): Snow | null => {
    if (!snow) {
      canvas.remove();
      return null;
    }
    return {
      ...snow,
      destroy: () => {
        snow.destroy();
        canvas.remove();
      },
    };
  };
  if (!opts.software) {
    const canvas = mount();
    const gl = wrap(
      createWebGL(canvas, opts, makeFlakes(n, band, sparse)),
      canvas,
    );
    if (gl) {
      return gl;
    }
  }
  const flakes = makeFlakes(Math.round(n * 0.6), band, sparse);
  if (sparse && !opts.still && compositorSteps()) {
    return createSprites(host, opts, flakes);
  }
  // A canvas keeps the first context type it is asked for, so 2D gets a fresh one.
  const canvas = mount();
  return wrap(create2D(canvas, opts, flakes), canvas);
}
