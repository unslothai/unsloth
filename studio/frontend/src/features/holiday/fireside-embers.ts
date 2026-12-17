// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Fireside's hearth on a 2D canvas filling `host`: a low particle fire along the floor (soft sprites,
 * white-gold at the base cooling to red at the tips), embers rising above it and an occasional crackle.
 */

export type Embers = { destroy: () => void };

type Ember = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  age: number;
  life: number;
  size: number;
  sway: number;
  phase: number;
  spark: boolean;
};

const FPS = 30;
const MAX_DPR = 1.5;
// Steady embers per second, and the most alive at once, so a tall sidebar never turns into a blaze.
const RATE = 4;
const MAX = 34;

// Flame tongues per second and the most alive at once.
const FLAME_RATE = 110;
const FLAME_MAX = 170;
// A flame's colour as it rises: hot base, orange body, red tip, smoke-dark end.
const FLAME_STOPS: [number, number, number][] = [
  [255, 246, 214],
  [255, 214, 120],
  [255, 160, 52],
  [246, 104, 26],
  [196, 52, 14],
  [110, 26, 10],
];
const SPRITE = 64;

type Flame = {
  x: number;
  y: number;
  vy: number;
  age: number;
  life: number;
  r: number;
  seed: number;
};

const rand = (a: number, b: number) => a + Math.random() * (b - a);

// One soft round sprite per colour stop, drawn once; flames are stamped with these.
function sprites(): HTMLCanvasElement[] {
  return FLAME_STOPS.map(([r, g, b]) => {
    const c = document.createElement("canvas");
    c.width = SPRITE;
    c.height = SPRITE;
    const x = c.getContext("2d");
    if (x) {
      const grad = x.createRadialGradient(
        SPRITE / 2,
        SPRITE / 2,
        0,
        SPRITE / 2,
        SPRITE / 2,
        SPRITE / 2,
      );
      grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
      grad.addColorStop(0.4, `rgba(${r},${g},${b},0.55)`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      x.fillStyle = grad;
      x.fillRect(0, 0, SPRITE, SPRITE);
    }
    return c;
  });
}

// Where along the floor the fire burns: a broad bed towards the edge, densest a little in from it.
function bedX(w: number): number {
  const left = w * 0.3;
  const right = w - 6;
  const t = (Math.random() + Math.random() + Math.random()) / 3;
  return left + (right - left) * (0.25 + t * 0.75);
}

// White-gold while fresh, cooling through orange to a dull red as it dies.
function color(t: number): [number, number, number] {
  if (t < 0.25) {
    const k = t / 0.25;
    return [255, 244 - k * 50, 200 - k * 150];
  }
  if (t < 0.65) {
    const k = (t - 0.25) / 0.4;
    return [255, 194 - k * 94, 50 - k * 30];
  }
  const k = (t - 0.65) / 0.35;
  return [255 - k * 90, 100 - k * 70, 20];
}

function ember(w: number, h: number, spark: boolean, x?: number): Ember {
  return {
    // Most rise from near the fire in the corner, a few from across the floor.
    x: x ?? (Math.random() < 0.7 ? w - rand(8, Math.min(70, w)) : rand(0, w)),
    y: h - rand(0, 14),
    vx: spark ? rand(-60, 60) : rand(-6, 6),
    vy: spark ? rand(-150, -80) : rand(-60, -30),
    age: 0,
    life: spark ? rand(0.35, 0.8) : rand(5, 9),
    size: spark ? rand(0.6, 1.1) : rand(0.8, 2),
    sway: rand(4, 14),
    phase: rand(0, Math.PI * 2),
    spark,
  };
}

// Window mode: a few embers drifting up through the whole page, Fireside's stand-in for snow.
const AMBIENT_DENSITY = 1 / 70000;
const AMBIENT_MAX = 22;

function drifter(w: number, h: number, seed: boolean): Ember {
  return {
    x: rand(0, w),
    // At start, scatter through the window so it never opens empty; later, rise from below.
    y: seed ? rand(h * 0.2, h) : h + rand(0, 20),
    vx: rand(-5, 5),
    vy: rand(-34, -14),
    age: 0,
    life: rand(9, 18),
    size: rand(0.7, 1.7),
    sway: rand(8, 22),
    phase: rand(0, Math.PI * 2),
    spark: false,
  };
}

export function createEmbers(
  host: HTMLElement,
  { ambient = false }: { ambient?: boolean } = {},
): Embers | null {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText = "display:block;width:100%;height:100%";
  host.appendChild(canvas);
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    canvas.remove();
    return null;
  }
  let w = 0;
  let h = 0;
  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    w = host.clientWidth;
    h = host.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe(host);

  const stamps = sprites();
  let flames: Flame[] = [];
  let flameCarry = 0;
  let embers: Ember[] = [];
  let carry = 0;
  let nextCrack = rand(1.5, 4);
  let seeded = false;
  let last = performance.now();
  let raf = 0;
  let lastDraw = 0;

  const frame = (now: number) => {
    raf = requestAnimationFrame(frame);
    if (now - lastDraw < 1000 / FPS - 1) {
      return;
    }
    lastDraw = now;
    // A hidden tab or a long stall should not dump a backlog of embers at once.
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;

    if (ambient) {
      const cap = Math.min(
        AMBIENT_MAX,
        Math.max(6, Math.round(w * h * AMBIENT_DENSITY)),
      );
      if (embers.length === 0 && !seeded) {
        seeded = true;
        for (let i = 0; i < cap; i++) {
          const e = drifter(w, h, true);
          e.age = rand(0, e.life * 0.6);
          embers.push(e);
        }
      }
      carry += (cap / 12) * dt;
      while (carry >= 1 && embers.length < cap) {
        embers.push(drifter(w, h, false));
        carry -= 1;
      }
      carry = Math.min(carry, 1);
    } else {
      carry += RATE * dt;
      while (carry >= 1 && embers.length < MAX) {
        embers.push(ember(w, h, false));
        carry -= 1;
      }
      carry = Math.min(carry, 1);
    }
    nextCrack -= dt;
    if (!ambient && nextCrack <= 0) {
      // The crack: a log pops and throws a handful of quick sparks from one spot.
      const x = w - rand(10, Math.min(60, w));
      for (let i = 0, n = Math.round(rand(5, 10)); i < n; i++) {
        embers.push(ember(w, h, true, x + rand(-4, 4)));
      }
      nextCrack = rand(2.5, 6);
    }

    ctx.clearRect(0, 0, w, h);
    // Additive light reads as fire on dark; on a light sidebar it would wash out, so the flames
    // multiply in there (deepening the page to orange) while the embers still glow on top.
    const dark = document.documentElement.classList.contains("dark");

    flameCarry += ambient ? 0 : FLAME_RATE * dt;
    while (flameCarry >= 1 && flames.length < FLAME_MAX) {
      const r = rand(9, 17);
      flames.push({
        x: bedX(w),
        y: h + r * 0.35,
        vy: rand(-62, -38),
        age: 0,
        life: rand(0.55, 1.05),
        r,
        seed: rand(0, 100),
      });
      flameCarry -= 1;
    }
    flameCarry = Math.min(flameCarry, 1);
    // Additive on dark; multiplied into a light sidebar so it deepens it rather than washing out.
    ctx.globalCompositeOperation = dark ? "lighter" : "multiply";
    const time = now / 1000;
    flames = flames.filter((f) => {
      f.age += dt;
      if (f.age >= f.life) {
        return false;
      }
      const t = f.age / f.life;
      // Flames narrow and lick sideways as they rise.
      f.y += f.vy * dt * (1 + t * 0.6);
      const lick =
        Math.sin(time * 7 + f.seed) * 2.2 +
        Math.sin(time * 13 + f.seed * 1.7) * 1.1;
      const size = f.r * (1 - t * 0.85);
      const stop = Math.min(
        FLAME_STOPS.length - 1,
        Math.floor(t * FLAME_STOPS.length),
      );
      ctx.globalAlpha =
        (dark ? 0.32 : 0.3) * Math.min(1, f.age * 10) * (1 - t) ** 0.8;
      ctx.drawImage(
        stamps[stop],
        f.x + lick * t - size,
        f.y - size * 1.25,
        size * 2,
        size * 2.5,
      );
      return true;
    });
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = dark ? "lighter" : "source-over";
    embers = embers.filter((e) => {
      e.age += dt;
      if (e.age >= e.life) {
        return false;
      }
      e.vy *= e.spark ? 0.96 : 0.995;
      e.vx *= 0.97;
      e.x += (e.vx + Math.sin(e.age * 2.2 + e.phase) * e.sway * 0.6) * dt;
      e.y += e.vy * dt;
      const t = e.age / e.life;
      const [r, g, b] = color(t);
      // Fade in fast, flicker, fade out slowly.
      const flicker = 0.75 + 0.25 * Math.sin(e.age * 18 + e.phase);
      const a = Math.min(1, e.age * 6) * (1 - t) ** 1.3 * flicker;
      ctx.fillStyle = `rgba(${r | 0},${g | 0},${b | 0},${a * 0.22})`;
      ctx.beginPath();
      ctx.arc(e.x, e.y, e.size * 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = `rgba(${r | 0},${g | 0},${b | 0},${a})`;
      ctx.beginPath();
      ctx.arc(e.x, e.y, e.size, 0, Math.PI * 2);
      ctx.fill();
      return e.y > -10;
    });
  };
  raf = requestAnimationFrame(frame);

  return {
    destroy: () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      canvas.remove();
    },
  };
}
