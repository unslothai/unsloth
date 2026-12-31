// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  MAX_UPLOAD_DATA_URL_LENGTH,
  MAX_UPLOAD_IMAGE_SIDE,
  fitImageDataUrl,
  fitOutputType,
  fitWithinMaxSide,
  referenceUploadSide,
} from "../src/lib/image-fit.ts";

class Reader {
  result = "";
  onload = () => undefined;
  readAsDataURL(blob: { url: string }) {
    this.result = blob.url;
    queueMicrotask(() => this.onload());
  }
}

test("the upload cap matches the backend decode limit", () => {
  const backend = readFileSync(
    new URL("../../backend/core/inference/diffusion.py", import.meta.url),
    "utf8",
  );
  const match = /def decode_b64_image\([\s\S]*?max_side: int = (\d+)/.exec(backend);
  assert.ok(match, "decode_b64_image max_side default not found");
  assert.equal(MAX_UPLOAD_IMAGE_SIDE, Number(match[1]));
});

test("a 24MP iPhone photo is scaled to fit at the same aspect", () => {
  assert.deepEqual(fitWithinMaxSide(5712, 4284, 4096), { width: 4096, height: 3072 });
  assert.deepEqual(fitWithinMaxSide(4284, 5712, 4096), { width: 3072, height: 4096 });
  assert.deepEqual(fitWithinMaxSide(8064, 6048, 4096), { width: 4096, height: 3072 });
});

test("images that already fit are left alone, so a second pass is a no-op", () => {
  assert.equal(fitWithinMaxSide(4032, 3024, 4096), null);
  assert.equal(fitWithinMaxSide(4096, 4096, 4096), null);
  const once = fitWithinMaxSide(9999, 7777, 4096);
  assert.ok(once);
  assert.equal(fitWithinMaxSide(once.width, once.height, 4096), null);
});

test("extreme aspects never round to zero or past the cap", () => {
  assert.deepEqual(fitWithinMaxSide(20000, 3, 4096), { width: 4096, height: 1 });
  assert.equal(fitWithinMaxSide(0, 5000, 4096), null);
});

test("only JPEG sources are re-encoded as JPEG", () => {
  assert.equal(fitOutputType("data:image/jpeg;base64,AAAA"), "image/jpeg");
  assert.equal(fitOutputType("data:image/png;base64,AAAA"), "image/png");
  assert.equal(fitOutputType("data:image/webp;base64,AAAA"), "image/png");
  assert.equal(fitOutputType("data:image/gif;base64,AAAA"), "image/png");
});

test("a picture for someone else is drawn again even when it fits, so its file details stay here", async () => {
  const page = globalThis as unknown as Record<string, unknown>;
  const before = { Image: page.Image, document: page.document, FileReader: page.FileReader };
  page.FileReader = Reader;
  page.Image = class {
    naturalWidth = 640;
    naturalHeight = 480;
    onload = () => undefined;
    set src(_: string) {
      queueMicrotask(() => this.onload());
    }
  };
  page.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({ drawImage: () => undefined }),
      toBlob(done: (blob: object) => void, type: string) {
        done({ url: `data:${type};base64,${this.width}x${this.height}` });
      },
    }),
  };
  try {
    const photo = "data:image/jpeg;base64,GPS";
    assert.equal(await fitImageDataUrl(photo, 1024), photo);
    assert.equal(await fitImageDataUrl(photo, 1024, true), "data:image/jpeg;base64,640x480");
    assert.equal(await fitImageDataUrl(photo, 1024, { width: 640, height: 472 }), "data:image/jpeg;base64,640x472");
  } finally {
    Object.assign(page, before);
  }
});

type Encoded = Partial<Record<"image/png" | "image/jpeg" | "image/webp", string>>;

async function onPage(size: [number, number], encoded: Encoded, run: (filled: string[]) => Promise<void>) {
  const page = globalThis as unknown as Record<string, unknown>;
  const before = { Image: page.Image, document: page.document, FileReader: page.FileReader };
  page.FileReader = Reader;
  const filled: string[] = [];
  page.Image = class {
    naturalWidth = size[0];
    naturalHeight = size[1];
    onload = () => undefined;
    set src(_: string) {
      queueMicrotask(() => this.onload());
    }
  };
  page.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({
        drawImage: () => undefined,
        fillStyle: "",
        fillRect() {
          filled.push(this.fillStyle);
        },
      }),
      toBlob(done: (blob: object | null) => void, type: keyof Encoded) {
        const start = encoded[type] ?? encoded["image/png"];
        done(start ? { url: `${start}${this.width}x${this.height}` } : null);
      },
    }),
  };
  try {
    await run(filled);
  } finally {
    Object.assign(page, before);
  }
}

const PNG = "data:image/png;base64,";
const pngOf = (length: number) => PNG + "A".repeat(length - PNG.length);

test("a photo that fits 4096 px but not the request is sent as WebP at its own size", async () => {
  const over = pngOf(MAX_UPLOAD_DATA_URL_LENGTH + 1);
  await onPage([4032, 3024], { "image/png": over, "image/webp": "data:image/webp;base64," }, async (filled) => {
    const fits = pngOf(MAX_UPLOAD_DATA_URL_LENGTH);
    assert.ok((await fitImageDataUrl(fits, MAX_UPLOAD_IMAGE_SIDE)) === fits, "a photo at the limit goes as it is");
    for (const side of [MAX_UPLOAD_IMAGE_SIDE, Infinity])
      assert.equal(await fitImageDataUrl(over, side), "data:image/webp;base64,4032x3024");
    assert.deepEqual(filled, []);
  });
});

test("Safari writes no WebP, so such a photo is sent as JPEG on white", async () => {
  const over = pngOf(MAX_UPLOAD_DATA_URL_LENGTH + 1);
  await onPage([4032, 3024], { "image/png": over, "image/jpeg": "data:image/jpeg;base64," }, async (filled) => {
    assert.equal(await fitImageDataUrl(over, MAX_UPLOAD_IMAGE_SIDE), "data:image/jpeg;base64,4032x3024");
    assert.deepEqual(filled, ["#fff"]);
  });
});

test("a format the server cannot open is sent as PNG, every other file as it is", async () => {
  await onPage([640, 480], { "image/png": PNG }, async () => {
    for (const type of ["svg+xml", "heic", "heif"])
      assert.equal(await fitImageDataUrl(`data:image/${type};base64,AAAA`, 1024), `${PNG}640x480`, type);
    for (const type of ["png", "jpeg", "webp", "gif", "avif", "bmp"]) {
      const file = `data:image/${type};base64,AAAA`;
      assert.equal(await fitImageDataUrl(file, 1024), file);
    }
  });
});

test("a photo the browser cannot write again is sent as it is", async () => {
  await onPage([9000, 9000], {}, async () => {
    const photo = "data:image/jpeg;base64,AAAA";
    assert.equal(await fitImageDataUrl(photo, 1024), photo);
  });
});

test("the length cap matches the backend's picture fields", () => {
  const models = readFileSync(new URL("../../backend/models/inference.py", import.meta.url), "utf8");
  const match = /first_frame: Optional\[str\] = Field\([\s\S]*?max_length = ([\d* ]+),/.exec(models);
  assert.ok(match, "first_frame max_length not found");
  const cap = match[1].split("*").reduce((product, factor) => product * Number(factor), 1);
  assert.equal(MAX_UPLOAD_DATA_URL_LENGTH, cap);
});

test("a picture that neither the browser nor the server can open is refused, not handed on", async () => {
  const page = globalThis as unknown as Record<string, unknown>;
  const before = page.Image;
  page.Image = class {
    onerror = () => undefined;
    set src(_: string) {
      queueMicrotask(() => this.onerror());
    }
  };
  try {
    for (const type of ["heic", "heif", "svg+xml", "jpeg", "png", "webp", "gif"])
      await assert.rejects(fitImageDataUrl(`data:image/${type};base64,AAAA`, 1024), /JPEG or PNG/, type);
    for (const type of ["tiff", "avif", "bmp"]) {
      const file = `data:image/${type};base64,AAAA`;
      assert.equal(await fitImageDataUrl(file, 1024), file, `the server may open ${type}`);
    }
  } finally {
    page.Image = before;
  }
});

test("a reference picture is shrunk only when the server would refuse its size", async () => {
  const backend = readFileSync(new URL("../../backend/core/inference/video_minimax_h3.py", import.meta.url), "utf8");
  assert.match(backend, /H3_REF_IMAGE_SOURCE_MAX_SIDE = 8192\nH3_REF_IMAGE_SOURCE_MAX_PIXELS = 32_000_000\n/);
  const fit = (w: number, h: number) => fitWithinMaxSide(w, h, referenceUploadSide(w, h));
  for (const [w, h] of [[5712, 4284], [8000, 4000], [8192, 3000]]) assert.equal(fit(w, h), null);
  assert.deepEqual(fit(8064, 6048), { width: 4096, height: 3072 });
  assert.deepEqual(fit(9000, 3000), { width: 4096, height: 1365 });
  await onPage([8064, 6048], { "image/jpeg": "data:image/jpeg;base64," }, async () => {
    const photo = "data:image/jpeg;base64,AAAA";
    assert.equal(await fitImageDataUrl(photo, referenceUploadSide), "data:image/jpeg;base64,4096x3072");
  });
});
