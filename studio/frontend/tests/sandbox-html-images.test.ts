// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { embedSandboxImages } from "../src/components/assistant-ui/sandbox-html-images.ts";

const target = { sessionId: "chat/1", file: "report/index.html" };
const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
const png = () =>
  new Response(PNG, {
    headers: { "Content-Type": "image/png", "Content-Length": "4" },
  });

test("nested image paths use the originating session and directory, leaving markup intact", async () => {
  const calls: string[] = [];
  const script = '<script>const s = "<img src=script.png>"</script>';
  const result = await embedSandboxImages(
    `${script}<IMG SRC="./campaigns/sq.png?v=1"><img src=wide%20photo.png><img src="campaigns/sq.png">`,
    target,
    async (path) => {
      calls.push(String(path));
      return png();
    },
  );
  assert.deepEqual(calls, [
    "/api/inference/sandbox/_/report/campaigns/sq.png?session=chat%2F1",
    "/api/inference/sandbox/_/report/wide%20photo.png?session=chat%2F1",
  ]);
  const src = 'src="data:image/png;base64,iVBORw=="';
  assert.equal(result, `${script}<IMG ${src}><img ${src}><img ${src}>`);
});

test("no requests for absolute, active, malformed or escaping references", async () => {
  const paths = [
    "https://example.org/img.png",
    "//host/x.jpg",
    "/a.png",
    "file:x.jpg",
    "data:image/png;base64,AA==",
    "../x.png",
    "%2e%2e/x.png",
    "a%2Fb.png",
    "a%5Cb.png",
    "%252e%252e/x.png",
    "%zz.png",
    "test.svg",
    "&#46;./private.png",
    "blob:abc.png",
  ];
  let calls = 0;
  for (const html of [
    paths.map((p) => `<img src="${p}">`).join(""),
    '<img src="x.jpg"><base href="https://example.org/">',
  ]) {
    assert.equal(
      await embedSandboxImages(html, target, async () => {
        calls++;
        return png();
      }),
      html,
    );
  }
  for (const file of ["../up/index.html", "./index.html"]) {
    const html = '<img src="x.png">';
    assert.equal(await embedSandboxImages(html, { sessionId: "s", file }, async () => (calls++, png())), html);
  }
  assert.equal(calls, 0);
});

test("a page asks for its images as the side that wrote it, and names a later one", async () => {
  const later: string[] = [];
  const calls: string[] = [];
  await embedSandboxImages(
    "<img src=kept.png><img src=big.png>",
    { sessionId: "project-p1@0\u0000left", file: "index.html" },
    async (path) => {
      calls.push(String(path));
      const response = png();
      if (String(path).includes("big")) response.headers.set("X-Unsloth-File-Changed", "1");
      return response;
    },
    { onLaterVersion: (name) => later.push(name) },
  );
  assert.deepEqual(calls, ["kept", "big"].map((name) => `/api/inference/sandbox/project-p1%400/${name}.png?chat=left`));
  assert.deepEqual(later, ["big.png"]);
});

test("missing, oversized and non-image responses leave their references alone", async () => {
  const failures = "<img src=a.png><img src=b.png><img src=c.png><img src=e.png><img src=f.png><img src=g.png>";
  let readText = false;
  const result = await embedSandboxImages(
    `${failures}<img src=d.png>`,
    target,
    async (path) => {
      if (String(path).includes("a.png")) {
        throw new Error("missing");
      }
      if (String(path).includes("b.png")) {
        // A type that is not an embeddable image is not downloaded.
        return {
          ok: true,
          headers: new Headers({ "Content-Type": "text/plain", "Content-Length": "4" }),
          body: { cancel: async () => {} },
          arrayBuffer: async () => ((readText = true), PNG.slice().buffer),
        } as unknown as Response;
      }
      if (String(path).includes("g.png")) {
        // A file named .png (or a link to one) whose bytes are not a PNG.
        return new Response("KEY=secret", { headers: { "Content-Type": "image/png", "Content-Length": "10" } });
      }
      if (String(path).includes("e.png")) {
        return new Response(PNG, { status: 404, headers: { "Content-Type": "image/png", "Content-Length": "4" } });
      }
      if (String(path).includes("f.png")) {
        return new Response("", { headers: { "Content-Type": "image/png", "Content-Length": "0" } });
      }
      if (String(path).includes("c.png")) {
        return new Response(null, {
          headers: {
            "Content-Type": "image/png",
            "Content-Length": "999999999",
          },
        });
      }
      return png();
    },
  );
  assert.equal(result, `${failures}<img src="data:image/png;base64,iVBORw==">`);
  assert.equal(readText, false);
});

test("cancelling the preview stops queued image reads", async () => {
  const controller = new AbortController();
  const html = Array.from(
    { length: 10 },
    (_, i) => `<img src="${i}.png">`,
  ).join("");
  const calls: RequestInit[] = [];
  await embedSandboxImages(
    html,
    target,
    (_, options) => {
      calls.push(options ?? {});
      controller.abort();
      return Promise.reject(new Error("aborted"));
    },
    { signal: controller.signal },
  );
  assert.equal(calls.length, 1);
  assert.equal(calls[0].signal?.aborted, true);
});

test("the byte budget counts every reference and skips reads it cannot afford", async () => {
  const read: string[] = [];
  // Response drops a Content-Length that disagrees with its body, so stub one.
  const image = (name: string, length: number) =>
    ({
      ok: true,
      headers: new Headers({ "Content-Type": "image/png", "Content-Length": String(length) }),
      body: { cancel: async () => {} },
      arrayBuffer: async () => (read.push(name), PNG.slice().buffer),
    }) as unknown as Response;
  const result = await embedSandboxImages(
    "<img src=big.png><img src=big.png><img src=short.png><img src=ok.png>",
    target,
    async (path) => {
      const name = /(\w+)\.png/.exec(String(path))![1];
      return image(name, name === "big" ? 25 * 1024 * 1024 : name === "short" ? 5 : 4);
    },
  );
  assert.equal(result, '<img src=big.png><img src=big.png><img src=short.png><img src="data:image/png;base64,iVBORw==">');
  assert.deepEqual(read.sort(), ["ok", "short"]);

  read.length = 0;
  const html = "<img src=ok.png><img src=short.png>";
  const fetchSmall = async (path: RequestInfo | URL) => image(/(\w+)\.png/.exec(String(path))![1], 4);
  assert.equal(await embedSandboxImages(html, target, fetchSmall, { maxBytes: 2 }), html);
  assert.deepEqual(read, []);
  // A budget above the cap is still capped: two 30 MiB images cannot both fit in 48 MiB.
  const huge = async (path: RequestInfo | URL) => image(/(\w+)\.png/.exec(String(path))![1], 30 * 1024 * 1024);
  await embedSandboxImages("<img src=x.png><img src=y.png>", target, huge, { maxBytes: Infinity });
  assert.equal(read.length, 1);
  assert.equal(await embedSandboxImages("<img/src=ok.png>", target, async () => image("ok", 4)), '<img/src="data:image/png;base64,iVBORw==">');
});

test("at most 256 distinct images are read", async () => {
  let calls = 0;
  const html = Array.from({ length: 300 }, (_, i) => `<img src="${i}.png">`).join("");
  await embedSandboxImages(html, target, async () => (calls++, png()));
  assert.equal(calls, 256);
});

test("images still pending at the deadline are left alone and the rest embed", { timeout: 5000 }, async () => {
  let slowSignal: AbortSignal | null | undefined;
  const result = await embedSandboxImages(
    "<img src=slow.png><img src=fast.png>",
    target,
    // Never settles, even on abort, like a fetch stuck in a token refresh.
    (path, init) => {
      if (!String(path).includes("slow")) return Promise.resolve(png());
      slowSignal = init?.signal;
      return new Promise(() => {});
    },
    { deadlineMs: 20 },
  );
  assert.equal(result, '<img src=slow.png><img src="data:image/png;base64,iVBORw==">');
  assert.equal(slowSignal?.aborted, true);

  // One that answers after the deadline is not read.
  let readLate = false;
  const lateResponse = {
    ok: true,
    headers: png().headers,
    arrayBuffer: async () => ((readLate = true), PNG.slice().buffer),
  } as unknown as Response;
  let answer = (_: Response) => {};
  await embedSandboxImages("<img src=late.png>", target, () => new Promise((resolve) => (answer = resolve)), { deadlineMs: 20 });
  answer(lateResponse);
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(readLate, false);
});

test("a preview cancelled before its images are read fetches none", async () => {
  let calls = 0;
  const controller = new AbortController();
  controller.abort();
  await embedSandboxImages("<img src=a.png>", target, async () => (calls++, png()), { signal: controller.signal });
  assert.equal(calls, 0);
});
