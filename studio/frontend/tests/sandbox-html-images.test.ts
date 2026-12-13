// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { embedSandboxImages } from "../src/components/assistant-ui/sandbox-html-images.ts";

const target = { sessionId: "chat/1", file: "report/index.html" };
const png = () =>
  new Response("png", {
    headers: { "Content-Type": "image/png", "Content-Length": "3" },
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
  const src = 'src="data:image/png;base64,cG5n"';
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
  assert.equal(calls, 0);
});

test("missing, oversized and non-image responses leave their references alone", async () => {
  const failures = "<img src=a.png><img src=b.png><img src=c.png>";
  const result = await embedSandboxImages(
    `${failures}<img src=d.png>`,
    target,
    async (path) => {
      if (String(path).includes("a.png")) {
        throw new Error("missing");
      }
      if (String(path).includes("b.png")) {
        return new Response("oops", { headers: { "Content-Length": "4" } });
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
  assert.equal(result, `${failures}<img src="data:image/png;base64,cG5n">`);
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
    controller.signal,
  );
  assert.equal(calls.length, 1);
  assert.equal(calls[0].signal, controller.signal);
});
