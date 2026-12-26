// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "pdfjs-dist/build/pdf.worker.min.mjs";

// Without `isOffscreenCanvasSupported`, PDF.js also drops notes and non-Latin form text, which transfer nothing.
Object.defineProperty(Object.prototype, "_isOffscreenCanvasSupported", { get: () => true, set() {} });
