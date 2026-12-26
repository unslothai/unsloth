// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A network change (Wi-Fi, VPN) cancels the requests in flight: load the page once more, only while it starts.
(function () {
  var key = "unsloth_reloaded_for_missing_files";
  var starting = true;
  var reloading = false;

  function lost(event) {
    if (!reloading) {
      try {
        if (!starting || sessionStorage.getItem(key)) return;
        sessionStorage.setItem(key, "1");
      } catch (error) {
        return;
      }
      reloading = true;
      location.reload();
    }
    event.preventDefault();
  }

  setTimeout(function () {
    if (reloading) return;
    starting = false;
    try {
      sessionStorage.removeItem(key);
    } catch (error) {}
  }, 30000);
  function inUse() {
    starting = false;
  }
  // Someone who types already uses the page.
  addEventListener("input", inUse, true);
  // Leaving the page also cancels its requests (Firefox, Safari): a reload would undo the click or the user's own reload.
  addEventListener("beforeunload", inUse);
  addEventListener("vite:preloadError", lost);
  // A file the app itself starts with fails its module script or stylesheet. That event does not bubble.
  addEventListener(
    "error",
    function (event) {
      var file = event.target;
      if (file && (file.type === "module" || file.rel === "stylesheet")) lost(event);
    },
    true,
  );
})();
