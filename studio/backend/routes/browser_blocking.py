# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps a page's requests away from listed hosts (utils/browser_blocklists.py), before they leave the web browser.

The sandboxed page has no service worker, so its HTML is cleaned before it is parsed and its scripts' ways to load
something are wrapped. Frames of other sites keep their own requests.
"""

# `blocker` runs in the page shell and, sent along as text, in the page: it may use nothing around it.
BROWSER_BLOCKING_JS = r"""
      const blocker = (cfg) => {
        const block = cfg.block;
        if (!block || !cfg.url) return null;
        // The keys of utils/browser_blocklists.py: CRC-32, then the low bits of Adler-32's first sum.
        const table = Uint32Array.from({ length: 256 }, (_, n) => {
          for (let k = 0; k < 8; k++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
          return n;
        });
        const key = (name) => {
          let crc = -1, sum = 1;
          for (let i = 0; i < name.length; i++) {
            const code = name.charCodeAt(i);
            crc = (crc >>> 8) ^ table[(crc ^ code) & 255];
            sum += code;
          }
          return ((crc ^ -1) >>> 0) * 16 + (sum & 15);
        };
        const unpack = (packed) => {
          const bytes = atob(packed), keys = new Float64Array(bytes.length);
          let count = 0, value = 0, step = 0, scale = 1;
          for (let i = 0; i < bytes.length; i++) {
            const byte = bytes.charCodeAt(i);
            step += (byte & 127) * scale;
            if (byte & 128) { scale *= 128; continue; }
            keys[count++] = value += step;
            step = 0;
            scale = 1;
          }
          return keys.subarray(0, count);
        };
        const holds = (keys, wanted) => {
          let low = 0, high = keys.length - 1;
          while (low <= high) {
            const middle = (low + high) >> 1;
            if (keys[middle] === wanted) return true;
            if (keys[middle] < wanted) low = middle + 1;
            else high = middle - 1;
          }
          return false;
        };
        // The registered name by shape (a.co.uk, a.com). A wrong guess only makes two sites one, which blocks less.
        const site = (host) => {
          const parts = host.split("."), last = parts.length - 1;
          return parts.slice(parts[last]?.length === 2 && last > 1 && parts[last - 1].length <= 3 ? -3 : -2).join(".");
        };
        const own = site(new URL(cfg.url).hostname);
        const kinds = [false, true].filter((harmful) => block.lists[harmful ? "harmful" : "ads"]).map((harmful) => {
          const list = block.lists[harmful ? "harmful" : "ads"];
          const rules = { block: new Set(), blockElsewhere: new Set(), allow: new Set() };
          for (const [host, kind, allow, elsewhere] of block.rules) {
            if (kind === harmful) rules[allow ? "allow" : elsewhere ? "blockElsewhere" : "block"].add(host);
          }
          return { all: unpack(list.all), elsewhere: unpack(list.elsewhere), allowed: unpack(list.allowed), rules };
        });
        const answers = new Map();
        const listed = (host) => {
          if (!host) return false;
          const names = [host];
          if (!/^[\d.]+$|^\[/.test(host)) for (let at = host.indexOf("."); at > 0; at = host.indexOf(".", at + 1)) names.push(host.slice(at + 1));
          const keys = names.map(key), other = site(host) !== own;
          const any = (list, rules) => keys.some((wanted) => holds(list, wanted)) || names.some((name) => rules.has(name));
          return kinds.some(({ all, elsewhere, allowed, rules }) =>
            !any(allowed, rules.allow) && (any(all, rules.block) || (other && any(elsewhere, rules.blockElsewhere))));
        };
        const refuses = (url) => {
          // Cheap first: most addresses a page sets are its own paths, or data: and blob: URLs.
          let host = /^\s*(?:(?:https?|wss?):)?[\\/]{2}(?:[^\\/?#@]*@)?(\[[^\]]*\]|[^\\/?#:]*)/i.exec(url)?.[1].toLowerCase().replace(/\.$/, "");
          if (!host) return false;
          // %61ds.example and names in other scripts, as the browser asks for them.
          if (/[^\w.:[\]-]/.test(host)) try { host = new URL("https://" + host).hostname; } catch {}
          let answer = answers.get(host);
          if (answer === undefined) answers.set(host, (answer = listed(host)));
          return answer;
        };
        // One refused candidate refuses the set: the others are the same picture in other sizes.
        const refusesAny = (srcset) => srcset.split(/[\s,]+/).some(refuses);
        // Nothing is there, so the element gets the error event of a request that failed. Frames would show that error.
        const nowhere = (tag) => (/^i?frame$/i.test(tag) ? "about:blank" : "blob:null/blocked");
        // Some templates write a slash as &#x2F;. Of the named ones only these can be part of an address's host.
        const named = { colon: ":", sol: "/", period: "." };
        const decoded = (value) => !value.includes("&") ? value : value.replace(/&(?:#x([\da-f]{1,6})|#(\d{1,7})|(colon|sol|period));?/gi, (whole, hex, digits, name) => {
          if (name) return named[name] ?? whole;
          const code = hex ? parseInt(hex, 16) : Number(digits);
          return code <= 0x10ffff ? String.fromCodePoint(code) : whole;
        });
        const cleanTag = (tag, name) => tag.replace(/([\s"'/](src|href|srcset)\s*=\s*)("[^"]*"|'[^']*'|[^\s>]+)/gi, (whole, start, attribute, value) => {
          const quote = /^["']/.test(value) ? value[0] : "";
          const refused = attribute.toLowerCase() === "srcset" ? refusesAny : refuses;
          return refused(decoded(quote ? value.slice(1, -1) : value)) ? start + quote + nowhere(name) + quote : whole;
        });
        return {
          refuses,
          refusesAny,
          nowhere,
          clean: (html) => html.replace(/<(script|img|iframe|frame|link|source|video|audio|embed|input)\b(?:[^>"']|"[^"]*"|'[^']*')*>/gi, cleanTag),
        };
      };
"""

# In the page's bootstrap, before any script of the page.
BROWSER_BLOCKED_ELEMENTS_JS = r"""
        if (blocking) {
          const loads = { script: ["src"], img: ["src", "srcset"], iframe: ["src"], link: ["href"], source: ["src", "srcset"], video: ["src"], audio: ["src"], embed: ["src"] };
          // What the page set, which it may read back.
          const asked = { src: new WeakMap(), href: new WeakMap(), srcset: new WeakMap() };
          const guarded = (element, name, value) => {
            const text = String(value);
            asked[name].delete(element);
            if (!(name === "srcset" ? blocking.refusesAny(text) : blocking.refuses(text))) return value;
            asked[name].set(element, text);
            return blocking.nowhere(element.localName);
          };
          for (const [type, name] of [
            [HTMLScriptElement, "src"], [HTMLImageElement, "src"], [HTMLIFrameElement, "src"], [HTMLLinkElement, "href"],
            [HTMLSourceElement, "src"], [HTMLMediaElement, "src"], [HTMLEmbedElement, "src"],
            [HTMLImageElement, "srcset"], [HTMLSourceElement, "srcset"],
          ]) {
            const native = Object.getOwnPropertyDescriptor(type.prototype, name);
            if (!native?.set) continue;
            Object.defineProperty(type.prototype, name, {
              ...native,
              get() { return asked[name].get(this) ?? native.get.call(this); },
              set(value) { native.set.call(this, guarded(this, name, value)); },
            });
          }
          const setAttribute = Element.prototype.setAttribute;
          Element.prototype.setAttribute = function (name, value) {
            const attribute = String(name).toLowerCase();
            return setAttribute.call(this, name, loads[this.localName]?.includes(attribute) ? guarded(this, attribute, value) : value);
          };
          for (const name of ["write", "writeln"]) {
            const native = Document.prototype[name];
            Document.prototype[name] = function (...parts) { return native.apply(this, parts.map((part) => typeof part === "string" ? blocking.clean(part) : part)); };
          }
          const markup = Object.getOwnPropertyDescriptor(Element.prototype, "innerHTML");
          Object.defineProperty(Element.prototype, "innerHTML", {
            ...markup,
            set(value) { markup.set.call(this, typeof value === "string" ? blocking.clean(value) : value); },
          });
          const insert = Element.prototype.insertAdjacentHTML;
          Element.prototype.insertAdjacentHTML = function (place, value) { return insert.call(this, place, typeof value === "string" ? blocking.clean(value) : value); };
          const beacon = Navigator.prototype.sendBeacon;
          if (beacon) Navigator.prototype.sendBeacon = function (url, ...data) { return blocking.refuses(String(url)) || beacon.call(this, url, ...data); };
          for (const name of ["WebSocket", "EventSource"]) {
            if (!window[name]) continue;
            window[name] = new Proxy(window[name], {
              // A name that never resolves, so the page sees a connection that failed.
              construct: (type, [url, ...rest], made) => Reflect.construct(type, [blocking.refuses(String(url)) ? (name === "WebSocket" ? "wss" : "https") + "://blocked.invalid/" : url, ...rest], made),
            });
          }
        }
"""
