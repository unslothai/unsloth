// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Ad, pop-up and redirect hosts the browser panel refuses: EasyList's whole-host rules
//! (`scripts/update_browser_blocklist.py`), enforced by `browser_proxy` for every page request.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

static ENABLED: AtomicBool = AtomicBool::new(true);

struct Lists {
    blocked: HashSet<&'static str>,
    allowed: HashSet<&'static str>,
}

fn lists() -> &'static Lists {
    static LISTS: OnceLock<Lists> = OnceLock::new();
    LISTS.get_or_init(|| parse(include_str!("browser_blocklist.txt")))
}

fn parse(text: &'static str) -> Lists {
    let mut lists = Lists {
        blocked: HashSet::new(),
        allowed: HashSet::new(),
    };
    for line in text.lines().map(str::trim) {
        if let Some(host) = line.strip_prefix("@@") {
            lists.allowed.insert(host);
        } else if !line.is_empty() && !line.starts_with('!') {
            lists.blocked.insert(line);
        }
    }
    lists
}

/// `host` and each parent domain, `a.b.c` then `b.c` then `c`.
fn suffixes(host: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(host), |rest| {
        rest.split_once('.').map(|(_, parent)| parent)
    })
}

fn listed(lists: &Lists, host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    // IP literals have no rules.
    if host.parse::<std::net::IpAddr>().is_ok() || host.starts_with('[') {
        return false;
    }
    !suffixes(&host).any(|name| lists.allowed.contains(name))
        && suffixes(&host).any(|name| lists.blocked.contains(name))
}

pub(crate) fn blocks(host: &str) -> bool {
    ENABLED.load(Ordering::Relaxed) && listed(lists(), host)
}

#[tauri::command]
pub fn browser_adblock_set(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_listed_hosts_and_subdomains_only() {
        let lists = parse("! comment\n@@ok.ads.example\nads.example\nmalvertising.test\n");
        assert!(listed(&lists, "ads.example"));
        assert!(listed(&lists, "cdn.ads.example"));
        assert!(listed(&lists, "MALVERTISING.test."));
        assert!(!listed(&lists, "ok.ads.example"));
        assert!(!listed(&lists, "x.ok.ads.example"));
        assert!(!listed(&lists, "example"));
        assert!(!listed(&lists, "notads.example"));
        assert!(!listed(&lists, "127.0.0.1"));
    }

    #[test]
    fn bundled_list_blocks_ad_servers_not_common_sites() {
        let lists = lists();
        assert!(lists.blocked.len() > 10_000);
        assert!(listed(lists, "doubleclick.net"));
        assert!(listed(lists, "pagead2.googlesyndication.com"));
        for site in [
            "google.com",
            "www.youtube.com",
            "github.com",
            "huggingface.co",
            "unsloth.ai",
            "duckduckgo.com",
            "en.wikipedia.org",
            "accounts.google.com",
        ] {
            assert!(!listed(lists, site), "{site} must load");
        }
    }
}
