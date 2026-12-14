// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Ad, pop-up and redirect hosts the browser panel refuses: EasyList's whole-host rules, fetched
//! at startup and cached, enforced by `browser_proxy` for every page request.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Duration;
use tauri::Manager;
use tokio::sync::watch;
use tokio::time::Instant;

const SOURCE: &str = "https://easylist.to/easylist/easylist.txt";
// EasyList's own `Expires`.
const MAX_AGE: Duration = Duration::from_secs(4 * 24 * 60 * 60);
const RETRY: Duration = Duration::from_secs(5 * 60);
// How long pages wait for the first list after launch, so a first launch blocks from its first request.
const FIRST_LIST_WAIT: Duration = Duration::from_secs(10);
// Fewer means the download was not EasyList (a captive portal, say).
const MIN_HOSTS: usize = 10_000;
// Exceptions that only stop element hiding leave network blocking on.
const COSMETIC_ONLY: [&str; 8] = [
    "generichide",
    "elemhide",
    "specifichide",
    "ghide",
    "ehide",
    "shide",
    "content",
    "genericblock",
];

#[derive(Default)]
struct Lists {
    blocked: HashSet<String>,
    allowed: HashSet<String>,
}

static ENABLED: AtomicBool = AtomicBool::new(true);
static LISTS: RwLock<Option<Lists>> = RwLock::new(None);
static FIRST_LIST_BY: Mutex<Option<Instant>> = Mutex::new(None);

/// False while `start` is still getting the first list.
fn settled() -> &'static watch::Sender<bool> {
    static SETTLED: OnceLock<watch::Sender<bool>> = OnceLock::new();
    SETTLED.get_or_init(|| watch::channel(true).0)
}

/// Keeps `||host^` rules (optionally `$popup` / `$document`), which a host name alone can enforce,
/// and `@@||host^` exceptions.
fn parse(text: &str) -> Lists {
    static RULE: OnceLock<regex::Regex> = OnceLock::new();
    let rule = RULE.get_or_init(|| {
        regex::Regex::new(r"^(@@)?\|\|([a-z0-9-]+(?:\.[a-z0-9-]+)+)\^(?:\$(.+))?$").unwrap()
    });
    let mut lists = Lists::default();
    for found in text.lines().filter_map(|line| rule.captures(line.trim())) {
        let options: Vec<&str> = found
            .get(3)
            .map_or("", |m| m.as_str())
            .split(',')
            .filter(|option| !option.is_empty())
            .collect();
        let host = found[2].to_string();
        if found.get(1).is_some() {
            if options.is_empty() || !options.iter().all(|o| COSMETIC_ONLY.contains(o)) {
                lists.allowed.insert(host);
            }
        // `third-party` alone would block the site itself when visited.
        } else if options
            .iter()
            .all(|o| ["popup", "document", "third-party"].contains(o))
            && (options.is_empty() || options.iter().any(|o| *o != "third-party"))
        {
            lists.blocked.insert(host);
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

pub(crate) async fn blocks(host: &str) -> bool {
    if !ENABLED.load(Ordering::Relaxed) {
        return false;
    }
    let mut ready = settled().subscribe();
    let deadline = *FIRST_LIST_BY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(deadline) = deadline {
        let _ = tokio::time::timeout_at(deadline, ready.wait_for(|ready| *ready)).await;
    }
    let lists = LISTS.read().unwrap_or_else(|e| e.into_inner());
    lists.as_ref().is_some_and(|lists| listed(lists, host))
}

#[tauri::command]
pub fn browser_adblock_set(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

fn load(text: &str) -> bool {
    let lists = parse(text);
    let usable = lists.blocked.len() >= MIN_HOSTS;
    if usable {
        *LISTS.write().unwrap_or_else(|e| e.into_inner()) = Some(lists);
    }
    usable
}

async fn fetch() -> Result<String, reqwest::Error> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;
    let response = client.get(SOURCE).send().await?.error_for_status()?;
    response.text().await
}

fn await_first_list() {
    *FIRST_LIST_BY.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Instant::now() + FIRST_LIST_WAIT);
    settled().send_replace(false);
}

/// Blocks from the cached list at once, then replaces it whenever it is missing or stale.
pub fn start(app: &tauri::AppHandle) {
    let Ok(dir) = app.path().app_cache_dir() else {
        return;
    };
    await_first_list();
    tauri::async_runtime::spawn(async move {
        let path = dir.join("easylist.txt");
        let mut have = tokio::fs::read_to_string(&path)
            .await
            .is_ok_and(|text| load(&text));
        if have {
            settled().send_replace(true);
        }
        loop {
            let fresh_for = std::fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .and_then(|age| MAX_AGE.checked_sub(age));
            if let Some(left) = fresh_for.filter(|left| have && !left.is_zero()) {
                tokio::time::sleep(left).await;
                continue;
            }
            match fetch().await {
                Ok(text) if load(&text) => {
                    have = true;
                    settled().send_replace(true);
                    // Renamed into place, so a cut-off write is never read as the list.
                    let partial = dir.join("easylist.txt.part");
                    let _ = tokio::fs::create_dir_all(&dir).await;
                    if tokio::fs::write(&partial, text).await.is_ok() {
                        let _ = tokio::fs::rename(&partial, &path).await;
                    }
                    tokio::time::sleep(MAX_AGE).await;
                    continue;
                }
                Ok(_) => log::warn!("Ad block list from {SOURCE} was not usable"),
                Err(error) => log::warn!("Ad block list download failed: {error}"),
            }
            settled().send_replace(true);
            tokio::time::sleep(RETRY).await;
        }
    });
}

#[cfg(test)]
pub(crate) fn block_for_test(hosts: &[&str]) {
    let blocked = hosts.iter().map(|host| host.to_string()).collect();
    *LISTS.write().unwrap() = Some(Lists {
        blocked,
        allowed: HashSet::new(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_whole_host_rules_only() {
        let lists = parse(
            "[Adblock Plus 2.0]\n! comment\n||ads.example^\n||popup.example^$popup\n\
             ||doc.example^$document,popup\n||site.example^$third-party\n\
             ||scoped.example^$domain=a.example\n||path.example/ad.js\n##.ad-banner\n\
             @@||ok.ads.example^\n@@||hide.ads.example^$generichide\n\
             @@||scoped.ads.example^$domain=a.example\n",
        );
        let mut blocked: Vec<_> = lists.blocked.iter().map(String::as_str).collect();
        blocked.sort();
        assert_eq!(blocked, ["ads.example", "doc.example", "popup.example"]);
        let mut allowed: Vec<_> = lists.allowed.iter().map(String::as_str).collect();
        allowed.sort();
        assert_eq!(allowed, ["ok.ads.example", "scoped.ads.example"]);
    }

    #[test]
    fn blocks_listed_hosts_and_subdomains_only() {
        let lists = parse("@@||ok.ads.example^\n||ads.example^\n||malvertising.test^\n");
        assert!(listed(&lists, "ads.example"));
        assert!(listed(&lists, "cdn.ads.example"));
        assert!(listed(&lists, "MALVERTISING.test."));
        assert!(!listed(&lists, "ok.ads.example"));
        assert!(!listed(&lists, "x.ok.ads.example"));
        assert!(!listed(&lists, "example"));
        assert!(!listed(&lists, "notads.example"));
        assert!(!listed(&lists, "127.0.0.1"));
    }

    #[tokio::test(start_paused = true)]
    async fn pages_share_one_wait_for_the_first_list() {
        await_first_list();
        let first = tokio::spawn(blocks("ads.example"));
        tokio::time::sleep(FIRST_LIST_WAIT / 2).await;
        assert!(!first.is_finished());
        let later = tokio::spawn(blocks("ads.example"));
        tokio::time::sleep(FIRST_LIST_WAIT / 2 + Duration::from_millis(1)).await;
        assert!(first.is_finished());
        assert!(later.is_finished());
        let after = tokio::spawn(blocks("ads.example"));
        tokio::task::yield_now().await;
        assert!(after.is_finished());
        settled().send_replace(true);
        *FIRST_LIST_BY.lock().unwrap() = None;
    }

    #[test]
    fn a_download_that_is_not_the_list_is_ignored() {
        assert!(!load("<html>Sign in to this network</html>"));
    }
}
