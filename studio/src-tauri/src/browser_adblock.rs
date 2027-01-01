// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Ad, tracker and malware hosts from public lists, enforced by `browser_proxy` for every page request.

use crate::portable::DesktopPaths;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once, OnceLock, RwLock};
use std::time::Duration;
use tauri::Manager;
use tokio::sync::watch;
use tokio::time::Instant;

struct Source {
    file: &'static str,
    url: &'static str,
    /// Fewer means the download was not the list (a captive portal, say).
    min_hosts: usize,
    max_age: Duration,
    /// Its hosts are also sites people open, so they are refused on other sites' pages only.
    third_party: bool,
    /// An exception of the ad lists must not let these hosts through.
    harmful: bool,
}

const HOUR: Duration = Duration::from_secs(60 * 60);
const SOURCES: [Source; 6] = [
    Source {
        file: "easylist.txt",
        url: "https://easylist.to/easylist/easylist.txt",
        min_hosts: 10_000,
        max_age: HOUR.saturating_mul(4 * 24),
        third_party: false,
        harmful: false,
    },
    Source {
        file: "easyprivacy.txt",
        url: "https://easylist.to/easylist/easyprivacy.txt",
        min_hosts: 10_000,
        max_age: HOUR.saturating_mul(4 * 24),
        third_party: false,
        harmful: false,
    },
    Source {
        file: "peter-lowe.txt",
        url: "https://pgl.yoyo.org/adservers/serverlist.php?hostformat=adblockplus&showintro=0&mimetype=plaintext",
        min_hosts: 1_000,
        max_age: HOUR.saturating_mul(4 * 24),
        third_party: true,
        harmful: false,
    },
    Source {
        file: "ublock-badware.txt",
        url: "https://ublockorigin.github.io/uAssets/filters/badware.txt",
        min_hosts: 500,
        max_age: HOUR.saturating_mul(4 * 24),
        third_party: false,
        harmful: true,
    },
    Source {
        file: "urlhaus.txt",
        url: "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-agh-online.txt",
        min_hosts: 100,
        max_age: HOUR.saturating_mul(12),
        third_party: false,
        harmful: true,
    },
    Source {
        file: "phishing.txt",
        url: "https://malware-filter.gitlab.io/malware-filter/phishing-filter-agh.txt",
        min_hosts: 1_000,
        max_age: HOUR.saturating_mul(12),
        third_party: false,
        harmful: true,
    },
];
const MAX_BYTES: usize = 16 * 1024 * 1024;
const RETRY: Duration = Duration::from_secs(5 * 60);
// Pages wait this long for the first lists, so a first launch blocks from its first request.
const FIRST_LIST_WAIT: Duration = Duration::from_secs(3);
// A page the reader is opening connects before it is the tab's address.
const OPENING_FOR: Duration = Duration::from_secs(30);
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

// Sites show "Disable your adblocker" when these are refused, so they are allowed; the ads that fill them stay refused.
const BAIT: [&str; 2] = ["tpc.googlesyndication.com", "img.3lift.com"];

const THIRD_PARTY: [&str; 2] = ["third-party", "3p"];
const WHOLE_PAGE: [&str; 4] = ["popup", "document", "doc", "all"];
// `$document,popup` is skipped on purpose: EasyList has it only for ad loaders (html-load.com), and without their script
// Tom's Guide, PC Gamer and others replace the page with "Please allow ads on this site".
const PAGES_ONLY: [&str; 2] = ["document", "popup"];

#[derive(Default, PartialEq)]
struct Scope {
    third_party: bool,
    on: Vec<String>,
    off: Vec<String>,
}

#[derive(Default)]
struct Rules {
    everywhere: HashSet<String>,
    scoped: HashMap<String, Vec<Scope>>,
}

#[derive(Default)]
struct List {
    harmful: bool,
    blocked: Rules,
    allowed: Rules,
}

/// The pages open now, as a request's own page is not known to the proxy.
struct Pages<'a> {
    open: &'a [String],
    opening: bool,
}

/// Indexed by `harmful`.
static ON: [AtomicBool; 2] = [AtomicBool::new(true), AtomicBool::new(true)];
static LISTS: RwLock<[Option<List>; SOURCES.len()]> = RwLock::new([const { None }; SOURCES.len()]);
static FIRST_LIST_BY: Mutex<Option<Instant>> = Mutex::new(None);
static OPENING: Mutex<VecDeque<(String, Instant)>> = Mutex::new(VecDeque::new());
static APP: OnceLock<(tauri::AppHandle, PathBuf)> = OnceLock::new();

fn settled() -> &'static watch::Sender<usize> {
    static SETTLED: OnceLock<watch::Sender<usize>> = OnceLock::new();
    SETTLED.get_or_init(|| watch::channel(SOURCES.len()).0)
}

/// Only rules a host name alone can enforce. An exception for one file on named sites (a video player's ad
/// script, say) lets the whole host pass there.
fn parse(text: &str, third_party: bool) -> List {
    static RULE: OnceLock<regex::Regex> = OnceLock::new();
    let rule = RULE.get_or_init(|| {
        regex::Regex::new(r"^(@@)?\|\|([a-z0-9-]+(?:\.[a-z0-9-]+)+)(\^|[/^][^$]+)(?:\$(.+))?$")
            .unwrap()
    });
    let mut list = List::default();
    for found in text.lines().filter_map(|line| rule.captures(line.trim())) {
        let mut scope = Scope {
            third_party,
            ..Scope::default()
        };
        let mut options: Vec<&str> = Vec::new();
        for option in found.get(4).map_or("", |m| m.as_str()).split(',') {
            let sites = option
                .strip_prefix("domain=")
                .or_else(|| option.strip_prefix("from="));
            match sites {
                Some(sites) => {
                    for site in sites.split('|') {
                        match site.strip_prefix('~') {
                            Some(site) => scope.off.push(site.to_string()),
                            None => scope.on.push(site.to_string()),
                        }
                    }
                }
                None if !option.is_empty() => options.push(option),
                None => {}
            }
        }
        let exception = found.get(1).is_some();
        if &found[3] != "^" && !(exception && !scope.on.is_empty()) {
            continue;
        }
        let rules = if exception {
            if !options.is_empty() && options.iter().all(|o| COSMETIC_ONLY.contains(o)) {
                continue;
            }
            scope.third_party = false;
            &mut list.allowed
        } else {
            let away = |option: &&str| THIRD_PARTY.contains(option);
            let pages_only = PAGES_ONLY.iter().all(|o| options.contains(o))
                && options.iter().all(|o| PAGES_ONLY.contains(o));
            if pages_only || !options.iter().all(|o| away(o) || WHOLE_PAGE.contains(o)) {
                continue;
            }
            // A page of its own (`popup`, `document`) is refused wherever it opens.
            scope.third_party |= !options.is_empty() && options.iter().all(away);
            &mut list.blocked
        };
        let host = found[2].to_string();
        if scope == Scope::default() {
            rules.everywhere.insert(host);
        } else {
            rules.scoped.entry(host).or_default().push(scope);
        }
    }
    list
}

fn suffixes(host: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(host), |rest| {
        rest.split_once('.').map(|(_, parent)| parent)
    })
}

/// The registered name by shape (`a.co.uk`, `a.com`). A wrong guess only makes two sites one, which blocks less.
fn site(host: &str) -> &str {
    let dots: Vec<usize> = host.rmatch_indices('.').map(|(at, _)| at).collect();
    let country = dots
        .first()
        .is_some_and(|last| host.len() - last == 3 && dots.len() > 1 && last - dots[1] <= 4);
    dots.get(if country { 2 } else { 1 })
        .map_or(host, |at| &host[at + 1..])
}

impl Scope {
    fn holds(&self, host: &str, pages: &Pages) -> bool {
        let open_under = |sites: &[String]| {
            pages
                .open
                .iter()
                .any(|page| suffixes(page).any(|name| sites.iter().any(|site| site == name)))
        };
        (self.on.is_empty() || open_under(&self.on))
            && !open_under(&self.off)
            && !(self.third_party
                && (pages.opening || pages.open.iter().any(|page| site(page) == site(host))))
    }
}

impl Rules {
    fn name(&self, host: &str, pages: &Pages) -> bool {
        suffixes(host).any(|name| {
            self.everywhere.contains(name)
                || self
                    .scoped
                    .get(name)
                    .is_some_and(|scopes| scopes.iter().any(|scope| scope.holds(host, pages)))
        })
    }
}

fn listed(lists: &[Option<List>], host: &str, pages: &Pages, on: [bool; 2]) -> bool {
    let host = host.trim_end_matches('.');
    if host.starts_with('[') {
        return false;
    }
    if host.parse::<std::net::IpAddr>().is_ok() {
        return lists
            .iter()
            .flatten()
            .any(|list| on[list.harmful as usize] && list.blocked.everywhere.contains(host));
    }
    [false, true].into_iter().any(|harmful| {
        let mut of_kind = lists
            .iter()
            .flatten()
            .filter(|list| list.harmful == harmful);
        on[harmful as usize]
            && (harmful || !BAIT.contains(&host))
            && !of_kind.clone().any(|list| list.allowed.name(host, pages))
            && of_kind.any(|list| list.blocked.name(host, pages))
    })
}

/// A page is about to load in a tab: its host may be refused on other sites, but not here.
pub(crate) fn opening(url: &url::Url) {
    let Some(host) = url.host_str() else { return };
    let mut opening = OPENING.lock().unwrap_or_else(|e| e.into_inner());
    opening.retain(|(name, at)| name != host && at.elapsed() < OPENING_FOR);
    opening.push_back((host.to_string(), Instant::now()));
}

fn is_opening(host: &str) -> bool {
    let opening = OPENING.lock().unwrap_or_else(|e| e.into_inner());
    opening
        .iter()
        .any(|(name, at)| name == host && at.elapsed() < OPENING_FOR)
}

pub(crate) async fn blocks(host: &str) -> bool {
    let on = [0, 1].map(|kind| ON[kind].load(Ordering::Relaxed));
    if on == [false; 2] {
        return false;
    }
    // Started by the first page, so no list is fetched unless pages are opened with blocking on.
    if let Some((_, dir)) = APP.get() {
        static STARTED: Once = Once::new();
        STARTED.call_once(|| {
            await_first_lists();
            for at in 0..SOURCES.len() {
                tauri::async_runtime::spawn(keep_fresh(at, dir.clone()));
            }
        });
    }
    let mut ready = settled().subscribe();
    let deadline = *FIRST_LIST_BY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(deadline) = deadline {
        let all = |settled: &usize| *settled >= SOURCES.len();
        let _ = tokio::time::timeout_at(deadline, ready.wait_for(all)).await;
    }
    let host = host.to_ascii_lowercase();
    let open = APP
        .get()
        .map_or_else(Vec::new, |(app, _)| crate::browser_webview::open_hosts(app));
    let pages = Pages {
        open: &open,
        opening: is_opening(&host),
    };
    let lists = LISTS.read().unwrap_or_else(|e| e.into_inner());
    listed(&*lists, &host, &pages, on)
}

#[tauri::command]
pub fn browser_adblock_set(enabled: bool, harmful: Option<bool>) {
    ON[0].store(enabled, Ordering::Relaxed);
    // An older page knows one switch for both.
    ON[1].store(harmful.unwrap_or(enabled), Ordering::Relaxed);
}

fn load(at: usize, text: &str) -> bool {
    let mut list = parse(text, SOURCES[at].third_party);
    list.harmful = SOURCES[at].harmful;
    let usable = list.blocked.everywhere.len() + list.blocked.scoped.len() >= SOURCES[at].min_hosts;
    if usable {
        LISTS.write().unwrap_or_else(|e| e.into_inner())[at] = Some(list);
    }
    usable
}

async fn fetch(url: &str) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|error| error.to_string())?;
    let mut response = client
        .get(url)
        .send()
        .await
        .and_then(|response| response.error_for_status())
        .map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| error.to_string())? {
        if bytes.len() + chunk.len() > MAX_BYTES {
            return Err("too large".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

fn await_first_lists() {
    *FIRST_LIST_BY.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Instant::now() + FIRST_LIST_WAIT);
    settled().send_replace(0);
}

pub fn init(app: &tauri::AppHandle) {
    if let Ok(dir) = app.path().desktop_cache_dir() {
        let _ = APP.set((app.clone(), dir));
    }
}

async fn keep_fresh(at: usize, dir: PathBuf) {
    let source = &SOURCES[at];
    let path = dir.join(source.file);
    let mut have = tokio::fs::read_to_string(&path)
        .await
        .is_ok_and(|text| load(at, &text));
    let mut waited_for = true;
    let mut settle = || {
        if std::mem::take(&mut waited_for) {
            settled().send_modify(|settled| *settled += 1);
        }
    };
    if have {
        settle();
    }
    loop {
        let fresh_for = std::fs::metadata(&path)
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .and_then(|age| source.max_age.checked_sub(age));
        if let Some(left) = fresh_for.filter(|left| have && !left.is_zero()) {
            tokio::time::sleep(left).await;
            continue;
        }
        match fetch(source.url).await {
            Ok(text) if load(at, &text) => {
                have = true;
                settle();
                save(&dir, &path, text).await;
                tokio::time::sleep(source.max_age).await;
                continue;
            }
            Ok(_) => log::warn!("Block list from {} was not usable", source.url),
            Err(error) => log::warn!("Block list {} not downloaded: {error}", source.url),
        }
        settle();
        tokio::time::sleep(RETRY).await;
    }
}

/// Renamed into place, so a cut-off write is never read as the list.
async fn save(dir: &Path, path: &Path, text: String) {
    let partial = path.with_extension("txt.part");
    let _ = tokio::fs::create_dir_all(dir).await;
    if tokio::fs::write(&partial, text).await.is_ok() {
        let _ = tokio::fs::rename(&partial, path).await;
    }
}

#[cfg(test)]
pub(crate) fn block_for_test(hosts: &[&str]) {
    let rules: String = hosts.iter().map(|host| format!("||{host}^\n")).collect();
    LISTS.write().unwrap()[0] = Some(parse(&rules, false));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(lists: &[Option<List>], host: &str, open: &[&str]) -> bool {
        let open: Vec<String> = open.iter().map(|page| page.to_string()).collect();
        let pages = Pages {
            open: &open,
            opening: false,
        };
        listed(lists, host, &pages, [true; 2])
    }

    #[test]
    fn keeps_whole_host_rules_only() {
        let list = parse(
            "[Adblock Plus 2.0]\n! comment\n||ads.example^\n||popup.example^$popup\n\
             ||doc.example^$document\n||loader.example^$document,popup\n||site.example^$third-party\n\
             ||scoped.example^$domain=a.example|~b.a.example\n||path.example/ad.js\n##.ad-banner\n\
             ||image.example^$image\n||popup.site.example^$third-party,popup\n\
             ||bad.example^$all\n||other.example^$3p\n\
             @@||ok.ads.example^\n@@||hide.ads.example^$generichide\n\
             @@||scoped.ads.example^$domain=a.example\n@@||any.ads.example/ok.js$script\n\
             @@||player.ads.example/js/ima.js$script,domain=video.example\n",
            false,
        );
        fn sorted<'a>(hosts: impl Iterator<Item = &'a String>) -> Vec<&'a str> {
            let mut hosts: Vec<_> = hosts.map(String::as_str).collect();
            hosts.sort();
            hosts
        }
        assert_eq!(
            sorted(list.blocked.everywhere.iter()),
            [
                "ads.example",
                "bad.example",
                "doc.example",
                "popup.example",
                "popup.site.example"
            ]
        );
        assert_eq!(
            sorted(list.blocked.scoped.keys()),
            ["other.example", "scoped.example", "site.example"]
        );
        assert_eq!(sorted(list.allowed.everywhere.iter()), ["ok.ads.example"]);
        assert_eq!(
            sorted(list.allowed.scoped.keys()),
            ["player.ads.example", "scoped.ads.example"]
        );
    }

    #[test]
    fn blocks_listed_hosts_and_subdomains_only() {
        let lists = [
            Some(parse("@@||ok.ads.example^\n||203.0.113.9^\n", false)),
            None,
            Some(parse("||ads.example^\n||malvertising.test^\n", false)),
        ];
        assert!(refused(&lists, "ads.example", &[]));
        assert!(refused(&lists, "cdn.ads.example", &["news.example"]));
        assert!(refused(&lists, "malvertising.test.", &[]));
        assert!(refused(&lists, "203.0.113.9", &[]));
        assert!(!refused(&lists, "ok.ads.example", &[]));
        assert!(!refused(&lists, "x.ok.ads.example", &[]));
        assert!(!refused(&lists, "example", &[]));
        assert!(!refused(&lists, "notads.example", &[]));
        assert!(!refused(&lists, "127.0.0.1", &[]));
    }

    #[test]
    fn an_ad_exception_never_lets_a_harmful_host_through() {
        let mut harmful = parse("||bad.example^\n", false);
        harmful.harmful = true;
        let exception = Some(parse("@@||bad.example^\n@@||ads.example^\n", false));
        let lists = [
            exception,
            Some(parse("||ads.example^\n", false)),
            Some(harmful),
        ];
        assert!(refused(&lists, "bad.example", &[]));
        assert!(!refused(&lists, "ads.example", &[]));
    }

    #[test]
    fn the_servers_sites_look_for_blockers_with_pass() {
        let listed = "||tpc.googlesyndication.com^\n||3lift.com^\n";
        let mut lists = [
            Some(parse(listed, false)),
            Some(parse("||googlesyndication.com^\n", true)),
            None,
        ];
        let page = ["news.example"];
        assert!(BAIT.iter().all(|host| !refused(&lists, host, &page)));
        assert!(refused(&lists, "pagead2.googlesyndication.com", &page));
        assert!(refused(&lists, "tlx.3lift.com", &page));
        let mut harmful = parse(listed, false);
        harmful.harmful = true;
        lists[2] = Some(harmful);
        assert!(BAIT.iter().all(|host| refused(&lists, host, &page)));
    }

    #[test]
    fn ads_and_harmful_hosts_are_switched_apart() {
        let mut harmful = parse("||bad.example^\n||203.0.113.9^\n", false);
        harmful.harmful = true;
        let lists = [
            Some(parse("||ads.example^\n||203.0.113.7^\n", false)),
            Some(harmful),
        ];
        let pages = Pages {
            open: &[],
            opening: false,
        };
        for on in [[true, false], [false, true], [false; 2]] {
            for (host, kind) in [
                ("ads.example", 0),
                ("203.0.113.7", 0),
                ("bad.example", 1),
                ("203.0.113.9", 1),
            ] {
                assert_eq!(listed(&lists, host, &pages, on), on[kind], "{host} {on:?}");
            }
        }
    }

    #[test]
    fn a_trackers_own_site_still_opens() {
        let lists = [
            Some(parse("||tracker.example^$third-party\n", false)),
            Some(parse("||counter.co.uk^\n", true)),
        ];
        assert!(refused(&lists, "cdn.tracker.example", &["news.example"]));
        assert!(refused(&lists, "counter.co.uk", &["shop.co.uk"]));
        assert!(!refused(
            &lists,
            "cdn.tracker.example",
            &["news.example", "www.tracker.example"]
        ));
        assert!(!refused(&lists, "js.counter.co.uk", &["counter.co.uk"]));
        let opening = Pages {
            open: &["news.example".to_string()],
            opening: true,
        };
        assert!(!listed(&lists, "www.tracker.example", &opening, [true; 2]));
    }

    #[test]
    fn site_rules_hold_on_those_sites_only() {
        let lists = [Some(parse(
            "||ads.example^\n@@||ads.example^$script,domain=player.example\n\
             ||widget.example^$domain=news.example|~sport.news.example\n",
            false,
        ))];
        assert!(refused(&lists, "ads.example", &["news.example"]));
        assert!(!refused(&lists, "ads.example", &["www.player.example"]));
        assert!(refused(&lists, "widget.example", &["www.news.example"]));
        assert!(!refused(&lists, "widget.example", &["sport.news.example"]));
        assert!(!refused(&lists, "widget.example", &["other.example"]));
    }

    #[test]
    fn a_site_is_its_registered_name() {
        for (host, expected) in [
            ("a.b.example.com", "example.com"),
            ("example.com", "example.com"),
            ("www.shop.co.uk", "shop.co.uk"),
            ("shop.co.uk", "shop.co.uk"),
            ("www.bild.de", "bild.de"),
            ("localhost", "localhost"),
        ] {
            assert_eq!(site(host), expected, "{host}");
        }
    }

    #[test]
    fn an_opening_page_is_known_by_its_host() {
        opening(&url::Url::parse("https://www.opening.example/a").unwrap());
        assert!(is_opening("www.opening.example"));
        assert!(!is_opening("cdn.opening.example"));
    }

    #[tokio::test(start_paused = true)]
    async fn pages_share_one_wait_for_the_first_lists() {
        await_first_lists();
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
        settled().send_replace(SOURCES.len());
        *FIRST_LIST_BY.lock().unwrap() = None;
    }

    #[test]
    fn a_download_that_is_not_the_list_is_ignored() {
        for at in 0..SOURCES.len() {
            assert!(!load(at, "<html>Sign in to this network</html>"));
        }
    }
}
