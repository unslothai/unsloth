use std::cmp::Ordering;

pub(crate) const DESKTOP_PROTOCOL_VERSION: u16 = 1;
// 2: CLI reports studio_install_ok in `studio desktop-capabilities`; 1 is Stale.
pub(crate) const DESKTOP_MANAGEABILITY_VERSION: u16 = 2;
// What a running backend must report to be adopted and stopped; bump on contract change, keep <= main.py's.
pub(crate) const DESKTOP_BACKEND_MANAGEABILITY_VERSION: u16 = 1;
// Backend package minimum, independent of app version; verify it exists on PyPI.
pub(super) const MIN_DESKTOP_BACKEND_VERSION: &str = "2026.8.4";

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct ParsedVersion {
    release: [u64; 3],
    suffix: VersionSuffix,
}

#[derive(Debug, Eq, PartialEq)]
enum VersionSuffix {
    Dev(u64),
    Alpha(u64),
    Beta(u64),
    Rc(u64),
    PreRelease(String),
    Stable,
    Build,
    Post(u64),
}

pub(crate) fn parse_version(value: &str) -> Option<ParsedVersion> {
    let value = value.trim();
    let mut parts = value.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch_and_suffix = parts.next()?;
    let patch_len = patch_and_suffix
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(patch_and_suffix.len());
    if patch_len == 0 {
        return None;
    }
    let suffix = parse_version_suffix(&patch_and_suffix[patch_len..])?;
    Some(ParsedVersion {
        release: [major, minor, patch_and_suffix[..patch_len].parse().ok()?],
        suffix,
    })
}

fn parse_version_suffix(suffix: &str) -> Option<VersionSuffix> {
    if suffix.is_empty() {
        return Some(VersionSuffix::Stable);
    }

    if let Some(value) = suffix.strip_prefix('+') {
        return suffix_part_valid(value).then_some(VersionSuffix::Build);
    }
    if let Some(value) = suffix.strip_prefix('-') {
        return suffix_part_valid(value)
            .then(|| VersionSuffix::PreRelease(value.to_ascii_lowercase()));
    }
    if let Some(number) = parse_numbered_suffix(suffix, &[".post", "post"]) {
        return number.map(VersionSuffix::Post);
    }
    if let Some(number) = parse_numbered_suffix(suffix, &[".dev", "dev"]) {
        return number.map(VersionSuffix::Dev);
    }
    if let Some(number) = parse_numbered_suffix(suffix, &[".rc", "rc"]) {
        return number.map(VersionSuffix::Rc);
    }
    if let Some(number) = parse_numbered_suffix(suffix, &["a"]) {
        return number.map(VersionSuffix::Alpha);
    }
    if let Some(number) = parse_numbered_suffix(suffix, &["b"]) {
        return number.map(VersionSuffix::Beta);
    }

    None
}

fn parse_numbered_suffix(suffix: &str, prefixes: &[&str]) -> Option<Option<u64>> {
    for prefix in prefixes {
        let Some(number) = suffix.strip_prefix(prefix) else {
            continue;
        };
        if number.is_empty() {
            return Some(Some(0));
        }
        return Some(number.parse().ok());
    }
    None
}

fn suffix_part_valid(value: &str) -> bool {
    !value.is_empty()
        && value.split('.').all(|part| {
            !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

pub(crate) fn compare_versions(left: &ParsedVersion, right: &ParsedVersion) -> Ordering {
    match left.release.cmp(&right.release) {
        Ordering::Equal => compare_suffixes(&left.suffix, &right.suffix),
        ordering => ordering,
    }
}

fn compare_suffixes(left: &VersionSuffix, right: &VersionSuffix) -> Ordering {
    let left_precedence = suffix_precedence(left);
    let right_precedence = suffix_precedence(right);
    if left_precedence != right_precedence {
        return left_precedence.cmp(&right_precedence);
    }

    match (left, right) {
        (VersionSuffix::Dev(left), VersionSuffix::Dev(right))
        | (VersionSuffix::Alpha(left), VersionSuffix::Alpha(right))
        | (VersionSuffix::Beta(left), VersionSuffix::Beta(right))
        | (VersionSuffix::Rc(left), VersionSuffix::Rc(right))
        | (VersionSuffix::Post(left), VersionSuffix::Post(right)) => left.cmp(right),
        (VersionSuffix::Rc(left), VersionSuffix::PreRelease(right)) => {
            compare_numbered_prefix_to_prerelease("rc", *left, right).unwrap_or(Ordering::Equal)
        }
        (VersionSuffix::PreRelease(left), VersionSuffix::Rc(right)) => {
            compare_numbered_prefix_to_prerelease("rc", *right, left)
                .map_or(Ordering::Equal, Ordering::reverse)
        }
        (VersionSuffix::PreRelease(left), VersionSuffix::PreRelease(right)) => {
            compare_prerelease(left, right)
        }
        _ => Ordering::Equal,
    }
}

fn suffix_precedence(suffix: &VersionSuffix) -> u8 {
    match suffix {
        VersionSuffix::Dev(_) => 0,
        VersionSuffix::Alpha(_) => 1,
        VersionSuffix::Beta(_) => 2,
        VersionSuffix::Rc(_) | VersionSuffix::PreRelease(_) => 3,
        VersionSuffix::Stable | VersionSuffix::Build => 4,
        VersionSuffix::Post(_) => 5,
    }
}

fn compare_prerelease(left: &str, right: &str) -> Ordering {
    for (left_part, right_part) in left.split('.').zip(right.split('.')) {
        let ordering = compare_prerelease_part(left_part, right_part);
        if !ordering.is_eq() {
            return ordering;
        }
    }
    left.split('.').count().cmp(&right.split('.').count())
}

fn compare_prerelease_part(left: &str, right: &str) -> Ordering {
    let left_number = left.parse::<u64>();
    let right_number = right.parse::<u64>();
    match (left_number, right_number) {
        (Ok(left), Ok(right)) => return left.cmp(&right),
        (Ok(_), Err(_)) => return Ordering::Less,
        (Err(_), Ok(_)) => return Ordering::Greater,
        (Err(_), Err(_)) => {}
    }

    match (split_alpha_numeric(left), split_alpha_numeric(right)) {
        (Some((left_prefix, left_number)), Some((right_prefix, right_number)))
            if left_prefix == right_prefix =>
        {
            return left_number.cmp(&right_number);
        }
        _ => {}
    }

    left.cmp(right)
}

fn compare_numbered_prefix_to_prerelease(
    prefix: &str,
    number: u64,
    prerelease: &str,
) -> Option<Ordering> {
    let (other_prefix, other_number) = split_alpha_numeric(prerelease)?;
    (other_prefix == prefix).then(|| number.cmp(&other_number))
}

fn split_alpha_numeric(value: &str) -> Option<(&str, u64)> {
    let digit_start = value.find(|c: char| c.is_ascii_digit())?;
    if digit_start == 0 || value[digit_start..].bytes().any(|b| !b.is_ascii_digit()) {
        return None;
    }
    Some((&value[..digit_start], value[digit_start..].parse().ok()?))
}

pub(super) fn backend_version_compatible(version: Option<&str>) -> bool {
    let Some(version) = version else {
        return false;
    };
    if cfg!(debug_assertions) && version == "dev" {
        return true;
    }
    let Some(actual) = parse_version(version) else {
        return false;
    };
    let Some(minimum) = parse_version(MIN_DESKTOP_BACKEND_VERSION) else {
        return false;
    };
    compare_versions(&actual, &minimum) != Ordering::Less
}

pub(crate) fn backend_version_stale_reason(version: Option<&str>) -> Option<String> {
    if backend_version_compatible(version) {
        return None;
    }
    match version {
        None | Some("") => Some("desktop_backend_version_missing".to_string()),
        Some("dev") if !cfg!(debug_assertions) => {
            Some("desktop_backend_version_invalid".to_string())
        }
        Some(value) if parse_version(value).is_none() => {
            Some("desktop_backend_version_invalid".to_string())
        }
        Some(_) => Some("desktop_backend_version_too_old".to_string()),
    }
}

// Stamped by the release workflow; local and CI builds use the floor.
pub(crate) fn expected_backend_version() -> &'static str {
    option_env!("UNSLOTH_DESKTOP_BACKEND_VERSION").unwrap_or(MIN_DESKTOP_BACKEND_VERSION)
}

pub(super) fn backend_version_outdated_reason(
    version: Option<&str>,
    expected: &str,
) -> Option<String> {
    if let Some(reason) = backend_version_stale_reason(version) {
        return Some(reason);
    }
    // Unparseable versions already cleared the floor.
    let actual = version.and_then(parse_version)?;
    let expected = parse_version(expected)?;
    (compare_versions(&actual, &expected) == Ordering::Less)
        .then(|| "desktop_backend_version_outdated".to_string())
}

// Managed venv only: it can clear the floor yet predate the app. Running backends need just the floor.
pub(super) fn managed_backend_version_stale_reason(version: Option<&str>) -> Option<String> {
    backend_version_outdated_reason(version, expected_backend_version())
}
