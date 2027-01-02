use crate::native_backend_lease::{NativePathKind, NativePathOperation, NativePathType};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NativeArtifactKind {
    TrainingOutput,
    Export,
    DatasetUpload,
    RecipeArtifact,
    DiagnosticLog,
}

#[derive(Clone, Debug)]
pub struct ClassifiedPath {
    pub canonical_path: PathBuf,
    pub path_kind: NativePathKind,
    pub path_type: NativePathType,
    pub allowed_operations: Vec<NativePathOperation>,
    pub display_label: String,
    pub size_bytes: Option<u64>,
    pub modified_ms: Option<u64>,
    pub device_id: String,
    pub file_id: String,
}

pub fn classify_native_model_path(path: &Path) -> Result<ClassifiedPath, String> {
    let classified = classify_existing_path(path)?;
    if classified.path_type != NativePathType::File {
        return Err("Only GGUF model files are supported for native model intake.".to_string());
    }
    if !has_extension(&classified.canonical_path, "gguf") {
        return Err("Only .gguf model files are supported for native model intake.".to_string());
    }
    Ok(ClassifiedPath {
        path_kind: NativePathKind::Model,
        allowed_operations: vec![
            NativePathOperation::ValidateModel,
            NativePathOperation::LoadModel,
            NativePathOperation::Reveal,
        ],
        ..classified
    })
}

/// Keep in sync with `config.SUPPORTED_UPLOAD_EXTS`.
pub const ATTACHMENT_EXTS: &[&str] = &["pdf", "txt", "md", "markdown", "docx", "html", "htm"];
pub const OFFICE_ATTACHMENT_EXTS: &[&str] = &[
    "doc", "xls", "xlt", "xlsx", "xlsm", "xltx", "xltm", "ppt", "pps", "pptx", "pptm", "ppsx",
    "ott", "ots", "otp", "msg", "mht", "mhtml", "xhtml", "xht",
];
/// Read on the server by the composer; keep in sync with `SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS`.
pub const SERVER_DOCUMENT_ATTACHMENT_EXTS: &[&str] = &[
    "doc", "docm", "dotx", "dotm", "xls", "xlt", "xltx", "xltm", "ppt", "pps", "pptm", "potx",
    "potm", "ppsx", "ppsm", "odp", "ott", "ots", "otp", "msg", "eml", "mht", "mhtml", "epub",
    "xhtml", "xht",
];

pub fn is_server_document_attachment(path: &Path) -> bool {
    SERVER_DOCUMENT_ATTACHMENT_EXTS
        .iter()
        .any(|ext| has_extension(path, ext))
}
/// OpenDocument files the chat composer reads into the message rather than indexing as RAG sources.
pub const OPEN_DOCUMENT_ATTACHMENT_EXTS: &[&str] = &["ods", "odt"];
pub const RTF_ATTACHMENT_EXTS: &[&str] = &["rtf"];
/// Keep in sync with `open-document-accept.ts`.
pub const TOOL_ONLY_ATTACHMENT_EXTS: &[&str] = &[
    "parquet",
    "feather",
    "arrow",
    "orc",
    "dta",
    "sas7bdat",
    "xpt",
    "mat",
    "npy",
    "npz",
    "safetensors",
    "sqlite",
    "sqlite3",
    "db",
    "gpkg",
    "mbtiles",
    "duckdb",
    "zip",
    "jar",
    "whl",
    "apk",
    "tar",
    "gz",
    "tgz",
    "bz2",
    "tbz2",
    "tbz",
    "xz",
    "txz",
    "lzma",
    "epub",
    "mobi",
    "fb2",
    "cbz",
    "xps",
    "oxps",
    "docm",
    "dotx",
    "dotm",
    "potx",
    "potm",
    "ppsm",
    "odp",
    "odg",
    "vsdx",
    "stl",
    "3mf",
    "ply",
    "glb",
    "kmz",
    "ttf",
    "otf",
    "ttc",
    "woff",
    "psd",
    "ico",
    "icns",
    "cur",
    "tga",
    "dds",
    "pcx",
    "ppm",
    "pgm",
    "pbm",
    "pnm",
    "qoi",
    "jp2",
    "j2k",
    "xbm",
    "xpm",
    "sgi",
    "fits",
];
pub const TRAINING_DATASET_EXTS: &[&str] = &["csv", "json", "jsonl", "parquet"];
pub const TRAINING_DOCUMENT_EXTS: &[&str] = &["pdf", "docx", "txt", "md"];

/// Keep in sync with `text-attachment-accept.ts`. RAG types are absent so .txt/.md stay indexed.
pub const TEXT_ATTACHMENT_EXTS: &[&str] = &[
    "text",
    "log",
    "mdx",
    "rst",
    "adoc",
    "asciidoc",
    "org",
    "textile",
    "wiki",
    "tex",
    "latex",
    "sty",
    "cls",
    "bib",
    "rmd",
    "qmd",
    "srt",
    "vtt",
    "sbv",
    "ass",
    "ssa",
    "sub",
    "lrc",
    "csv",
    "tsv",
    "psv",
    "json",
    "jsonl",
    "ndjson",
    "jsonc",
    "json5",
    "geojson",
    "kml",
    "gpx",
    "har",
    "avsc",
    "xml",
    "yaml",
    "yml",
    "toml",
    "ini",
    "cfg",
    "conf",
    "cnf",
    "env",
    "properties",
    "plist",
    "edn",
    "ron",
    "cue",
    "lock",
    "mod",
    "sum",
    "reg",
    "desktop",
    "service",
    "po",
    "pot",
    "strings",
    "resx",
    "xliff",
    "xlf",
    "ics",
    "vcf",
    "mbox",
    "m3u8",
    "pls",
    "css",
    "scss",
    "sass",
    "less",
    "styl",
    "svg",
    "vue",
    "svelte",
    "astro",
    "pug",
    "jade",
    "haml",
    "slim",
    "ejs",
    "erb",
    "hbs",
    "handlebars",
    "mustache",
    "njk",
    "jinja",
    "jinja2",
    "j2",
    "twig",
    "liquid",
    "cshtml",
    "razor",
    "aspx",
    "jsp",
    "tpl",
    "qml",
    "js",
    "jsx",
    "mjs",
    "cjs",
    "ts",
    "tsx",
    "mts",
    "cts",
    "py",
    "pyi",
    "pyx",
    "pxd",
    "ipynb",
    "java",
    "kt",
    "kts",
    "scala",
    "groovy",
    "gradle",
    "sbt",
    "clj",
    "cljs",
    "cljc",
    "c",
    "h",
    "cc",
    "cpp",
    "hpp",
    "cxx",
    "hxx",
    "hh",
    "ipp",
    "inl",
    "cu",
    "cuh",
    "rs",
    "go",
    "zig",
    "odin",
    "nim",
    "nims",
    "nimble",
    "cr",
    "d",
    "v",
    "sv",
    "svh",
    "vhd",
    "vhdl",
    "asm",
    "s",
    "cs",
    "vb",
    "vbs",
    "fs",
    "fsi",
    "fsx",
    "csproj",
    "vbproj",
    "fsproj",
    "sln",
    "props",
    "targets",
    "m",
    "mm",
    "swift",
    "applescript",
    "metal",
    "rb",
    "rake",
    "gemspec",
    "podspec",
    "php",
    "pl",
    "pm",
    "r",
    "jl",
    "lua",
    "tcl",
    "dart",
    "hx",
    "hs",
    "lhs",
    "ml",
    "mli",
    "ex",
    "exs",
    "erl",
    "hrl",
    "rkt",
    "scm",
    "ss",
    "lisp",
    "lsp",
    "cl",
    "el",
    "pas",
    "pp",
    "ada",
    "adb",
    "ads",
    "cob",
    "cbl",
    "f",
    "for",
    "f90",
    "f95",
    "f03",
    "sas",
    "awk",
    "sed",
    "m4",
    "sol",
    "move",
    "cairo",
    "mojo",
    "gd",
    "sqf",
    "sh",
    "bash",
    "zsh",
    "fish",
    "ksh",
    "csh",
    "tcsh",
    "nu",
    "ps1",
    "psm1",
    "psd1",
    "bat",
    "cmd",
    "sql",
    "psql",
    "plsql",
    "hql",
    "cql",
    "graphql",
    "gql",
    "proto",
    "thrift",
    "capnp",
    "prisma",
    "tf",
    "tfvars",
    "tfstate",
    "hcl",
    "nix",
    "dhall",
    "bicep",
    "dockerfile",
    "containerfile",
    "makefile",
    "mk",
    "mak",
    "cmake",
    "ninja",
    "bzl",
    "bazel",
    "star",
    "starlark",
    "gn",
    "gni",
    "pro",
    "pri",
    "cabal",
    "opam",
    "glsl",
    "frag",
    "vert",
    "geom",
    "comp",
    "hlsl",
    "wgsl",
    "shader",
    "mmd",
    "mermaid",
    "puml",
    "plantuml",
    "dot",
    "gv",
    "feature",
    "robot",
    "http",
    "rest",
    "diff",
    "patch",
];

/// Conventional extensionless names and dotfiles represented by dotted frontend accept tokens.
pub const TEXT_ATTACHMENT_NAMES: &[&str] = &[
    "containerfile",
    "dockerfile",
    "makefile",
    "gnumakefile",
    "justfile",
    "procfile",
    "jenkinsfile",
    "vagrantfile",
    "gemfile",
    "rakefile",
    "podfile",
    "brewfile",
    "pipfile",
    "caddyfile",
    "codeowners",
    "readme",
    "license",
    "licence",
    "copying",
    "notice",
    "authors",
    "contributors",
    "changelog",
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".dockerignore",
    ".npmignore",
    ".prettierignore",
    ".eslintignore",
    ".editorconfig",
    ".npmrc",
    ".nvmrc",
    ".yarnrc",
    ".prettierrc",
    ".eslintrc",
    ".babelrc",
    ".pylintrc",
    ".flake8",
    ".clang-format",
    ".python-version",
    ".tool-versions",
    ".bashrc",
    ".bash_profile",
    ".zshrc",
    ".profile",
    ".vimrc",
    ".htaccess",
];

pub fn is_text_attachment_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .is_some_and(|name| TEXT_ATTACHMENT_NAMES.contains(&without_duplicate_suffix(&name)))
}

fn without_duplicate_suffix(name: &str) -> &str {
    let mut rest = name;
    while let Some(shorter) = strip_counter_suffix(rest).or_else(|| strip_copy_suffix(rest)) {
        if shorter.is_empty() {
            break;
        }
        rest = shorter;
    }
    rest
}

fn strip_counter_suffix(name: &str) -> Option<&str> {
    let inner = name.strip_suffix(')')?;
    let open = inner.rfind('(')?;
    let digits = &inner[open + 1..];
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| inner[..open].trim_end())
}

fn strip_copy_suffix(name: &str) -> Option<&str> {
    let unnumbered = match name.rsplit_once(' ') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => name,
    };
    let base = unnumbered.strip_suffix(" copy")?;
    Some(base.strip_suffix(" -").unwrap_or(base).trim_end())
}

pub fn is_binary_property_list(path: &Path, bytes: &[u8]) -> bool {
    (has_extension(path, "plist") || has_extension(path, "strings"))
        && bytes.starts_with(b"bplist00")
}

pub fn is_binary_vobsub(path: &Path, bytes: &[u8]) -> bool {
    has_extension(path, "sub") && bytes.starts_with(b"\x00\x00\x01\xba")
}

const TRACKER_MOD_MAGICS: &[&[u8; 4]] = &[
    b"M.K.", b"M!K!", b"!PM!", b"PATT", b"NSMS", b"LARD", b"M&K!", b"FEST", b"N.T.", b"OKTA",
    b"OCTA", b"CD81", b"CD61", b"FLT4", b"FLT8", b"EXO4", b"EXO8", b".M.K", b"WARD", b"M\0\0\0",
    b"8\0\0\0",
];

const SOUNDTRACKER_HEADER_BYTES: usize = 600;
const SOUNDTRACKER_PATTERN_BYTES: usize = 1024;
const SOUNDTRACKER_MAX_PATTERN_ERRORS: usize = 22;
const SOUNDTRACKER_PERIODS: &[u16] = &[
    856, 808, 762, 720, 678, 640, 604, 570, 538, 508, 480, 453, 428, 404, 381, 360, 339, 320, 302,
    285, 269, 254, 240, 226, 214, 202, 190, 180, 170, 160, 151, 143, 135, 127, 120, 113, 763, 679,
    641, 571, 539, 509, 429, 340, 321, 300, 286, 270, 227, 191, 162,
];

fn big_endian_word(bytes: &[u8], offset: usize) -> usize {
    usize::from(bytes[offset]) * 256 + usize::from(bytes[offset + 1])
}

fn soundtracker_pattern_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < SOUNDTRACKER_HEADER_BYTES {
        return None;
    }

    let mut sample_bytes = 0usize;
    for sample in 0..15 {
        let offset = 20 + sample * 30;
        let length_words = big_endian_word(bytes, offset + 22);
        let finetune = bytes[offset + 24];
        let volume = bytes[offset + 25];
        let loop_start = big_endian_word(bytes, offset + 26);
        let loop_length = big_endian_word(bytes, offset + 28);
        if volume > 0x40
            || finetune & 0xf0 != 0
            || length_words > 0x8000
            || loop_length > 0x8000
            || (loop_start >> 1) > length_words
            || (length_words > 0 && (loop_start >> 1) == length_words)
            || (length_words == 0 && loop_start > 0)
        {
            return None;
        }
        sample_bytes = sample_bytes.checked_add(length_words * 2)?;
    }
    if sample_bytes < 8 {
        return None;
    }

    let song_length = usize::from(bytes[470]);
    if song_length == 0 || song_length > 128 {
        return None;
    }
    let mut max_pattern = 0usize;
    let mut max_used_pattern = 0usize;
    for (index, pattern) in bytes[472..600].iter().copied().enumerate() {
        let pattern = usize::from(pattern);
        if pattern > 0x7f {
            return None;
        }
        max_pattern = max_pattern.max(pattern);
        if index < song_length {
            max_used_pattern = max_used_pattern.max(pattern);
        }
    }

    let mut pattern_count = max_pattern + 1;
    let used_pattern_count = max_used_pattern + 1;
    let mut expected_size = SOUNDTRACKER_HEADER_BYTES
        .checked_add(pattern_count.checked_mul(SOUNDTRACKER_PATTERN_BYTES)?)?
        .checked_add(sample_bytes)?;
    let used_expected_size = SOUNDTRACKER_HEADER_BYTES
        .checked_add(used_pattern_count.checked_mul(SOUNDTRACKER_PATTERN_BYTES)?)?
        .checked_add(sample_bytes)?;
    if bytes.len() < expected_size && bytes.len() == used_expected_size {
        pattern_count = used_pattern_count;
        expected_size = used_expected_size;
    }
    let pattern_end = SOUNDTRACKER_HEADER_BYTES
        .checked_add(pattern_count.checked_mul(SOUNDTRACKER_PATTERN_BYTES)?)?;
    (bytes.len() >= expected_size.saturating_mul(93) / 100 && bytes.len() >= pattern_end)
        .then_some(pattern_end)
}

fn has_soundtracker_pattern_data(bytes: &[u8], pattern_end: usize) -> bool {
    let Some(patterns) = bytes.get(SOUNDTRACKER_HEADER_BYTES..pattern_end) else {
        return false;
    };
    let mut errors = 0usize;
    for event in patterns.chunks_exact(4) {
        let sample = (event[0] & 0xf0) | (event[2] >> 4);
        let period = (u16::from(event[0] & 0x0f) << 8) | u16::from(event[1]);
        if sample > 15 {
            errors += 1;
            if errors > SOUNDTRACKER_MAX_PATTERN_ERRORS {
                return false;
            }
        }
        if period != 0 && !SOUNDTRACKER_PERIODS.contains(&period) {
            errors += 1;
            if errors > SOUNDTRACKER_MAX_PATTERN_ERRORS {
                return false;
            }
        }
    }
    true
}

/// The MIME a binary .dot/.pot is sent under: the composer reads it on the server, not as text.
pub fn office_template_mime_type(path: &Path) -> &'static str {
    if has_extension(path, "pot") {
        "application/vnd.ms-powerpoint"
    } else {
        "application/msword"
    }
}

pub fn has_office_template_extension(path: &Path) -> bool {
    has_extension(path, "dot") || has_extension(path, "pot")
}

/// Legacy .dot/.pot Office templates are OLE files, unlike Graphviz .dot and gettext .pot.
pub fn is_binary_office_template(path: &Path, bytes: &[u8]) -> bool {
    has_office_template_extension(path) && bytes.starts_with(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
}

/// gfortran writes a compiled `.mod` module as gzip; text `go.mod` never is.
pub fn is_compiled_fortran_mod(path: &Path, bytes: &[u8]) -> bool {
    has_extension(path, "mod") && bytes.starts_with(b"\x1f\x8b")
}

pub fn is_binary_tracker_mod(path: &Path, bytes: &[u8]) -> bool {
    if !has_extension(path, "mod") {
        return false;
    }
    if let Some(marker) = bytes.get(1080..1084) {
        if TRACKER_MOD_MAGICS
            .iter()
            .any(|candidate| marker == candidate.as_slice())
            || (marker[0].is_ascii_digit() && marker[0] != b'0' && &marker[1..] == b"CHN")
            || (marker[0].is_ascii_digit()
                && marker[0] != b'0'
                && marker[1].is_ascii_digit()
                && (&marker[2..] == b"CH" || &marker[2..] == b"CN"))
            || (&marker[..3] == b"TDZ" && marker[3].is_ascii_digit() && marker[3] != b'0')
            || (&marker[..3] == b"FA0" && (b'4'..=b'8').contains(&marker[3]))
        {
            return true;
        }
    }
    soundtracker_pattern_end(bytes)
        .is_some_and(|pattern_end| has_soundtracker_pattern_data(bytes, pattern_end))
}

fn bmff_box_payloads<'a>(data: &'a [u8], wanted: &[u8; 4]) -> Vec<&'a [u8]> {
    let mut payloads = Vec::new();
    let mut offset = 0usize;
    while data.len().saturating_sub(offset) >= 8 {
        let size32 = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
        let box_type = &data[offset + 4..offset + 8];
        let (header_size, box_size) = match size32 {
            0 => (8usize, data.len() - offset),
            1 if data.len().saturating_sub(offset) >= 16 => {
                let size64 = u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap());
                let Ok(size) = usize::try_from(size64) else {
                    break;
                };
                (16, size)
            }
            1 => break,
            size => (8, size as usize),
        };
        if box_size < header_size || box_size > data.len() - offset {
            break;
        }
        if box_type == wanted {
            payloads.push(&data[offset + header_size..offset + box_size]);
        }
        offset += box_size;
    }
    payloads
}

pub fn is_audio_only_3gp(raw: &[u8]) -> bool {
    let mut has_audio = false;
    let mut has_video = false;
    for moov in bmff_box_payloads(raw, b"moov") {
        for trak in bmff_box_payloads(moov, b"trak") {
            for mdia in bmff_box_payloads(trak, b"mdia") {
                for hdlr in bmff_box_payloads(mdia, b"hdlr") {
                    if hdlr.len() < 12 {
                        continue;
                    }
                    match &hdlr[8..12] {
                        b"soun" => has_audio = true,
                        b"vide" => has_video = true,
                        _ => {}
                    }
                }
            }
        }
    }
    has_audio && !has_video
}

pub fn has_transport_stream_extension(path: &Path) -> bool {
    has_extension(path, "ts") || has_extension(path, "mts")
}

/// 0x47 sync byte every 188 bytes, or 192 behind M2TS's 4-byte timestamp.
pub fn is_mpeg_transport_stream(path: &Path, bytes: &[u8]) -> bool {
    has_transport_stream_extension(path)
        && [(0, 188), (4, 192)].iter().any(|&(start, packet)| {
            (0..3).all(|index| bytes.get(start + index * packet) == Some(&0x47))
        })
}

/// Keep in sync with `drop-paths.ts` `CHAT_IMAGE_DROP_ACCEPT`.
pub const IMAGE_ATTACHMENT_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "gif", "heic", "heif", "avif", "bmp", "tif", "tiff",
];

/// Keep in sync with `audio-attachment-adapter.ts` `accept`.
pub const AUDIO_ATTACHMENT_EXTS: &[&str] = &[
    "wav", "mp3", "m4a", "ogg", "oga", "opus", "flac", "aac", "aiff", "aif", "aifc", "caf", "wma",
    "amr", "mp2", "m4b", "weba", "mka",
];

/// Keep in sync with drop-paths.ts CHAT_VIDEO_DROP_ACCEPT; lists what ffmpeg reads.
pub const VIDEO_ATTACHMENT_EXTS: &[&str] = &[
    "mp4", "m4v", "mov", "webm", "mkv", "avi", "mpg", "mpeg", "wmv", "flv", "3gp", "3g2", "ogv",
    "m2ts",
];

fn accepted_attachment_exts() -> impl Iterator<Item = &'static &'static str> {
    ATTACHMENT_EXTS
        .iter()
        .chain(OFFICE_ATTACHMENT_EXTS.iter())
        .chain(OPEN_DOCUMENT_ATTACHMENT_EXTS.iter())
        .chain(RTF_ATTACHMENT_EXTS.iter())
        .chain(TOOL_ONLY_ATTACHMENT_EXTS.iter())
        .chain(TEXT_ATTACHMENT_EXTS.iter())
        .chain(IMAGE_ATTACHMENT_EXTS.iter())
        .chain(AUDIO_ATTACHMENT_EXTS.iter())
        .chain(VIDEO_ATTACHMENT_EXTS.iter())
}

pub fn classify_native_attachment_path(
    path: &Path,
    dropped: bool,
) -> Result<ClassifiedPath, String> {
    let share_policy = if dropped {
        NetworkSharePolicy::AllowAny
    } else {
        NetworkSharePolicy::Deny
    };
    let classified = classify_path(path, share_policy)?;
    if classified.path_type != NativePathType::File {
        return Err("Only files can be attached to a chat.".to_string());
    }
    let supported = is_text_attachment_name(&classified.canonical_path)
        || accepted_attachment_exts().any(|ext| has_extension(&classified.canonical_path, ext));
    if !supported {
        return Err(format!(
            "Unsupported attachment type. Supported: {}",
            accepted_attachment_exts()
                .map(|ext| format!(".{ext}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(ClassifiedPath {
        path_kind: NativePathKind::Attachment,
        allowed_operations: vec![NativePathOperation::Attach, NativePathOperation::Reveal],
        ..classified
    })
}

pub fn classify_native_document_folder(path: &Path) -> Result<ClassifiedPath, String> {
    let classified = classify_path(path, NetworkSharePolicy::AllowWsl)?;
    if classified.path_type != NativePathType::Directory {
        return Err("Only folders can be linked as document sources.".to_string());
    }
    reject_document_folder_root(&classified.canonical_path)?;
    reject_sensitive_document_folder(&classified.canonical_path)?;
    Ok(ClassifiedPath {
        path_kind: NativePathKind::DocumentFolder,
        allowed_operations: vec![NativePathOperation::LinkDocuments],
        ..classified
    })
}

pub fn classify_native_dataset_path(path: &Path) -> Result<ClassifiedPath, String> {
    let classified = classify_existing_path(path)?;
    if classified.path_type == NativePathType::Directory {
        reject_document_folder_root(&classified.canonical_path)?;
        reject_sensitive_document_folder(&classified.canonical_path)?;
    } else if !TRAINING_DATASET_EXTS
        .iter()
        .any(|ext| has_extension(&classified.canonical_path, ext))
    {
        return Err(format!(
            "Unsupported training dataset type. Supported: {}",
            TRAINING_DATASET_EXTS
                .iter()
                .map(|ext| format!(".{ext}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(ClassifiedPath {
        path_kind: NativePathKind::Dataset,
        allowed_operations: vec![
            NativePathOperation::DatasetImport,
            NativePathOperation::Reveal,
        ],
        ..classified
    })
}

pub fn classify_artifact_path(
    kind: NativeArtifactKind,
    path: &Path,
) -> Result<ClassifiedPath, String> {
    let classified = classify_existing_path(path)?;
    ensure_artifact_root(kind, &classified.canonical_path)?;
    reject_sensitive_artifact(&classified.canonical_path)?;

    let mut allowed_operations = vec![NativePathOperation::Reveal];
    if is_open_safe_artifact(&classified.canonical_path, classified.path_type) {
        allowed_operations.push(NativePathOperation::Open);
    }

    Ok(ClassifiedPath {
        path_kind: NativePathKind::Artifact,
        allowed_operations,
        ..classified
    })
}

pub fn refresh_path_fingerprint(
    path: &Path,
) -> Result<(NativePathType, Option<u64>, Option<u64>), String> {
    let metadata = fs::metadata(path).map_err(|e| format!("Path is no longer available: {e}"))?;
    let path_type = if metadata.is_file() {
        NativePathType::File
    } else if metadata.is_dir() {
        NativePathType::Directory
    } else {
        return Err("Special files are not supported.".to_string());
    };
    let size_bytes = metadata.is_file().then_some(metadata.len());
    let modified_ms = metadata
        .modified()
        .ok()
        .and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as u64);
    Ok((path_type, size_bytes, modified_ms))
}

#[cfg(unix)]
pub(crate) fn stable_path_identity(path: &Path) -> Result<(String, String), String> {
    let metadata = fs::metadata(path).map_err(|e| format!("Path is no longer available: {e}"))?;
    Ok(unix_identity(&metadata))
}

#[cfg(unix)]
fn unix_identity(metadata: &fs::Metadata) -> (String, String) {
    use std::os::unix::fs::MetadataExt;
    (
        format!("{:x}", metadata.dev()),
        format!("{:x}", metadata.ino()),
    )
}

/// The identity of an already open file, so a path swapped after the open cannot pass.
#[cfg(unix)]
pub(crate) fn open_file_identity(file: &fs::File) -> Result<(String, String), String> {
    let metadata = file
        .metadata()
        .map_err(|e| format!("Path is no longer available: {e}"))?;
    Ok(unix_identity(&metadata))
}

#[cfg(windows)]
pub(crate) fn stable_path_identity(path: &Path) -> Result<(String, String), String> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|e| format!("Path is no longer available: {e}"))?;
    open_file_identity(&file)
}

/// The identity of an already open file, so a path swapped after the open cannot pass.
#[cfg(windows)]
pub(crate) fn open_file_identity(file: &fs::File) -> Result<(String, String), String> {
    use std::mem::zeroed;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FileIdInfo, GetFileInformationByHandle, GetFileInformationByHandleEx,
        BY_HANDLE_FILE_INFORMATION, FILE_ID_INFO,
    };

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { zeroed() };
    let ok = unsafe {
        GetFileInformationByHandle(file.as_raw_handle() as _, std::ptr::addr_of_mut!(info))
    };
    if ok == 0 || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("Path is no longer available.".to_string());
    }
    let legacy_device_id = info.dwVolumeSerialNumber as u64;
    let legacy_file_id = ((info.nFileIndexHigh as u64) << 32) | info.nFileIndexLow as u64;
    let mut identity: FILE_ID_INFO = unsafe { zeroed() };
    let extended_ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle() as _,
            FileIdInfo,
            std::ptr::addr_of_mut!(identity).cast(),
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    };
    if extended_ok != 0 {
        let file_id = u128::from_le_bytes(identity.FileId.Identifier);
        if identity.VolumeSerialNumber == legacy_device_id && file_id == legacy_file_id as u128 {
            return Ok((
                format!("{legacy_device_id:x}"),
                format!("{legacy_file_id:x}"),
            ));
        }
        // Python <=3.11 exposes the legacy pair; Python >=3.12 exposes FILE_ID_INFO.
        return Ok((
            format!("{legacy_device_id:x}:{:x}", identity.VolumeSerialNumber),
            format!("{legacy_file_id:x}:{file_id:x}"),
        ));
    }
    Ok((
        format!("{legacy_device_id:x}"),
        format!("{legacy_file_id:x}"),
    ))
}

pub fn reveal_target(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().unwrap_or(path).to_path_buf()
    }
}

fn sanitize_display_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "Selected path".to_string()
    } else {
        trimmed.chars().take(160).collect()
    }
}

pub fn is_open_safe_artifact(path: &Path, path_type: NativePathType) -> bool {
    if path_type == NativePathType::Directory {
        return false;
    }
    let Some(ext) = path.extension().and_then(|ext| ext.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "txt" | "log" | "json" | "jsonl" | "csv" | "tsv" | "parquet" | "md"
    )
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum NetworkSharePolicy {
    Deny,
    AllowWsl,
    AllowAny,
}

fn classify_existing_path(path: &Path) -> Result<ClassifiedPath, String> {
    classify_path(path, NetworkSharePolicy::Deny)
}

fn classify_path(path: &Path, share_policy: NetworkSharePolicy) -> Result<ClassifiedPath, String> {
    let reject = |path: &Path| match share_policy {
        NetworkSharePolicy::AllowAny if is_network_path(path) => reject_nul(path),
        NetworkSharePolicy::AllowWsl if is_wsl_share_path(path) => {
            reject_nul(path)?;
            if is_wsl_virtual_fs_text(&path.to_string_lossy()) {
                return Err("Device and virtual filesystem paths are not supported.".to_string());
            }
            Ok(())
        }
        _ => reject_network_or_device_path(path),
    };
    reject(path)?;
    let symlink_metadata =
        fs::symlink_metadata(path).map_err(|e| format!("Path is not available: {e}"))?;
    if symlink_metadata.file_type().is_symlink() {
        return Err("Symlink paths are not supported for native intake.".to_string());
    }

    let canonical_path = path
        .canonicalize()
        .map_err(|e| format!("Path could not be resolved: {e}"))?;
    reject(&canonical_path)?;
    let canonical_symlink_metadata =
        fs::symlink_metadata(&canonical_path).map_err(|e| format!("Path is not available: {e}"))?;
    if canonical_symlink_metadata.file_type().is_symlink() {
        return Err("Symlink paths are not supported for native intake.".to_string());
    }
    let (path_type, size_bytes, modified_ms) = refresh_path_fingerprint(&canonical_path)?;
    let (device_id, file_id) = stable_path_identity(&canonical_path)?;
    let display_label = sanitize_display_label(
        canonical_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("Selected path"),
    );

    Ok(ClassifiedPath {
        canonical_path,
        path_kind: NativePathKind::Artifact,
        path_type,
        allowed_operations: vec![NativePathOperation::Reveal],
        display_label,
        size_bytes,
        modified_ms,
        device_id,
        file_id,
    })
}

fn ensure_artifact_root(kind: NativeArtifactKind, canonical_path: &Path) -> Result<(), String> {
    let Some(home) = dirs::home_dir() else {
        return Err("Could not determine home directory.".to_string());
    };
    let studio = crate::studio_home::studio_root_for_home(&home);
    let allowed_root = match kind {
        NativeArtifactKind::TrainingOutput => studio.join("outputs"),
        NativeArtifactKind::Export => studio.join("exports"),
        NativeArtifactKind::DatasetUpload => studio.join("assets").join("datasets").join("uploads"),
        NativeArtifactKind::RecipeArtifact => {
            studio.join("assets").join("datasets").join("recipes")
        }
        NativeArtifactKind::DiagnosticLog => studio.join("logs"),
    };
    let root = allowed_root
        .canonicalize()
        .map_err(|_| "Artifact root is not available.".to_string())?;
    if canonical_path == root || canonical_path.starts_with(&root) {
        Ok(())
    } else {
        Err("Artifact path is outside the allowed artifact root.".to_string())
    }
}

fn reject_sensitive_artifact(path: &Path) -> Result<(), String> {
    let has_sensitive_segment = path.components().any(|component| {
        let segment = component.as_os_str().to_string_lossy().to_ascii_lowercase();
        segment == "auth"
            || segment == "pid"
            || segment.starts_with("auth.db")
            || segment.starts_with("studio.db")
    });
    if has_sensitive_segment {
        return Err("Sensitive Unsloth state cannot be registered as an artifact.".to_string());
    }
    if let Some(ext) = path.extension().and_then(|ext| ext.to_str()) {
        if matches!(
            ext.to_ascii_lowercase().as_str(),
            "exe" | "dll" | "dylib" | "so" | "sh" | "bash" | "zsh" | "ps1" | "bat" | "cmd"
        ) {
            return Err(
                "Executable artifacts cannot be registered for native open/reveal.".to_string(),
            );
        }
    }
    Ok(())
}

fn reject_document_folder_root(path: &Path) -> Result<(), String> {
    if path.parent().is_none() {
        Err("A filesystem root cannot be linked.".to_string())
    } else {
        Ok(())
    }
}

pub(crate) fn reject_sensitive_document_folder(path: &Path) -> Result<(), String> {
    let has_sensitive_segment = path.components().any(|component| {
        matches!(
            component
                .as_os_str()
                .to_string_lossy()
                .to_ascii_lowercase()
                .as_str(),
            ".1password"
                | ".aws"
                | ".azure"
                | ".bitwarden"
                | ".config"
                | ".docker"
                | ".gcloud"
                | ".gnupg"
                | ".huggingface"
                | ".kaggle"
                | ".kube"
                | ".local"
                | ".modelscope"
                | ".mozilla"
                | ".ngc"
                | ".password-store"
                | ".pki"
                | ".ssh"
                | ".thunderbird"
                | "1password"
                | "bitwarden"
                | "keychains"
                | "keyrings"
                | "mozilla"
                | "thunderbird"
        )
    });
    if has_sensitive_segment {
        return Err(
            "Sensitive system or application folders cannot be linked as document sources."
                .to_string(),
        );
    }

    let mut sensitive_roots = Vec::new();
    if let Some(home) = dirs::home_dir() {
        if same_native_path(path, &home) {
            return Err(
                "The entire home folder cannot be linked as a document source.".to_string(),
            );
        }
        for relative in [".unsloth"] {
            sensitive_roots.push(home.join(relative));
        }
        // Canonical as well: callers pass canonical paths, which carry \\?\ on Windows.
        if let Some(chosen) = crate::studio_home::chosen_root_for_home(&home) {
            if let Ok(canonical) = chosen.canonicalize() {
                sensitive_roots.push(canonical);
            }
            sensitive_roots.push(chosen);
        }
    }
    if let Some(config) = dirs::config_dir() {
        sensitive_roots.push(config);
    }
    if let Some(data) = dirs::data_local_dir() {
        sensitive_roots.push(data);
    }

    #[cfg(unix)]
    sensitive_roots.extend(
        [
            "/boot", "/etc", "/root", "/run", "/usr", "/var/lib", "/var/run",
        ]
        .into_iter()
        .map(PathBuf::from),
    );
    #[cfg(target_os = "macos")]
    sensitive_roots.extend(
        ["/Library", "/System", "/private"]
            .into_iter()
            .map(PathBuf::from),
    );
    if cfg!(windows) && is_wsl_sensitive_linux_path(&path.to_string_lossy()) {
        return Err(
            "Sensitive system or application folders cannot be linked as document sources."
                .to_string(),
        );
    }
    #[cfg(windows)]
    for variable in ["WINDIR", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"] {
        if let Some(value) = std::env::var_os(variable) {
            sensitive_roots.push(PathBuf::from(value));
        }
    }

    if sensitive_roots.iter().any(|sensitive| {
        same_path_or_descendant(path, sensitive)
            && !(is_linux_removable_media_path(path)
                && same_native_path(sensitive, Path::new("/run")))
    }) {
        Err(
            "Sensitive system or application folders cannot be linked as document sources."
                .to_string(),
        )
    } else {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn is_linux_removable_media_path(path: &Path) -> bool {
    let media_root = Path::new("/run/media");
    path != media_root && path.starts_with(media_root)
}

#[cfg(not(target_os = "linux"))]
fn is_linux_removable_media_path(_path: &Path) -> bool {
    false
}

fn same_native_path(left: &Path, right: &Path) -> bool {
    #[cfg(windows)]
    {
        return left
            .to_string_lossy()
            .replace('/', "\\")
            .eq_ignore_ascii_case(&right.to_string_lossy().replace('/', "\\"));
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

fn same_path_or_descendant(path: &Path, root: &Path) -> bool {
    #[cfg(windows)]
    {
        let path = path
            .to_string_lossy()
            .replace('/', "\\")
            .to_ascii_lowercase();
        let root = root
            .to_string_lossy()
            .replace('/', "\\")
            .to_ascii_lowercase();
        return path == root
            || path
                .strip_prefix(&root)
                .is_some_and(|rest| rest.starts_with('\\'));
    }
    #[cfg(not(windows))]
    {
        path == root || path.starts_with(root)
    }
}

pub fn is_network_path(path: &Path) -> bool {
    cfg!(windows) && is_unc_text(&path.to_string_lossy())
}

fn is_wsl_share_path(path: &Path) -> bool {
    cfg!(windows) && is_wsl_share_text(&path.to_string_lossy())
}

fn unc_share_split(normalized: &str) -> Option<(bool, &str, &str, std::str::Split<'_, char>)> {
    let bytes = normalized.as_bytes();
    let verbatim = bytes
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(br"\\?\"));
    let share = if verbatim {
        bytes
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(br"\\?\unc\"))
            .then(|| &normalized[8..])
    } else {
        normalized.strip_prefix(r"\\")
    }?;
    let mut parts = share.split('\\');
    let server = parts.next()?;
    let name = parts.next()?;
    if matches!(server, "" | "." | "?") || matches!(name, "" | "." | "..") {
        return None;
    }
    Some((verbatim, server, name, parts))
}

fn is_wsl_share_parts(verbatim: bool, server: &str, name: &str) -> bool {
    (server.eq_ignore_ascii_case("wsl$") || server.eq_ignore_ascii_case("wsl.localhost"))
        && (verbatim || !name.trim_end_matches(['.', ' ']).is_empty())
}

fn wsl_share_subpath(text: &str) -> Option<Vec<String>> {
    let normalized = text.replace('/', "\\");
    let (verbatim, server, name, parts) = unc_share_split(&normalized)?;
    if !is_wsl_share_parts(verbatim, server, name) {
        return None;
    }
    let mut subpath = Vec::new();
    for segment in parts {
        match segment {
            "" | "." => continue,
            ".." => {
                subpath.pop();
            }
            other => {
                let clean = if verbatim {
                    other
                } else {
                    other.trim_end_matches(['.', ' '])
                };
                if !clean.is_empty() {
                    subpath.push(clean.to_ascii_lowercase());
                }
            }
        }
    }
    Some(subpath)
}

fn is_unc_text(text: &str) -> bool {
    unc_share_split(&text.replace('/', "\\")).is_some()
}

fn is_wsl_share_text(text: &str) -> bool {
    let normalized = text.replace('/', "\\");
    unc_share_split(&normalized)
        .is_some_and(|(verbatim, server, name, _)| is_wsl_share_parts(verbatim, server, name))
}

fn is_wsl_virtual_fs_text(text: &str) -> bool {
    wsl_share_subpath(text)
        .is_some_and(|subpath| matches!(subpath.first().map(String::as_str), Some("dev" | "proc" | "sys")))
}

fn is_wsl_sensitive_linux_path(text: &str) -> bool {
    let Some(subpath) = wsl_share_subpath(text) else {
        return false;
    };
    match (
        subpath.first().map(String::as_str),
        subpath.get(1).map(String::as_str),
    ) {
        (Some("boot" | "dev" | "etc" | "proc" | "root" | "run" | "sys" | "usr"), _) => true,
        (Some("var"), Some("lib" | "run")) => true,
        (Some("mnt"), None | Some("wsl" | "wslg")) => true,
        (Some("mnt"), Some(drive)) => {
            drive.len() == 1 && drive.as_bytes()[0].is_ascii_alphabetic()
        }
        _ => false,
    }
}

fn reject_nul(path: &Path) -> Result<(), String> {
    if path.to_string_lossy().contains('\0') {
        return Err("Path contains invalid NUL characters.".to_string());
    }
    Ok(())
}

fn reject_network_or_device_path(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        let normalized = text.replace('/', "\\").to_ascii_lowercase();
        if let Some(rest) = normalized.strip_prefix("\\\\?\\") {
            let bytes = rest.as_bytes();
            if !(bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'\\')
            {
                return Err("Network paths are not supported for native intake.".to_string());
            }
        } else if normalized.starts_with("\\\\") {
            return Err("Network paths are not supported for native intake.".to_string());
        }
    }
    #[cfg(unix)]
    {
        for root in ["/dev", "/proc", "/sys"] {
            if path.starts_with(root) {
                return Err("Device and virtual filesystem paths are not supported.".to_string());
            }
        }
    }
    reject_nul(path)
}

pub(crate) fn has_extension(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case(expected))
        .unwrap_or(false)
}

/// Serialises tests using XDG_DATA_HOME; set_var is process-wide.
#[cfg(test)]
pub(crate) static PROCESS_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn scratch_root() -> PathBuf {
    static ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| {
        let _guard = PROCESS_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let candidates = [
            Some(std::env::temp_dir()),
            std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_path_buf)),
            dirs::home_dir(),
        ];
        for candidate in candidates.into_iter().flatten() {
            // tempfile, not a PID name: another user could plant a symlink in a shared temp dir.
            let Ok(child) = tempfile::Builder::new()
                .prefix("unsloth-test-scratch-")
                .tempdir_in(&candidate)
            else {
                continue;
            };
            if fs::write(child.path().join("writable"), b"1").is_err() {
                continue;
            }
            if classify_native_document_folder(child.path()).is_ok() {
                // Kept: dropping it would delete it under every later test.
                return child.keep();
            }
        }
        // Fall back rather than skip, so the tests fail loudly.
        std::env::temp_dir()
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        scratch_root().join(format!(
            "unsloth-native-policy-{name}-{}-{nanos}-{seq}",
            std::process::id()
        ))
    }

    #[test]
    fn duplicate_download_names_stay_text_attachments() {
        for name in [
            "LICENSE(1)",
            "LICENSE (2)",
            "README copy",
            "README copy 2",
            "Makefile - Copy (3)",
            ".gitignore (1)",
        ] {
            assert!(is_text_attachment_name(Path::new(name)), "{name}");
        }
        for name in [
            "notes(1)",
            ".env (1)",
            "copy",
            "(1)",
            "LICENSE(x)",
            "notes.txt(1)",
        ] {
            assert!(!is_text_attachment_name(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn gguf_model_allows_validate_load_reveal() {
        let path = temp_path("model").with_extension("gguf");
        fs::write(&path, b"gguf").unwrap();
        let classified = classify_native_model_path(&path).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Model);
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::ValidateModel));
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::LoadModel));
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::Reveal));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn non_gguf_model_is_rejected() {
        let path = temp_path("model").with_extension("txt");
        fs::write(&path, b"not gguf").unwrap();
        assert!(classify_native_model_path(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn document_allows_attach_and_reveal_only() {
        let path = temp_path("doc").with_extension("pdf");
        fs::write(&path, b"%PDF-1.4").unwrap();
        let classified = classify_native_attachment_path(&path, false).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Attachment);
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::Attach));
        assert!(!classified
            .allowed_operations
            .contains(&NativePathOperation::LoadModel));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn image_allows_attach_and_reveal_only() {
        let path = temp_path("photo").with_extension("png");
        fs::write(&path, b"\x89PNG\r\n").unwrap();
        let classified = classify_native_attachment_path(&path, false).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Attachment);
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::Attach));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn unsupported_attachment_type_is_rejected() {
        let path = temp_path("doc").with_extension("exe");
        fs::write(&path, b"MZ").unwrap();
        assert!(classify_native_attachment_path(&path, false).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn extensionless_containerfile_is_an_attachment() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("Containerfile");
        fs::write(&path, b"FROM scratch").unwrap();

        let classified = classify_native_attachment_path(&path, false).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Attachment);
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::Attach));
    }

    #[test]
    fn binary_property_list_magic_is_detected() {
        assert!(is_binary_property_list(
            Path::new("settings.plist"),
            b"bplist00payload"
        ));
        assert!(!is_binary_property_list(
            Path::new("settings.plist"),
            b"<?xml version=\"1.0\"?>"
        ));
        assert!(!is_binary_property_list(
            Path::new("settings.txt"),
            b"bplist00payload"
        ));
        assert!(is_binary_property_list(
            Path::new("Localizable.strings"),
            b"bplist00payload"
        ));
        assert!(!is_binary_property_list(
            Path::new("Localizable.strings"),
            b"\"hello\" = \"world\";"
        ));
    }

    #[test]
    fn binary_vobsub_magic_is_detected() {
        assert!(is_binary_vobsub(
            Path::new("movie.sub"),
            b"\x00\x00\x01\xbapayload"
        ));
        assert!(!is_binary_vobsub(
            Path::new("movie.sub"),
            b"{1}{24}Subtitle"
        ));
        assert!(!is_binary_vobsub(
            Path::new("movie.txt"),
            b"\x00\x00\x01\xbapayload"
        ));
    }

    #[test]
    fn legacy_office_templates_are_detected_without_rejecting_text_templates() {
        let ole = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1payload";
        assert!(is_binary_office_template(Path::new("report.dot"), ole));
        assert!(is_binary_office_template(Path::new("deck.pot"), ole));
        assert!(!is_binary_office_template(
            Path::new("graph.dot"),
            b"digraph G { a -> b; }"
        ));
        assert!(!is_binary_office_template(
            Path::new("messages.pot"),
            b"msgid \"\"\nmsgstr \"\"\n"
        ));
        assert!(!is_binary_office_template(Path::new("deck.ppt"), ole));
    }

    #[test]
    fn compiled_fortran_modules_are_detected_without_rejecting_go_mod() {
        assert!(is_compiled_fortran_mod(
            Path::new("kinds.mod"),
            b"\x1f\x8b\x08\x00GFORTRAN module"
        ));
        assert!(!is_compiled_fortran_mod(
            Path::new("go.mod"),
            b"module example.com/app\n\ngo 1.22\n"
        ));
        assert!(!is_compiled_fortran_mod(
            Path::new("kinds.mod"),
            b"GFORTRAN module version '15'\n"
        ));
        assert!(!is_compiled_fortran_mod(
            Path::new("archive.gz"),
            b"\x1f\x8b\x08\x00"
        ));
    }

    #[test]
    fn tracker_mod_magic_is_detected_without_rejecting_text_modules() {
        let mut tracker = vec![0u8; 1084];
        tracker[1080..].copy_from_slice(b"M.K.");
        assert!(is_binary_tracker_mod(Path::new("track.mod"), &tracker));

        let mut soundtracker = vec![0u8; 600 + 1024 + 8];
        soundtracker[43] = 4; // Four big-endian words of sample data.
        soundtracker[45] = 64;
        soundtracker[470] = 1;
        soundtracker[471] = 120;
        assert!(is_binary_tracker_mod(
            Path::new("classic.mod"),
            &soundtracker
        ));

        let mut go_mod = b"module example.com/project\n".to_vec();
        go_mod.resize(1200, b' ');
        assert!(!is_binary_tracker_mod(Path::new("go.mod"), &go_mod));
        assert!(!is_binary_tracker_mod(Path::new("track.bin"), &tracker));
    }

    #[test]
    fn legacy_m3u_is_not_advertised_as_utf8_text() {
        assert!(!TEXT_ATTACHMENT_EXTS.contains(&"m3u"));
        assert!(TEXT_ATTACHMENT_EXTS.contains(&"m3u8"));
    }

    #[test]
    fn audio_attachments_are_accepted() {
        for ext in AUDIO_ATTACHMENT_EXTS {
            let path = temp_path("clip").with_extension(ext);
            fs::write(&path, b"ID3").unwrap();
            let classified = classify_native_attachment_path(&path, false)
                .unwrap_or_else(|error| panic!(".{ext} was rejected: {error}"));
            assert_eq!(classified.path_kind, NativePathKind::Attachment);
            assert!(classified
                .allowed_operations
                .contains(&NativePathOperation::Attach));
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn document_folder_is_directory_with_link_only_capability() {
        let path = temp_path("documents");
        fs::create_dir(&path).unwrap();
        let classified = classify_native_document_folder(&path).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::DocumentFolder);
        assert_eq!(classified.path_type, NativePathType::Directory);
        assert_eq!(
            classified.allowed_operations,
            vec![NativePathOperation::LinkDocuments]
        );
        let _ = fs::remove_dir(path);
    }

    #[test]
    fn document_folder_rejects_files_and_filesystem_root() {
        let file = temp_path("documents-file");
        fs::write(&file, b"not a folder").unwrap();
        assert!(classify_native_document_folder(&file).is_err());
        assert!(classify_native_document_folder(Path::new(std::path::MAIN_SEPARATOR_STR)).is_err());
        let _ = fs::remove_file(file);
    }

    #[test]
    fn document_folder_policy_allows_normal_home_subfolders_but_not_credentials() {
        let Some(home) = dirs::home_dir() else { return };
        assert!(reject_sensitive_document_folder(&home.join("Documents")).is_ok());
        assert!(reject_sensitive_document_folder(&home.join(".ssh")).is_err());
        assert!(reject_sensitive_document_folder(&home.join(".huggingface")).is_err());
        assert!(reject_sensitive_document_folder(&home.join("work").join(".local")).is_err());
        assert!(reject_sensitive_document_folder(&home.join("work").join("keyrings")).is_err());
        assert!(reject_sensitive_document_folder(&home.join(".unsloth").join("studio")).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn document_folder_policy_allows_linux_removable_media_under_run() {
        assert!(
            reject_sensitive_document_folder(Path::new("/run/media/user/USB/Documents")).is_ok()
        );
        assert!(reject_sensitive_document_folder(Path::new("/run/media")).is_err());
        assert!(reject_sensitive_document_folder(Path::new("/run/secrets")).is_err());
    }

    #[test]
    fn only_a_share_counts_as_a_network_path() {
        for share in [
            r"\\server\share\a.wav",
            r"\\?\UNC\server\share\a.wav",
            "//server/share/a.wav",
        ] {
            assert!(is_unc_text(share), "{share}");
        }
        for other in [
            r"C:\a.wav",
            r"\\?\C:\a.wav",
            r"\\.\pipe\a",
            r"\\?\GLOBALROOT\Device\a",
            r"\\?\UNC\.\pipe",
            r"\\server",
        ] {
            assert!(!is_unc_text(other), "{other}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_share_is_refused_before_it_is_touched_unless_it_was_dropped() {
        let share = Path::new(r"\\localhost\unsloth-no-such-share\a.wav");
        let refused = classify_native_attachment_path(share, false).unwrap_err();
        assert!(refused.contains("Network paths"), "{refused}");
        let missing = classify_native_attachment_path(share, true).unwrap_err();
        assert!(!missing.contains("Network paths"), "{missing}");
        assert!(classify_native_attachment_path(Path::new(r"\\.\C:"), true).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_unc_is_rejected_but_mapped_drive_spelling_is_allowed() {
        assert!(reject_network_or_device_path(Path::new(r"\\server\share\documents")).is_err());
        assert!(reject_network_or_device_path(Path::new(r"Z:\documents")).is_ok());
    }

    #[test]
    fn only_wsl_shares_with_a_distro_name_match_wsl_share_text() {
        for share in [
            r"\\wsl$\Ubuntu\home\u",
            r"\\wsl.localhost\Ubuntu\home\u",
            r"\\?\UNC\wsl$\Ubuntu\home\u",
            r"\\?\UNC\wsl.localhost\Ubuntu\home\u",
            "//?/UNC/wsl.localhost/Ubuntu/home/u",
            "//wsl$/Ubuntu/home/u",
            r"\\WSL.LOCALHOST\Debian\work",
        ] {
            assert!(is_wsl_share_text(share), "{share}");
            assert!(is_unc_text(share), "{share}");
        }
        for other in [
            r"\\server\share\docs",
            r"\\.\UNC\wsl$\Ubuntu\a",
            r"\\wsl$",
            r"\\wsl$\",
            r"\\wsl$\.",
            r"\\wsl$\..",
            r"\\wsl$\.\a",
            r"\\wsl$\..\a",
            r"\\wsl$\. \home\u",
            r"\\wsl$\.. \home\u",
            r"\\wsl.localhost.evil\Ubuntu\a",
            r"\\.\pipe\a",
            r"\\?\GLOBALROOT\Device\a",
            r"\\?\UNC\.\pipe",
        ] {
            assert!(!is_wsl_share_text(other), "{other}");
        }
    }

    #[test]
    fn wsl_linux_system_paths_are_rejected_as_sensitive() {
        for virtual_fs in [
            r"\\wsl$\Ubuntu\proc",
            r"\\wsl$\Ubuntu\proc.",
            r"\\wsl$\Ubuntu\proc ",
            r"\\wsl.localhost\Ubuntu\home\..\proc.",
            r"\\wsl$\Ubuntu\dev.",
            r"\\wsl.localhost\Ubuntu\sys",
            r"\\wsl$\Ubuntu\dev",
            r"\\wsl.localhost\Ubuntu\home\..\proc",
            r"\\wsl$\Ubuntu\.\dev",
        ] {
            assert!(is_wsl_virtual_fs_text(virtual_fs), "{virtual_fs}");
            assert!(is_wsl_sensitive_linux_path(virtual_fs), "{virtual_fs}");
        }
        assert!(!is_wsl_virtual_fs_text(r"\\wsl$\Ubuntu\home\u\proj"));
        for denied in [
            r"\\wsl$\Ubuntu\etc",
            r"\\wsl$\Ubuntu\etc.",
            r"\\wsl$\Ubuntu\.\etc",
            r"\\wsl.localhost\Ubuntu\proc\1",
            r"\\wsl$\Ubuntu\sys",
            r"\\wsl$\Ubuntu\dev",
            r"\\wsl$\Ubuntu\boot",
            r"\\wsl$\Ubuntu\root",
            r"\\wsl$\Ubuntu\run",
            r"\\wsl$\Ubuntu\usr",
            r"\\?\UNC\wsl.localhost\Ubuntu\var\lib\apt",
            r"\\wsl$\Ubuntu\var\.\lib",
            r"\\wsl$\Ubuntu\var\lib.",
            r"\\wsl$\Ubuntu\var\run",
            r"\\wsl$\Ubuntu\mnt",
            r"\\wsl$\Ubuntu\mnt\wsl",
            r"\\wsl$\Ubuntu\mnt\wslg",
            r"\\wsl$\Ubuntu\mnt\c",
            r"\\wsl$\Ubuntu\mnt\c.",
            r"\\wsl$\Ubuntu\mnt\c\Windows",
            r"\\wsl$\Ubuntu\mnt\c\Users\me\.unsloth",
        ] {
            assert!(is_wsl_sensitive_linux_path(denied), "{denied}");
        }
        for allowed in [
            r"\\wsl$\Ubuntu\home\u\projects\demo",
            r"\\wsl.localhost\Ubuntu\var\tmp\work",
            r"\\wsl$\Ubuntu\mnt\data\proj",
            r"\\wsl$\Ubuntu\etc-backup",
            r"\\server\share\etc",
        ] {
            assert!(!is_wsl_sensitive_linux_path(allowed), "{allowed}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn wsl_share_is_allowed_only_for_document_folders() {
        let wsl = Path::new(r"\\wsl$\unsloth-no-such-distro\home\demo");
        let folder_err = classify_native_document_folder(wsl).unwrap_err();
        assert!(!folder_err.contains("Network paths"), "{folder_err}");
        let proc_err = classify_native_document_folder(Path::new(r"\\wsl$\Ubuntu\proc"))
            .unwrap_err();
        assert!(proc_err.contains("Device and virtual filesystem"), "{proc_err}");
        let remote_err =
            classify_native_document_folder(Path::new(r"\\server\share\docs")).unwrap_err();
        assert!(remote_err.contains("Network paths"), "{remote_err}");
        assert!(classify_native_model_path(wsl)
            .unwrap_err()
            .contains("Network paths"));
        assert!(classify_native_dataset_path(wsl)
            .unwrap_err()
            .contains("Network paths"));
    }

    #[cfg(unix)]
    #[test]
    fn document_folder_rejects_symlinks_and_sensitive_directories() {
        use std::os::unix::fs::symlink;

        let target = temp_path("documents-target");
        let link = temp_path("documents-link");
        fs::create_dir(&target).unwrap();
        symlink(&target, &link).unwrap();
        assert!(classify_native_document_folder(&link).is_err());
        assert!(classify_native_document_folder(Path::new("/etc")).is_err());
        let _ = fs::remove_file(link);
        let _ = fs::remove_dir(target);
    }

    #[test]
    fn training_dataset_allows_import_and_reveal_only() {
        let path = temp_path("dataset").with_extension("jsonl");
        fs::write(&path, b"{\"text\":\"hello\"}\n").unwrap();
        let classified = classify_native_dataset_path(&path).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Dataset);
        assert!(classified
            .allowed_operations
            .contains(&NativePathOperation::DatasetImport));
        assert!(!classified
            .allowed_operations
            .contains(&NativePathOperation::Attach));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn a_folder_is_a_training_dataset_too() {
        let folder = temp_path("dataset_folder");
        fs::create_dir_all(&folder).unwrap();
        let classified = classify_native_dataset_path(&folder).unwrap();
        assert_eq!(classified.path_kind, NativePathKind::Dataset);
        assert_eq!(classified.path_type, NativePathType::Directory);
        let _ = fs::remove_dir(folder);
        assert!(classify_native_dataset_path(Path::new("/")).is_err());
    }

    #[test]
    fn unsupported_training_dataset_type_is_rejected() {
        let path = temp_path("dataset").with_extension("exe");
        fs::write(&path, b"MZ").unwrap();
        assert!(classify_native_dataset_path(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn sensitive_artifact_names_require_an_exact_path_segment() {
        for path in [
            Path::new("/outputs/pid/metrics.json"),
            Path::new("/outputs/auth/credentials.json"),
            Path::new("/outputs/studio.db"),
            Path::new("/outputs/auth.db.backup"),
        ] {
            assert!(reject_sensitive_artifact(path).is_err());
        }
        for path in [
            Path::new("/outputs/pid_sweep_3/metrics.json"),
            Path::new("/outputs/auth_results/metrics.json"),
            Path::new("/outputs/studio_database/metrics.json"),
        ] {
            assert!(reject_sensitive_artifact(path).is_ok());
        }
    }
}
