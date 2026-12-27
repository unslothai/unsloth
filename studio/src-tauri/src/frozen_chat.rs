// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Which chat was open when the page froze or its process ended. A page in that chat may be the
//! cause, so after the reload all its pages wait for a click (live/frozen-chat.ts reads the note).

use log::warn;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use tauri::Manager;
use url::{Position, Url};

use crate::gpu_rendering::config_dir;
use crate::nvidia_video_memory::remove_if_present;

const NOTE_FILE: &str = "frozen-chat-v1.json";

#[derive(Serialize, Deserialize)]
struct Note {
    address: String,
}

#[derive(Default)]
pub struct LastChat(Mutex<Option<String>>);

fn chat_address(address: &str) -> Option<String> {
    let url = Url::parse(address).ok()?;
    let names_chat = url.path() == "/chat"
        && url
            .query_pairs()
            .any(|(name, value)| matches!(&*name, "thread" | "compare") && !value.is_empty());
    names_chat.then(|| url[Position::BeforePath..Position::AfterQuery].to_owned())
}

fn write_note(config_dir: &Path, address: String) -> std::io::Result<()> {
    crate::gpu_rendering::write_atomically(
        &config_dir.join(NOTE_FILE),
        &serde_json::to_vec(&Note { address })?,
    )
}

fn read_note(config_dir: &Path) -> Option<String> {
    let contents = fs::read(config_dir.join(NOTE_FILE)).ok()?;
    let note = serde_json::from_slice::<Note>(&contents).ok()?;
    Some(note.address)
}

fn delete_note(config_dir: &Path) -> std::io::Result<()> {
    remove_if_present(&config_dir.join(NOTE_FILE))
}

pub fn address_changed(app: &tauri::AppHandle, address: &str) {
    let Some(chat) = chat_address(address) else {
        return;
    };
    let last = app.state::<LastChat>();
    *last.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(chat);
}

pub fn save(app: &tauri::AppHandle) -> Option<String> {
    let last = app.state::<LastChat>();
    let chat = last
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let dir = match config_dir(app) {
        Ok(dir) => dir,
        Err(error) => {
            warn!("{error}");
            return None;
        }
    };
    let older = read_note(&dir);
    if let Some(chat) = chat {
        if let Err(error) = write_note(&dir, chat) {
            warn!("Could not save which chat was open: {error}");
        }
    }
    older
}

pub fn take_back(app: &tauri::AppHandle, older: Option<String>) {
    let taken = config_dir(app).and_then(|dir| {
        match older {
            Some(address) => write_note(&dir, address),
            None => delete_note(&dir),
        }
        .map_err(|error| error.to_string())
    });
    if let Err(error) = taken {
        warn!("Could not take back the note of a frozen chat: {error}");
    }
}

#[tauri::command]
pub fn frozen_chat_read(
    webview: tauri::Webview,
    app: tauri::AppHandle,
) -> Result<Option<String>, String> {
    crate::native_intents::ensure_main_window(&webview)?;
    Ok(read_note(&config_dir(&app)?))
}

#[tauri::command]
pub fn frozen_chat_clear(webview: tauri::Webview, app: tauri::AppHandle) -> Result<(), String> {
    crate::native_intents::ensure_main_window(&webview)?;
    delete_note(&config_dir(&app)?)
        .map_err(|error| format!("Could not delete the note of a frozen chat: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_address_that_names_a_chat_counts() {
        for (address, chat) in [
            ("tauri://localhost/chat?thread=abc", "/chat?thread=abc"),
            (
                "http://localhost:5173/chat?project=p&thread=%22123%22&live=true#end",
                "/chat?project=p&thread=%22123%22&live=true",
            ),
        ] {
            assert_eq!(chat_address(address).as_deref(), Some(chat), "{address}");
        }
        for address in [
            "tauri://localhost/chat",
            "tauri://localhost/chat?thread=",
            "tauri://localhost/chat?q=thread",
            "tauri://localhost/hub?thread=abc",
            "about:blank",
        ] {
            assert_eq!(chat_address(address), None, "{address}");
        }
    }

    #[test]
    fn the_note_outlives_the_app_until_it_is_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let config_dir = dir.path().join("config");
        assert_eq!(read_note(&config_dir), None);
        write_note(&config_dir, "/chat?thread=old".into()).unwrap();
        write_note(&config_dir, "/chat?thread=new".into()).unwrap();
        assert_eq!(read_note(&config_dir).as_deref(), Some("/chat?thread=new"));
        delete_note(&config_dir).unwrap();
        assert_eq!(read_note(&config_dir), None);
        delete_note(&config_dir).unwrap();
    }
}
