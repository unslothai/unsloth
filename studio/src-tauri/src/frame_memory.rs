// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! GTK 3 makes a new paint buffer for every frame the GPU draws. glibc keeps a freed block for reuse only below
//! 32 MiB, so a 4K window at 150% scaling, 56 MiB per frame, faulted all of it in again each time (#28484).

use gtk::prelude::*;
use log::info;
use std::cell::Cell;
use std::os::raw::c_int;
use std::rc::Rc;

/// `DEFAULT_MMAP_THRESHOLD_MAX` of 64-bit glibc.
const GLIBC_REUSES: usize = 32 << 20;
/// 8K at 150% scaling is 225 MiB.
const LARGEST_FRAME: usize = 256 << 20;

/// The block size from which malloc may go to the system, so that this window's frames are reused.
/// None where glibc reuses them by itself.
fn mmap_threshold(width: i32, height: i32, scale: i32) -> Option<c_int> {
    let pixels = |points: i32| usize::try_from(points.checked_mul(scale)?).ok();
    let frame = pixels(width)?
        .checked_mul(pixels(height)?)?
        .checked_mul(4)?;
    // The page holds malloc's own header.
    if frame + 4096 <= GLIBC_REUSES || frame > LARGEST_FRAME {
        return None;
    }
    c_int::try_from(frame + (1 << 20)).ok()
}

/// Raises malloc's limits to the window's frame size, for this process only: a variable would reach the backend too.
pub fn reuse_frames(window: &gtk::ApplicationWindow) {
    let raised = Rc::new(Cell::new(0));
    let check = move |window: &gtk::ApplicationWindow| {
        let (size, scale) = (window.allocation(), window.scale_factor());
        let Some(threshold) = mmap_threshold(size.width(), size.height(), scale) else {
            return;
        };
        if threshold <= raised.get() {
            return;
        }
        raised.set(threshold);
        // Twice, as glibc sets it below 32 MiB. Before 2.35 the first call is refused and nothing changes.
        let set = unsafe {
            libc::mallopt(libc::M_MMAP_THRESHOLD, threshold) == 1
                && libc::mallopt(libc::M_TRIM_THRESHOLD, threshold * 2) == 1
        };
        info!(
            "Large frames: {}x{} at scale {scale}, memory reused up to {} MiB: {set}",
            size.width(),
            size.height(),
            threshold >> 20
        );
    };
    let on_scale = check.clone();
    window.connect_size_allocate(move |window, _| check(window));
    window.connect_scale_factor_notify(on_scale);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_glibc_reuses_by_itself_change_nothing() {
        // 4K at 100% and at 200% scaling, a small window, and one that has no size yet.
        for (width, height, scale) in [
            (3840, 2160, 1),
            (1920, 1080, 2),
            (760, 560, 1),
            (1, 1, 1),
            (0, 0, 1),
        ] {
            assert_eq!(
                mmap_threshold(width, height, scale),
                None,
                "{width}x{height} at {scale}"
            );
        }
    }

    #[test]
    fn larger_frames_fit_below_the_threshold() {
        // 4K at 150% (as 5K at 200%) and 125%, 5K at 100%, 8K at 150%.
        for (width, height, scale) in [
            (2560, 1440, 2),
            (3072, 1728, 2),
            (5120, 2880, 1),
            (5120, 2880, 2),
        ] {
            let threshold = mmap_threshold(width, height, scale).expect("a frame above 32 MiB");
            let frame = width * scale * height * scale * 4;
            assert!(threshold > frame + 4096, "{threshold} for {frame}");
            assert!(threshold.checked_mul(2).is_some());
        }
        // Exactly 32 MiB with malloc's header is already too large for glibc.
        assert!(mmap_threshold(4096, 2048, 1).is_some());
    }

    #[test]
    fn impossible_sizes_change_nothing() {
        for (width, height, scale) in [
            (-1, 1080, 1),
            (16_384, 16_384, 2),
            (i32::MAX, i32::MAX, i32::MAX),
        ] {
            assert_eq!(mmap_threshold(width, height, scale), None);
        }
    }

    #[test]
    fn a_freed_frame_is_reused_after_raising_the_limits() {
        let faults = || {
            let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
            unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
            usage.ru_minflt
        };
        let frame = 2560 * 2 * 1440 * 2 * 4;
        let draw = || std::hint::black_box(vec![1u8; frame]);
        let threshold = mmap_threshold(2560, 1440, 2).unwrap();
        if unsafe { libc::mallopt(libc::M_MMAP_THRESHOLD, threshold) } != 1 {
            return; // glibc before 2.35
        }
        unsafe { libc::mallopt(libc::M_TRIM_THRESHOLD, threshold * 2) };
        // Test threads have arenas of their own, which cannot hold a frame: malloc falls back to the main one.
        draw();
        draw();
        let before = faults();
        for _ in 0..10 {
            draw();
        }
        let per_frame = (faults() - before) / 10;
        assert!(per_frame < 1000, "{per_frame} page faults per frame");
    }
}
