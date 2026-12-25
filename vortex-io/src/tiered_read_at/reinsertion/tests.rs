// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::pin::pin;

use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::*;

const RAM: usize = 4 * PAGE;

fn state() -> State {
    State {
        blocks: Weak::new(),
        sets: Box::new([[Slot::EMPTY; WAYS]]),
        now: 0,
        ram: RAM as u64,
        credit: 0,
        limit: (16 * RAM) as u64,
        closing: false,
        stats: Some(ReinsertionStats::default()),
    }
}

#[test]
fn only_a_recent_spaced_return_earns_one_copy() {
    let mut h = state();
    h.fill(0, RAM);
    assert!(h.select(0, PAGE).is_none());
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    assert!(h.select(0, PAGE).is_none());
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    assert!(h.select(0, PAGE).is_none());
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM - PAGE);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    assert!(h.select(0, PAGE).is_some());
    assert!(h.select(0, PAGE).is_none());
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    h.fill(0, PAGE);
    assert!(h.select(0, PAGE).is_none());
}

#[test]
fn expiry_and_return_windows_include_their_boundaries() {
    for (gap, age, keep) in [
        (8 * RAM, 4 * RAM, true),
        (8 * RAM + 1, 0, false),
        (RAM, 4 * RAM + 1, false),
    ] {
        let mut h = state();
        h.fill(1, RAM);
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
        h.hit(1, [0; BLOCK_KEY_BYTES], gap - PAGE);
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
        h.advance(age);
        assert_eq!(h.select(0, PAGE).is_some(), keep);
    }
}

#[test]
fn budget_rounds_up_and_cannot_be_replenished_by_hits() {
    let mut h = state();
    h.limit = (4 * PAGE) as u64;
    h.fill(1, 2 * RAM);
    for _ in 0..3 {
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
        h.hit(1, [0; BLOCK_KEY_BYTES], RAM - PAGE);
    }
    assert!(h.select(0, PAGE + 1).is_some());
    assert_eq!(h.credit, 0);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    assert!(h.select(0, 1).is_none());
    let stats = h.stats.unwrap_or_default();
    assert_eq!(stats.over_budget, 1);
    assert_eq!(stats.selected, 1);
    assert_eq!(stats.selected_aligned_bytes, (2 * PAGE) as u64);
    h.fill(1, RAM);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE);
    h.closing = true;
    assert!(h.select(0, 1).is_none());
}

#[test]
fn set_pressure_and_clock_wrap_forget_old_hashes() {
    let mut h = state();
    h.fill(2, RAM);
    h.hit(1, [0; BLOCK_KEY_BYTES], PAGE);
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM);
    for hash in 2..=(WAYS as u64 + 1) {
        h.hit(hash, [0; BLOCK_KEY_BYTES], PAGE);
    }
    assert!(h.select(1, PAGE).is_none());
    h.hit(2, [0; BLOCK_KEY_BYTES], RAM);
    h.now = u64::MAX;
    h.hit(2, [0; BLOCK_KEY_BYTES], PAGE);
    assert!(h.select(2, PAGE).is_none());
    assert_eq!(h.now, PAGE as u64);
}

#[test]
fn hash_collision_and_concurrent_fill_cannot_inherit_a_return() {
    let mut h = state();
    h.fill(7, RAM);
    h.hit(7, [1; BLOCK_KEY_BYTES], PAGE);
    h.hit(7, [2; BLOCK_KEY_BYTES], RAM);
    assert!(h.select(7, PAGE).is_none());
    h.hit(7, [2; BLOCK_KEY_BYTES], RAM);
    let time = h.now;
    assert_eq!(h.select(7, PAGE), Some(([2; BLOCK_KEY_BYTES], time)));
    assert!(h.still_current(7, time));
    h.fill(7, PAGE);
    h.hit(7, [2; BLOCK_KEY_BYTES], PAGE);
    assert!(!h.still_current(7, time));
}

#[tokio::test]
async fn shutdown_stops_selection_and_drains_pending_copies() -> VortexResult<()> {
    let reuse = RecentReuse::new(
        TieredReadOptions {
            memory_bytes: RAM,
            disk_bytes: 16 * DISK_REGION_BYTES,
            block_bytes: PAGE,
            in_flight_bytes: PAGE,
            max_range_bytes: PAGE,
            concurrency: NonZeroUsize::MIN,
        },
        false,
    );
    let filter = reuse.filter();
    let weak = Arc::downgrade(&reuse.0);
    let pending = reuse
        .0
        .pending
        .acquire()
        .await
        .map_err(|e| vortex_err!("Copy slots closed: {e}"))?;
    {
        let mut stop = pin!(reuse.stop());
        assert!(futures::poll!(&mut stop).is_pending());
        assert!(reuse.0.state.lock().closing);
        assert!(reuse.stats().is_none());
        drop(pending);
        stop.await;
    }
    drop(reuse);
    assert!(weak.upgrade().is_none());
    drop(filter);
    Ok(())
}
