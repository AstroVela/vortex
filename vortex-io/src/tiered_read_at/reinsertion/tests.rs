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
        policy: ReinsertionPolicy::Recent,
        blocks: Weak::new(),
        sets: Box::new([[Slot::EMPTY; WAYS]]),
        now: 0,
        ram: RAM as u64,
        credit: 0,
        limit: (16 * RAM) as u64,
        closing: false,
        stats: Some(ReinsertionStats::default()),
        unhit: HashMap::default(),
    }
}

#[test]
fn deferred_accepts_the_same_spaced_return_window_as_recent() {
    let key = [8; BLOCK_KEY_BYTES];
    for (gap, eligible) in [
        (RAM - 1, false),
        (RAM, true),
        (4 * RAM + PAGE, true),
        (8 * RAM, true),
        (8 * RAM + 1, false),
    ] {
        let mut h = state();
        h.policy = ReinsertionPolicy::Deferred;
        h.fill(0, 8 * RAM);
        h.hit(7, key, PAGE, Source::Memory);
        h.advance(gap - PAGE);
        h.hit(7, key, PAGE, Source::Memory);
        assert_eq!(h.select(7, PAGE, |_| false).is_some(), eligible);
        assert!(h.select(7, PAGE, |_| false).is_none());
    }
}

#[test]
fn only_hits_after_deferral_can_spend_reserved_credit() {
    let mut h = state();
    h.policy = ReinsertionPolicy::Deferred;
    h.limit = 8 * PAGE as u64;
    h.fill(9, 4 * PAGE);
    let key = [7; BLOCK_KEY_BYTES];
    h.hit(7, key, RAM, Source::Memory);
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| false).is_some());
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| false).is_none());
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| true).is_none());
    assert!(h.evict(7, &key, Event::Evict, PAGE, || false).is_none());
    assert_eq!(h.credit, 2 * PAGE as u64);
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| true).is_none());
    h.hit(7, key, PAGE, Source::Memory);
    assert_eq!(
        h.evict(7, &key, Event::Evict, PAGE, || false),
        Some(PAGE as u64)
    );
    assert_eq!(h.credit, 0);
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| true).is_none());
    h.hit(7, key, PAGE, Source::Memory);
    assert!(h.evict(7, &key, Event::Evict, PAGE, || false).is_none());
    let stats = h.stats.unwrap_or_default();
    assert_eq!(stats.selected, 2);
    assert_eq!(stats.reserved_skips, 2);
    assert_eq!(stats.reserved_enqueues, 1);
    assert_eq!(stats.reserved_aligned_bytes, PAGE as u64);
    assert_eq!(stats.over_budget, 3);
}

#[test]
fn deferred_copies_charge_only_fresh_evictions_once() {
    let key = [7; BLOCK_KEY_BYTES];
    for (reason, age, keep) in [
        (Event::Evict, 4 * RAM, true),
        (Event::Evict, 4 * RAM + 1, false),
        (Event::Replace, 0, false),
        (Event::Remove, 0, false),
        (Event::Clear, 0, false),
    ] {
        let mut h = state();
        h.policy = ReinsertionPolicy::Deferred;
        h.fill(0, 2 * RAM);
        h.hit(7, key, RAM, Source::Memory);
        h.hit(7, key, RAM, Source::Memory);
        h.hit(7, key, RAM, Source::Memory);
        assert!(h.select(7, PAGE + 1, |k| k == &key).is_none());
        assert_eq!(h.credit, (2 * RAM) as u64);
        h.hit(7, key, RAM, Source::Memory);
        assert!(h.select(7, 1, |_| false).is_none());
        h.advance(age);
        assert!(
            h.evict(7, &[8; BLOCK_KEY_BYTES], Event::Evict, PAGE + 1, || false)
                .is_none()
        );
        assert_eq!(
            h.evict(7, &key, reason, PAGE + 1, || false),
            keep.then_some((2 * PAGE) as u64)
        );
        assert!(h.evict(7, &key, Event::Evict, PAGE + 1, || false).is_none());
        let stats = h.stats.unwrap_or_default();
        assert_eq!(stats.deferred, 1);
        assert_eq!(stats.selected, u64::from(keep));
        assert_eq!(
            stats.selected_aligned_bytes,
            if keep { (2 * PAGE) as u64 } else { 0 }
        );
    }
}

#[test]
fn a_racing_disk_promotion_does_not_qualify_for_reserved_credit() {
    let key = [4; BLOCK_KEY_BYTES];
    for memory_hit in [false, true] {
        let mut h = state();
        h.policy = ReinsertionPolicy::Deferred;
        h.fill(0, 2 * PAGE);
        h.hit(4, key, RAM, Source::Disk);
        h.hit(4, key, RAM, Source::Disk);
        assert!(h.select(4, PAGE, |_| true).is_none());
        assert_eq!(h.stats.unwrap_or_default().deferred, 1);
        h.hit(4, key, PAGE, Source::Disk);
        if memory_hit {
            h.hit(4, key, PAGE, Source::Memory);
        }
        assert_eq!(
            h.evict(4, &key, Event::Evict, PAGE, || false),
            memory_hit.then_some(PAGE as u64)
        );
        let stats = h.stats.unwrap_or_default();
        assert_eq!(stats.reserved_skips, u64::from(!memory_hit));
        assert_eq!(stats.reserved_enqueues, u64::from(memory_hit));
        assert_eq!(
            stats.reserved_aligned_bytes,
            u64::from(memory_hit) * PAGE as u64
        );
    }
}

#[test]
fn a_newer_resident_copy_revokes_the_marker_before_charging() {
    let key = [7; BLOCK_KEY_BYTES];
    let mut h = state();
    h.policy = ReinsertionPolicy::Deferred;
    h.fill(2, 8 * RAM);
    h.hit(7, key, RAM, Source::Memory);
    h.hit(7, key, RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| true).is_none());
    h.hit(7, key, PAGE, Source::Memory);
    let credit = h.credit;
    assert!(h.evict(7, &key, Event::Evict, PAGE, || true).is_none());
    assert_eq!(h.credit, credit);
    assert!(h.evict(7, &key, Event::Evict, PAGE, || false).is_none());
    let stats = h.stats.unwrap_or_default();
    assert_eq!(stats.deferred, 1);
    assert_eq!(stats.selected, 0);
    assert_eq!(stats.selected_aligned_bytes, 0);
    assert_eq!(stats.over_budget, 0);
}

#[test]
fn deferred_copies_expire_on_refill_shutdown_or_clock_reset() {
    let key = [0; BLOCK_KEY_BYTES];
    for action in 0..4 {
        let mut h = state();
        h.policy = ReinsertionPolicy::Deferred;
        h.fill(2, 8 * RAM);
        h.hit(7, key, RAM, Source::Memory);
        h.hit(7, key, RAM, Source::Memory);
        h.hit(7, key, RAM, Source::Memory);
        assert!(h.select(7, PAGE, |_| true).is_none());
        assert_eq!(h.stats.unwrap_or_default().deferred, 1);
        match action {
            0 => h.fill(7, PAGE),
            1 => h.closing = true,
            2 => {
                h.now = DEFERRED - 1;
                h.advance(PAGE);
            }
            _ => {}
        }
        assert_eq!(
            h.evict(7, &key, Event::Evict, PAGE, || false),
            (action == 3).then_some(PAGE as u64)
        );
        assert_eq!(h.stats.unwrap_or_default().over_budget, 0);
    }
}

#[test]
fn only_the_first_verified_disk_return_after_each_submission_counts() {
    let mut h = state();
    let key = [0; BLOCK_KEY_BYTES];
    h.submitted(key, 4096, false);
    h.hit(7, key, RAM, Source::Memory);
    h.disk_hit(&[1; BLOCK_KEY_BYTES], 1);
    assert_eq!(h.stats.unwrap_or_default().disk_rehits, 0);
    h.disk_hit(&key, 1);
    h.disk_hit(&key, 1);
    h.submitted(key, 8192, true);
    h.submitted(key, 8192, true);
    assert_eq!(h.stats.unwrap_or_default().disk_rehits, 1);
    h.disk_hit(&key, 3);
    let stats = h.stats.unwrap_or_default();
    assert_eq!(stats.enqueue_attempts, 3);
    assert_eq!(stats.eviction_enqueues, 2);
    assert_eq!(stats.eviction_aligned_bytes, 16384);
    assert_eq!(stats.eviction_rehits, 1);
    assert_eq!(stats.eviction_rehit_aligned_bytes, 8192);
    assert_eq!(stats.disk_rehits, 2);
    assert_eq!(stats.tracking_gaps, 0);
    assert_eq!(stats.enqueued_aligned_bytes, 20480);
    assert_eq!(stats.rehit_aligned_bytes, 12288);
    assert!(h.unhit.is_empty());
}

#[test]
fn cancelled_or_overlapping_probes_invalidate_even_a_later_retry() {
    let key = [0; BLOCK_KEY_BYTES];
    for cancel in [true, false] {
        let h = Mutex::new(state());
        let probe = Probe {
            state: &h,
            generation: Some(0),
        };
        if cancel {
            drop(probe);
            h.lock().submitted(key, 4096, false);
        } else {
            h.lock().submitted(key, 4096, false);
            if let Some(generation) = probe.finish() {
                h.lock().disk_hit(&key, generation);
            }
        }
        h.lock().disk_hit(&key, 1);
        let stats = h.lock().stats.unwrap_or_default();
        assert_eq!(stats.tracking_gaps, 1);
        assert_eq!(stats.disk_rehits, 0);
        assert_eq!(stats.enqueue_attempts, 1);
    }
}

#[test]
fn only_a_recent_spaced_return_earns_one_copy() {
    let mut h = state();
    h.fill(0, RAM);
    assert!(h.select(0, PAGE, |_| false).is_none());
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    assert!(h.select(0, PAGE, |_| false).is_none());
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    assert!(h.select(0, PAGE, |_| false).is_none());
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM - PAGE, Source::Memory);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    assert!(h.select(0, PAGE, |_| false).is_some());
    assert!(h.select(0, PAGE, |_| false).is_none());
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM, Source::Memory);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    h.fill(0, PAGE);
    assert!(h.select(0, PAGE, |_| false).is_none());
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
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
        h.hit(1, [0; BLOCK_KEY_BYTES], gap - PAGE, Source::Memory);
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
        h.advance(age);
        assert_eq!(h.select(0, PAGE, |_| false).is_some(), keep);
    }
}

#[test]
fn budget_rounds_up_and_cannot_be_replenished_by_hits() {
    let mut h = state();
    h.limit = (4 * PAGE) as u64;
    h.fill(1, 2 * RAM);
    for _ in 0..3 {
        h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
        h.hit(1, [0; BLOCK_KEY_BYTES], RAM - PAGE, Source::Memory);
    }
    assert!(h.select(0, PAGE + 1, |_| false).is_some());
    assert_eq!(h.credit, 0);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    assert!(h.select(0, 1, |_| false).is_none());
    let stats = h.stats.unwrap_or_default();
    assert_eq!(stats.over_budget, 1);
    assert_eq!(stats.selected, 1);
    assert_eq!(stats.selected_aligned_bytes, (2 * PAGE) as u64);
    h.fill(1, RAM);
    h.hit(0, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    h.closing = true;
    assert!(h.select(0, 1, |_| false).is_none());
}

#[test]
fn set_pressure_and_clock_wrap_forget_old_hashes() {
    let mut h = state();
    h.fill(2, RAM);
    h.hit(1, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    h.hit(1, [0; BLOCK_KEY_BYTES], RAM, Source::Memory);
    for hash in 2..=(WAYS as u64 + 1) {
        h.hit(hash, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    }
    assert!(h.select(1, PAGE, |_| false).is_none());
    h.hit(2, [0; BLOCK_KEY_BYTES], RAM, Source::Memory);
    h.now = u64::MAX;
    h.hit(2, [0; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    assert!(h.select(2, PAGE, |_| false).is_none());
    assert_eq!(h.now, PAGE as u64);
}

#[test]
fn hash_collision_and_concurrent_fill_cannot_inherit_a_return() {
    let mut h = state();
    h.fill(7, RAM);
    h.hit(7, [1; BLOCK_KEY_BYTES], PAGE, Source::Memory);
    h.hit(7, [2; BLOCK_KEY_BYTES], RAM, Source::Memory);
    assert!(h.select(7, PAGE, |_| false).is_none());
    h.hit(7, [2; BLOCK_KEY_BYTES], RAM, Source::Memory);
    let time = h.now;
    assert_eq!(
        h.select(7, PAGE, |_| false),
        Some(([2; BLOCK_KEY_BYTES], time))
    );
    assert!(h.still_current(7, time));
    h.fill(7, PAGE);
    h.hit(7, [2; BLOCK_KEY_BYTES], PAGE, Source::Memory);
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
        ReinsertionPolicy::Deferred,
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
