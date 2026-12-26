// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Foyer notifies disk-hit waiters before dispatching eviction events. Observe
//! its synchronous shard counter so evictions cannot spill into the next read's
//! sample. Foyer also reports completed read sizes in the polling task.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use mixtrics::metrics::BoxedCounter;
use mixtrics::metrics::BoxedCounterVec;
use mixtrics::metrics::BoxedGaugeVec;
use mixtrics::metrics::BoxedHistogramVec;
use mixtrics::metrics::CounterOps;
use mixtrics::metrics::CounterVecOps;
use mixtrics::metrics::RegistryOps;
use mixtrics::registry::noop::NoopMetricsRegistry;
use parking_lot::Mutex;

use super::Counters;

#[derive(Default)]
pub(super) struct CopyReads {
    pub(super) requests: u64,
    pub(super) bytes: u64,
}

tokio::task_local! {
    /// Set only while polling a diagnostic rewriter's storage load.
    pub(super) static COPY_READS: Arc<Mutex<CopyReads>>;
}

#[derive(Debug)]
struct ReadBytes;

impl CounterOps for ReadBytes {
    fn increase(&self, val: u64) {
        let _ = COPY_READS.try_with(|counter| {
            // Foyer invokes this once per completed read. Expose the
            // count and size together even if a snapshot races completion.
            let mut reads = counter.lock();
            reads.requests = reads.requests.saturating_add(1);
            reads.bytes = reads.bytes.saturating_add(val);
        });
    }
}

impl CounterVecOps for ReadBytes {
    fn counter(&self, labels: &[Cow<'static, str>]) -> BoxedCounter {
        if matches!(labels, [_, op] if op == "read") {
            Box::new(Self)
        } else {
            Box::new(NoopMetricsRegistry)
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Registry(pub(super) Arc<Counters>);

impl CounterOps for Registry {
    fn increase(&self, val: u64) {
        let mut stats = self.0.stats.lock();
        stats.memory_evictions = stats.memory_evictions.saturating_add(val);
    }
}

impl CounterVecOps for Registry {
    fn counter(&self, labels: &[Cow<'static, str>]) -> BoxedCounter {
        if matches!(labels, [_, op] if op == "evict") {
            self.0.evictions_registered.store(true, Ordering::Relaxed);
            Box::new(self.clone())
        } else {
            Box::new(NoopMetricsRegistry)
        }
    }
}

impl RegistryOps for Registry {
    fn register_counter_vec(
        &self,
        name: Cow<'static, str>,
        _: Cow<'static, str>,
        labels: &'static [&'static str],
    ) -> BoxedCounterVec {
        if name == "foyer_memory_op_total" && labels == ["name", "op"] {
            Box::new(self.clone())
        } else if name == "foyer_storage_disk_io_bytes_total" && labels == ["name", "op"] {
            Box::new(ReadBytes)
        } else {
            Box::new(NoopMetricsRegistry)
        }
    }

    fn register_gauge_vec(
        &self,
        _: Cow<'static, str>,
        _: Cow<'static, str>,
        _: &'static [&'static str],
    ) -> BoxedGaugeVec {
        Box::new(NoopMetricsRegistry)
    }

    fn register_histogram_vec(
        &self,
        _: Cow<'static, str>,
        _: Cow<'static, str>,
        _: &'static [&'static str],
    ) -> BoxedHistogramVec {
        Box::new(NoopMetricsRegistry)
    }

    fn register_histogram_vec_with_buckets(
        &self,
        _: Cow<'static, str>,
        _: Cow<'static, str>,
        _: &'static [&'static str],
        _: Vec<f64>,
    ) -> BoxedHistogramVec {
        Box::new(NoopMetricsRegistry)
    }
}
