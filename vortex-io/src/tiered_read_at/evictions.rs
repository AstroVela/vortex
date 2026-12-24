// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Foyer notifies disk-hit waiters before dispatching eviction events. Observe
//! its synchronous shard counter so evictions cannot spill into the next read's
//! sample. All other instruments keep the default no-op backend.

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

use super::Counters;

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
