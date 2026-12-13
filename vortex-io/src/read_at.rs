// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::alloc::Layout;
use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use vortex_array::buffer::BufferHandle;
pub use vortex_array::stream::ReadAuthorization;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_metrics::Counter;
use vortex_metrics::Histogram;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;
use vortex_metrics::Timer;

/// Configuration for coalescing nearby I/O requests into single operations.
#[derive(Clone, Copy, Debug)]
pub struct CoalesceConfig {
    /// The maximum "empty" distance between two requests to consider them for coalescing.
    pub distance: u64,
    /// The maximum total size spanned by a coalesced request.
    pub max_size: u64,
}

impl CoalesceConfig {
    /// Creates a new coalesce configuration.
    pub const fn new(distance: u64, max_size: u64) -> Self {
        Self { distance, max_size }
    }

    /// Configuration appropriate for in-memory / low-latency sources.
    pub const fn in_memory() -> Self {
        Self::new(8 * 1024, 8 * 1024) // 8KB
    }

    /// Configuration appropriate for local filesystem access.
    pub const fn file() -> Self {
        Self::new(1 << 20, 4 << 20) // 1MB distance, 4MB max
    }

    /// Configuration appropriate for object storage (S3, GCS, etc.).
    pub const fn object_storage() -> Self {
        Self::new(1 << 20, 16 << 20) // 1MB distance, 16MB max
    }
}

/// The unified read trait for Vortex I/O sources.
///
/// This trait provides async positional reads to underlying storage and is used by the vortex-file
/// crate to read data from files or object stores.
pub trait VortexReadAt: Send + Sync + 'static {
    /// URI for debugging/logging. Returns `None` for anonymous sources.
    fn uri(&self) -> Option<&Arc<str>> {
        None
    }

    /// Live authorization for data served by caches above this source.
    ///
    /// Consumers check it before accessing and before returning cached data. Sources with
    /// authorization also check their own reads. Wrappers must forward this capability.
    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        None
    }

    /// Hard byte limit on a single logical `read_at` call when one is imposed by the source.
    fn max_read_size(&self) -> Option<NonZeroUsize> {
        None
    }

    /// Whether this reader already uses a node tiered cache. Wrappers forward this flag.
    fn uses_tiered_cache(&self) -> bool {
        false
    }

    /// Configuration for merging nearby I/O requests into fewer, larger reads.
    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        None
    }

    /// Maximum number of concurrent I/O requests for that should be pulled from this source.
    ///
    /// This value is used to control how many [`VortexReadAt::read_at`] calls can
    /// be in-flight simultaneously. Higher values allow more parallelism but consume
    /// more resources (memory, file descriptors, network connections).
    ///
    /// Implementations should choose a value appropriate for their underlying storage
    /// characteristics. Low-latency sources benefit less from high concurrency, while
    /// high-latency sources (like remote storage) benefit significantly from issuing
    /// many requests in parallel.
    fn concurrency(&self) -> usize;

    /// Asynchronously get the number of bytes of the underlying source.
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>>;

    /// Request an asynchronous positional read. Results will be returned as a [`BufferHandle`].
    ///
    /// If the reader does not have the requested number of bytes, the returned Future will complete
    /// with an [`UnexpectedEof`][std::io::ErrorKind::UnexpectedEof] error.
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>>;

    /// Read (offset, length) pairs and return buffers in request order.
    /// The caller bounds concurrency independently of the source's own limit.
    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        async move {
            check_concurrency(max_concurrency)?;
            let authorize = self.read_authorization();
            if let Some(authorize) = &authorize {
                authorize().await?;
            }
            let mut buffers = vec![BufferHandle::new_host(ByteBuffer::empty()); ranges.len()];
            let mut reads = stream::iter(ranges.into_iter().enumerate())
                .map(|(index, (offset, len))| async move {
                    (index, self.read_at(offset, len, alignment).await)
                })
                .buffer_unordered(self.concurrency().max(1).min(max_concurrency));
            while let Some((index, result)) = reads.next().await {
                buffers[index] = result?;
            }
            if let Some(authorize) = &authorize {
                authorize().await?;
            }
            Ok(buffers)
        }
        .boxed()
    }

    /// Read a batch and verify that the source has `expected_size` bytes.
    /// Sources may check the length alongside the reads. An empty batch still verifies the length.
    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        async move {
            check_concurrency(max_concurrency)?;
            verify_size(expected_size, self.size().await?)?;
            self.read_many(ranges, alignment, max_concurrency).await
        }
        .boxed()
    }
}

/// Require both authorizations when attaching one reader to another.
pub fn combine_read_authorization(
    first: Option<Arc<ReadAuthorization>>,
    second: Option<Arc<ReadAuthorization>>,
) -> Option<Arc<ReadAuthorization>> {
    match (first, second) {
        (Some(first), Some(second)) => Some(Arc::new(move || {
            let first = Arc::clone(&first);
            let second = Arc::clone(&second);
            async move {
                first().await?;
                second().await
            }
            .boxed()
        })),
        (Some(one), None) | (None, Some(one)) => Some(one),
        (None, None) => None,
    }
}

/// Read a contiguous logical range while respecting the source's single-call limit.
///
/// If the range requires several calls, assemble the pieces into one aligned host buffer.
pub async fn read_at_bounded(
    reader: &dyn VortexReadAt,
    offset: u64,
    length: usize,
    alignment: Alignment,
) -> VortexResult<BufferHandle> {
    read_at_bounded_with(reader, offset, length, alignment, None, |at, len, align| {
        reader.read_at(at, len, align)
    })
    .await
}

// The tiered caller authorizes the logical read before entering this function.
// If the source forces multiple calls, guard each one and the assembled buffer
// with the same combined scope, including permissions unknown to the origin.
pub(crate) async fn read_at_bounded_with<F: Future<Output = VortexResult<BufferHandle>>>(
    reader: &dyn VortexReadAt,
    offset: u64,
    length: usize,
    alignment: Alignment,
    sealed: Option<(u64, &ReadAuthorization)>,
    dispatch: impl Fn(u64, usize, Alignment) -> F,
) -> VortexResult<BufferHandle> {
    check_read_allocation(length, alignment)?;
    let Some(cap) = reader.max_read_size().filter(|cap| length > cap.get()) else {
        return dispatch(offset, length, alignment).await;
    };
    let end = offset
        .checked_add(u64::try_from(length)?)
        .ok_or_else(|| vortex_err!("Bounded read range overflow"))?;
    // A pinned tiered object already carries its authenticated size. Avoid
    // starting a separate metadata I/O operation outside the dispatch guard.
    let size = match sealed {
        Some((size, _)) => size,
        None => reader.size().await?,
    };
    vortex_ensure!(end <= size, "Bounded read exceeds the source size");
    let mut output = ByteBufferMut::zeroed_aligned(length, alignment);
    let mut position = offset;
    for part in output.as_mut_slice().chunks_mut(cap.get()) {
        if let Some((_, authorize)) = sealed {
            authorize().await?;
        }
        let buffer = dispatch(position, part.len(), Alignment::none())
            .await?
            .try_into_host()?
            .await?;
        vortex_ensure!(buffer.len() == part.len(), "Short bounded range read");
        part.copy_from_slice(buffer.as_slice());
        position += part.len() as u64;
    }
    if let Some((_, authorize)) = sealed {
        authorize().await?;
    } else if let Some(authorize) = reader.read_authorization() {
        authorize().await?;
    }
    Ok(BufferHandle::new_host(output.freeze()))
}

pub(crate) fn check_read_allocation(length: usize, alignment: Alignment) -> VortexResult<()> {
    let capacity = length
        .checked_add(*alignment.max(Alignment::DEFAULT_ALIGNMENT))
        .ok_or_else(|| vortex_err!("Aligned read size exceeds the host allocation limit"))?;
    Layout::array::<u8>(capacity)
        .map_err(|_| vortex_err!("Aligned read size exceeds the host allocation limit"))?;
    Ok(())
}

pub(crate) fn check_concurrency(max_concurrency: usize) -> VortexResult<()> {
    if max_concurrency == 0 {
        vortex_bail!("Range read concurrency must be positive");
    }
    Ok(())
}

pub(crate) fn verify_size(expected: u64, actual: u64) -> VortexResult<()> {
    if actual != expected {
        vortex_bail!("Source size changed: expected {expected} bytes, found {actual}");
    }
    Ok(())
}

impl<R: VortexReadAt + ?Sized> VortexReadAt for Arc<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.as_ref().uri()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        self.as_ref().read_authorization()
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.as_ref().max_read_size()
    }

    fn uses_tiered_cache(&self) -> bool {
        self.as_ref().uses_tiered_cache()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.as_ref().coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.as_ref().concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.as_ref().size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.as_ref().read_at(offset, length, alignment)
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        self.as_ref().read_many(ranges, alignment, max_concurrency)
    }

    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        self.as_ref()
            .read_many_at_size(ranges, alignment, max_concurrency, expected_size)
    }
}

impl VortexReadAt for ByteBuffer {
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let length = self.len() as u64;
        async move { Ok(length) }.boxed()
    }

    fn concurrency(&self) -> usize {
        16
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let buffer = self.clone();
        async move {
            let start = usize::try_from(offset).vortex_expect("start too big for usize");
            let end =
                usize::try_from(offset + length as u64).vortex_expect("end too big for usize");
            if end > buffer.len() {
                vortex_bail!(
                    "Requested range {}..{} out of bounds for buffer of length {}",
                    start,
                    end,
                    buffer.len()
                );
            }
            Ok(BufferHandle::new_host(
                buffer.slice_unaligned(start..end).aligned(alignment),
            ))
        }
        .boxed()
    }
}

/// A wrapper that instruments a [`VortexReadAt`] with metrics.
///
/// Single reads record their requested length on completion. Each polled batch records one
/// duration and each buffer it returns contributes a size sample and its length to the byte
/// counter. Failed and cancelled batches expose no partial results and record only elapsed time.
/// These are logical reads. Several ranges can share one physical read.
#[derive(Clone)]
pub struct InstrumentedReadAt<T: VortexReadAt + Clone> {
    read: T,
    // We use `Arc` to take care of all the complexity that's potentially associated with reference counting
    // and dropping
    metrics: Arc<InnerMetrics>,
}

struct InnerMetrics {
    sizes: Histogram,
    total_size: Counter,
    durations: Timer,
}

impl<T: VortexReadAt + Clone> InstrumentedReadAt<T> {
    pub fn new(read: T, metrics_registry: &dyn MetricsRegistry) -> Self {
        Self::new_with_labels(read, metrics_registry, Vec::<Label>::default())
    }

    pub fn new_with_labels<I, L>(read: T, metrics_registry: &dyn MetricsRegistry, labels: I) -> Self
    where
        I: IntoIterator<Item = L>,
        L: Into<Label>,
    {
        let labels = labels.into_iter().map(|l| l.into()).collect::<Vec<Label>>();
        let sizes = MetricBuilder::new(metrics_registry)
            .add_labels(labels.clone())
            .histogram("vortex.io.read.size");
        let total_size = MetricBuilder::new(metrics_registry)
            .add_labels(labels.clone())
            .counter("vortex.io.read.total_size");
        let durations = MetricBuilder::new(metrics_registry)
            .add_labels(labels)
            .timer("vortex.io.read.duration");

        Self {
            read,
            metrics: Arc::new(InnerMetrics {
                sizes,
                total_size,
                durations,
            }),
        }
    }
}

impl InnerMetrics {
    async fn measure_batch(
        &self,
        batch: BoxFuture<'_, VortexResult<Vec<BufferHandle>>>,
    ) -> VortexResult<Vec<BufferHandle>> {
        let buffers = {
            let _timer = self.durations.time();
            batch.await?
        };
        for buffer in &buffers {
            let length = buffer.len();
            self.sizes.update(length as f64);
            self.total_size.add(length as u64);
        }
        Ok(buffers)
    }

    fn log_sizes(&self) {
        tracing::debug!("Reads: {}", self.sizes.count());
        if !self.sizes.is_empty() {
            tracing::debug!(
                "Read size: p50={} p95={} p99={} p999={}",
                self.sizes.quantile(0.5).vortex_expect("must not be empty"),
                self.sizes.quantile(0.95).vortex_expect("must not be empty"),
                self.sizes.quantile(0.99).vortex_expect("must not be empty"),
                self.sizes
                    .quantile(0.999)
                    .vortex_expect("must not be empty"),
            );
        }
        tracing::debug!("Total read size: {}", self.total_size.value());
    }

    fn log_durations(&self) {
        if !self.durations.is_empty() {
            tracing::debug!(
                "Read duration: p50={}ms p95={}ms p99={}ms p999={}ms",
                self.durations
                    .quantile(0.5)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.95)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.99)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.999)
                    .vortex_expect("must not be empty")
                    .as_millis(),
            );
        }
    }
}

// We implement drop for `InnerMetrics` so this will be logged only when we eventually drop the final instance of `InstrumentedRead`
impl Drop for InnerMetrics {
    fn drop(&mut self) {
        self.log_sizes();
        self.log_durations();
    }
}

#[deny(clippy::missing_trait_methods)]
impl<T: VortexReadAt + Clone> VortexReadAt for InstrumentedReadAt<T> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.read.uri()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        self.read.read_authorization()
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.read.max_read_size()
    }

    fn uses_tiered_cache(&self) -> bool {
        self.read.uses_tiered_cache()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.read.coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.read.concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.read.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let durations = self.metrics.durations.clone();
        let sizes = self.metrics.sizes.clone();
        let total_size = self.metrics.total_size.clone();

        let read_fut = self.read.read_at(offset, length, alignment);
        async move {
            let _timer = durations.time();
            let buf = read_fut.await;
            sizes.update(length as f64);
            total_size.add(length as u64);
            buf
        }
        .boxed()
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        let batch = self.read.read_many(ranges, alignment, max_concurrency);
        self.metrics.measure_batch(batch).boxed()
    }

    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        let batch = self
            .read
            .read_many_at_size(ranges, alignment, max_concurrency, expected_size);
        self.metrics.measure_batch(batch).boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::channel::oneshot;
    use parking_lot::Mutex;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_error::vortex_err;
    use vortex_metrics::DefaultMetricsRegistry;

    use super::*;

    #[test]
    fn test_coalesce_config_in_memory() {
        let config = CoalesceConfig::in_memory();
        assert_eq!(config.distance, 8 * 1024);
        assert_eq!(config.max_size, 8 * 1024);
    }

    #[test]
    fn test_coalesce_config_file() {
        let config = CoalesceConfig::file();
        assert_eq!(config.distance, 1 << 20); // 1MB
        assert_eq!(config.max_size, 4 << 20); // 4MB
    }

    #[test]
    fn test_coalesce_config_object_storage() {
        let config = CoalesceConfig::object_storage();
        assert_eq!(config.distance, 1 << 20); // 1MB
        assert_eq!(config.max_size, 16 << 20); // 16MB
    }

    #[tokio::test]
    async fn test_byte_buffer_read_at() {
        let data = ByteBuffer::from(vec![1, 2, 3, 4, 5]);

        let result = data.read_at(1, 3, Alignment::none()).await.unwrap();
        assert_eq!(result.to_host().await.as_ref(), &[2, 3, 4]);
    }

    #[tokio::test]
    async fn test_byte_buffer_read_out_of_bounds() {
        let data = ByteBuffer::from(vec![1, 2, 3]);

        let result = data.read_at(1, 9, Alignment::none()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_arc_read_at() {
        let data = Arc::new(ByteBuffer::from(vec![1, 2, 3, 4, 5]));

        let result = data.read_at(2, 3, Alignment::none()).await.unwrap();
        assert_eq!(result.to_host().await.as_ref(), &[3, 4, 5]);

        let size = data.size().await.unwrap();
        assert_eq!(size, 5);
    }

    struct BatchReader {
        data: ByteBuffer,
        gate: Mutex<Option<oneshot::Receiver<()>>>,
    }

    impl VortexReadAt for BatchReader {
        fn concurrency(&self) -> usize {
            2
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            async { vortex_bail!("expected the reader's checked batch") }.boxed()
        }

        fn read_at(
            &self,
            _offset: u64,
            _length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            async { vortex_bail!("instrumentation split a batch into individual reads") }.boxed()
        }

        fn read_many(
            &self,
            ranges: Vec<(u64, usize)>,
            alignment: Alignment,
            max_concurrency: usize,
        ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
            self.data.read_many(ranges, alignment, max_concurrency)
        }

        fn read_many_at_size(
            &self,
            ranges: Vec<(u64, usize)>,
            alignment: Alignment,
            max_concurrency: usize,
            expected_size: u64,
        ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
            let gate = self.gate.lock().take();
            async move {
                if let Some(gate) = gate {
                    gate.await.map_err(|e| vortex_err!("{e}"))?;
                }
                self.data
                    .read_many_at_size(ranges, alignment, max_concurrency, expected_size)
                    .await
            }
            .boxed()
        }
    }

    #[tokio::test]
    async fn instrumented_reader_forwards_batches_and_measures_results() -> VortexResult<()> {
        let source = Arc::new(BatchReader {
            data: ByteBuffer::from(vec![0, 1, 2, 3, 4]),
            gate: Mutex::default(),
        });
        let reader =
            InstrumentedReadAt::new(Arc::clone(&source), &DefaultMetricsRegistry::default());
        let ranges = vec![(3, 2), (1, 1)];
        let alignment = Alignment::new(8);
        for batch in [
            reader.read_many(ranges.clone(), alignment, 2),
            reader.read_many_at_size(ranges.clone(), alignment, 2, 5),
        ] {
            let buffers = batch.await?;
            assert_eq!(buffers.len(), 2);
            assert!(buffers.iter().all(|buffer| buffer.is_aligned_to(alignment)));
            assert_eq!(buffers[0].to_host().await.as_slice(), [3, 4]);
            assert_eq!(buffers[1].to_host().await.as_slice(), [1]);
        }
        let error = reader
            .read_many_at_size(ranges.clone(), alignment, 2, 6)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("expected 6 bytes, found 5"));
        let (release, gate) = oneshot::channel();
        *source.gate.lock() = Some(gate);
        let mut pending = reader.read_many_at_size(ranges, alignment, 2, 5);
        assert!(futures::poll!(&mut pending).is_pending());
        drop(pending);
        assert!(release.send(()).is_err());
        assert_eq!(reader.metrics.durations.count(), 4);
        assert_eq!(reader.metrics.sizes.count(), 4);
        assert_eq!(reader.metrics.total_size.value(), 6);
        Ok(())
    }
}
