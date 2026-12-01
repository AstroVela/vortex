// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![cfg(feature = "tokio")]
#![expect(clippy::cast_possible_truncation)]

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use tempfile::NamedTempFile;
use vortex_array::buffer::BufferHandle;
use vortex_array::memory::DefaultHostAllocator;
use vortex_array::memory::HostAllocator;
use vortex_array::memory::WritableHostBuffer;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_metrics::DefaultMetricsRegistry;

use crate::InstrumentedReadAt;
use crate::VortexReadAt;
use crate::compat::Compat;
use crate::runtime::Task;
use crate::runtime::single::block_on;
use crate::runtime::tokio::TokioRuntime;
use crate::std_file::FileReadAt;

// Test data
const TEST_DATA: &[u8] = b"Hello, World! This is test data for FileRead.";
const TEST_OFFSET: u64 = 7;
const TEST_LEN: usize = 5;

// ============================================================================
// Basic FileRead tests with in-memory buffer
// ============================================================================

#[test]
fn test_file_read_with_single_thread_runtime() {
    let result = block_on(|_handle| {
        async move {
            let file_read: Arc<dyn VortexReadAt> = Arc::new(ByteBuffer::from(TEST_DATA.to_vec()));

            // Read a slice
            let result = file_read
                .read_at(TEST_OFFSET, TEST_LEN, Alignment::new(1))
                .await
                .unwrap();
            assert_eq!(
                result.to_host().await.as_slice(),
                &TEST_DATA[TEST_OFFSET as usize..][..TEST_LEN]
            );

            // Read the entire file
            let full = file_read
                .read_at(0, TEST_DATA.len(), Alignment::new(1))
                .await
                .unwrap();
            assert_eq!(full.to_host().await.as_slice(), TEST_DATA);

            "success"
        }
        .boxed_local()
    });
    assert_eq!(result, "success");
}

#[tokio::test]
async fn test_file_read_with_tokio_runtime() {
    let file_read: Arc<dyn VortexReadAt> = Arc::new(ByteBuffer::from(TEST_DATA.to_vec()));

    // Read a slice
    let result = file_read
        .read_at(TEST_OFFSET, TEST_LEN, Alignment::new(1))
        .await
        .unwrap();
    assert_eq!(
        result.to_host().await.as_slice(),
        &TEST_DATA[TEST_OFFSET as usize..][..TEST_LEN]
    );

    // Read the entire file
    let full = file_read
        .read_at(0, TEST_DATA.len(), Alignment::new(1))
        .await
        .unwrap();
    assert_eq!(full.to_host().await.as_slice(), TEST_DATA);
}

// ============================================================================
// Test with actual files
// ============================================================================

#[test]
fn test_file_read_with_real_file_single_thread() {
    use std::io::Write;

    let result = block_on(|handle| {
        async move {
            // Create a temporary file
            let mut temp_file = NamedTempFile::new().unwrap();
            temp_file.write_all(TEST_DATA).unwrap();
            temp_file.flush().unwrap();

            // Open and read the file
            let file_read: Arc<dyn VortexReadAt> =
                Arc::new(FileReadAt::open(temp_file.path(), handle.clone()).unwrap());

            // Read a slice
            let result = file_read
                .read_at(TEST_OFFSET, TEST_LEN, Alignment::new(1))
                .await
                .unwrap();
            assert_eq!(
                result.to_host().await.as_slice(),
                &TEST_DATA[TEST_OFFSET as usize..][..TEST_LEN]
            );

            // Read the entire file
            let full = file_read
                .read_at(0, TEST_DATA.len(), Alignment::new(1))
                .await
                .unwrap();
            assert_eq!(full.to_host().await.as_slice(), TEST_DATA);

            "success"
        }
        .boxed_local()
    });
    assert_eq!(result, "success");
}

#[test]
fn checked_file_batch_observes_size_on_the_blocking_worker() -> VortexResult<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()?;
    runtime.block_on(async {
        let file = NamedTempFile::new()?;
        std::fs::write(file.path(), TEST_DATA)?;
        let reader = Arc::new(Compat::new(FileReadAt::open(
            file.path(),
            TokioRuntime::current(),
        )?));
        let reader = InstrumentedReadAt::new(reader, &DefaultMetricsRegistry::default());
        let expected = TEST_DATA.len() as u64;
        let memory = ByteBuffer::from(TEST_DATA.to_vec());
        let sources: [&dyn VortexReadAt; 2] = [&reader, &memory];
        for source in sources {
            let empty = source.read_many_at_size(Vec::new(), Alignment::none(), 1, expected);
            assert!(empty.await?.is_empty());
            let changed = source.read_many_at_size(Vec::new(), Alignment::none(), 1, expected + 1);
            assert!(changed.await.is_err());
        }
        for changed in [expected + 1, expected - 1] {
            file.as_file().set_len(expected)?;
            let (started, busy) = oneshot::channel();
            let (release, gate) = mpsc::channel::<()>();
            let worker = tokio::task::spawn_blocking(move || {
                let _ = started.send(());
                let _ = gate.recv();
            });
            busy.await
                .map_err(|_| vortex_err!("blocking worker did not start"))?;
            let invalid = reader.read_many_at_size(Vec::new(), Alignment::none(), 0, expected);
            assert!(invalid.now_or_never().is_some_and(|result| result.is_err()));
            let mut batch = reader.read_many_at_size(vec![(0, 1)], Alignment::none(), 1, expected);
            assert!(futures::poll!(&mut batch).is_pending());
            // The requested byte is still readable at both sizes.
            file.as_file().set_len(changed)?;
            drop(release);
            worker.await.map_err(|err| vortex_err!("{err}"))?;
            assert!(batch.await.is_err());
        }
        Ok(())
    })
}

struct GatedReadAt {
    data: ByteBuffer,
    first: Mutex<Option<oneshot::Receiver<()>>>,
    issued: AtomicUsize,
}

struct EagerTokioReader(ByteBuffer);

fn submit_read<T: Send + 'static>(
    read: impl Future<Output = VortexResult<T>> + Send + 'static,
) -> BoxFuture<'static, VortexResult<T>> {
    let task = tokio::spawn(read);
    async move { task.await.map_err(|e| vortex_err!("{e}"))? }.boxed()
}

impl VortexReadAt for EagerTokioReader {
    fn concurrency(&self) -> usize {
        1
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        submit_read(self.0.size())
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        submit_read(self.0.read_at(offset, length, alignment))
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        let bytes = self.0.clone();
        submit_read(async move { bytes.read_many(ranges, alignment, max_concurrency).await })
    }

    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        let bytes = self.0.clone();
        submit_read(async move {
            bytes
                .read_many_at_size(ranges, alignment, max_concurrency, expected_size)
                .await
        })
    }
}

#[test]
fn compat_creates_tokio_reads_from_a_non_tokio_executor() -> VortexResult<()> {
    futures::executor::block_on(async {
        let reader = Compat::new(EagerTokioReader(ByteBuffer::from(TEST_DATA.to_vec())));
        let alignment = Alignment::none();
        let (offset, length) = (TEST_OFFSET, TEST_LEN);
        let range = vec![(offset, length)];
        let expected_size = TEST_DATA.len() as u64;
        let plain = reader.read_many(range.clone(), alignment, 1).await?;
        let checked = reader
            .read_many_at_size(range, alignment, 1, expected_size)
            .await?;
        let single = reader.read_at(offset, length, alignment).await?;
        assert_eq!(reader.size().await?, expected_size);
        assert_eq!(plain.len(), 1);
        assert_eq!(checked.len(), 1);
        for bytes in plain.into_iter().chain(checked).chain([single]) {
            assert_eq!(
                bytes.try_into_host()?.await?.as_slice(),
                &TEST_DATA[offset as usize..offset as usize + length]
            );
        }
        Ok(())
    })
}

impl VortexReadAt for GatedReadAt {
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        std::future::pending().boxed()
    }

    fn concurrency(&self) -> usize {
        2
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.issued.fetch_add(1, Ordering::Relaxed);
        let gate = self.first.lock().take();
        let read = self.data.read_at(offset, length, alignment);
        async move {
            if let Some(wait) = gate {
                wait.await.map_err(|_| vortex_err!("test read cancelled"))?;
            }
            read.await
        }
        .boxed()
    }
}

#[test]
fn batch_uses_available_slots_while_earlier_ranges_are_pending() -> VortexResult<()> {
    futures::executor::block_on(async {
        let (release, gate) = oneshot::channel();
        let source = GatedReadAt {
            data: ByteBuffer::from(TEST_DATA.to_vec()),
            first: Mutex::new(Some(gate)),
            issued: AtomicUsize::new(0),
        };
        let invalid = source.read_many_at_size(Vec::new(), Alignment::none(), 0, 0);
        assert!(invalid.now_or_never().is_some_and(|result| result.is_err()));
        let offsets = [2, 0, 1];
        let mut batch = source.read_many(
            offsets.map(|offset| (offset, 1)).to_vec(),
            Alignment::of::<u8>(),
            2,
        );
        assert!(futures::poll!(&mut batch).is_pending());
        assert_eq!(source.issued.load(Ordering::Relaxed), offsets.len());
        release
            .send(())
            .map_err(|()| vortex_err!("first read was dropped"))?;
        for (range, buffer) in offsets.into_iter().zip(batch.await?) {
            assert_eq!(
                buffer.try_into_host()?.await?.as_slice(),
                [TEST_DATA[range as usize]]
            );
        }

        let (release, gate) = oneshot::channel();
        *source.first.lock() = Some(gate);
        let failing = source.read_many(
            vec![(0, 1), (TEST_DATA.len() as u64, 1)],
            Alignment::of::<u8>(),
            2,
        );
        assert!(failing.now_or_never().is_some_and(|result| result.is_err()));
        assert!(release.send(()).is_err());
        Ok(())
    })
}

#[derive(Debug)]
struct PageAlignedAllocator;

impl HostAllocator for PageAlignedAllocator {
    fn allocate(&self, len: usize, alignment: Alignment) -> VortexResult<WritableHostBuffer> {
        DefaultHostAllocator.allocate(len, alignment.max(Alignment::new(4096)))
    }
}

#[test]
fn test_file_batch_preserves_order_alignment_and_short_reads() -> VortexResult<()> {
    let file = NamedTempFile::new()?;
    std::fs::write(file.path(), TEST_DATA)?;
    block_on(|handle| {
        async move {
            let reader = FileReadAt::open_with_allocator(
                file.path(),
                handle,
                Arc::new(PageAlignedAllocator),
            )?;
            let alignment = Alignment::new(64);
            let ranges = vec![(9, 3), (0, 2), (9, 3), (1, 0)];
            let result = reader.read_many(ranges, alignment, 3).await?;
            assert_eq!(result.len(), 4);
            for (buffer, data) in result.into_iter().zip([
                &TEST_DATA[9..12],
                &TEST_DATA[..2],
                &TEST_DATA[9..12],
                &TEST_DATA[..0],
            ]) {
                let buffer = buffer.try_into_host()?.await?;
                assert_eq!(buffer.as_slice(), data);
                assert!(buffer.is_empty() || (buffer.as_ptr() as usize).is_multiple_of(*alignment));
            }
            assert!(
                reader
                    .read_many(vec![(0, 1), (TEST_DATA.len() as u64, 1)], alignment, 1)
                    .await
                    .is_err()
            );
            assert!(reader.read_many(Vec::new(), alignment, 1).await?.is_empty());
            assert!(reader.read_many(vec![(0, 1)], alignment, 0).await.is_err());
            Ok(())
        }
        .boxed_local()
    })
}

#[tokio::test]
async fn test_file_read_with_real_file_tokio() {
    use std::io::Write;

    // Create a temporary file
    let mut temp_file = NamedTempFile::new().unwrap();
    temp_file.write_all(TEST_DATA).unwrap();
    temp_file.flush().unwrap();

    let handle = TokioRuntime::current();
    let file_read: Arc<dyn VortexReadAt> =
        Arc::new(FileReadAt::open(temp_file.path(), handle.clone()).unwrap());

    // Read a slice
    let result = file_read
        .read_at(TEST_OFFSET, TEST_LEN, Alignment::new(1))
        .await
        .unwrap();
    assert_eq!(
        result.to_host().await.as_slice(),
        &TEST_DATA[TEST_OFFSET as usize..][..TEST_LEN]
    );

    // Read the entire file
    let full = file_read
        .read_at(0, TEST_DATA.len(), Alignment::new(1))
        .await
        .unwrap();
    assert_eq!(full.to_host().await.as_slice(), TEST_DATA);
}

// ============================================================================
// Test concurrent reads
// ============================================================================

#[tokio::test]
async fn test_concurrent_reads() {
    let read_at: Arc<dyn VortexReadAt> = Arc::new(ByteBuffer::from(TEST_DATA.to_vec()));

    // Issue multiple concurrent reads
    let futures = vec![
        read_at.read_at(0, 5, Alignment::new(1)),
        read_at.read_at(5, 5, Alignment::new(1)),
        read_at.read_at(10, 5, Alignment::new(1)),
        read_at.read_at(15, 5, Alignment::new(1)),
    ];

    let results = futures::future::join_all(futures).await;

    assert_eq!(
        results[0].as_ref().unwrap().to_host().await.as_slice(),
        &TEST_DATA[0..5]
    );
    assert_eq!(
        results[1].as_ref().unwrap().to_host().await.as_slice(),
        &TEST_DATA[5..10]
    );
    assert_eq!(
        results[2].as_ref().unwrap().to_host().await.as_slice(),
        &TEST_DATA[10..15]
    );
    assert_eq!(
        results[3].as_ref().unwrap().to_host().await.as_slice(),
        &TEST_DATA[15..20]
    );
}

// ============================================================================
// Test Handle spawn methods
// ============================================================================

#[test]
fn test_handle_spawn_future() {
    let result = block_on(|handle| {
        async move {
            let task = handle.spawn(async move { 42 });
            task.await
        }
        .boxed_local()
    });
    assert_eq!(result, 42);
}

#[tokio::test]
async fn test_handle_spawn_cpu() {
    let handle = TokioRuntime::current();
    let counter = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&counter);

    let task = handle.spawn_cpu(move || {
        c.fetch_add(1, Ordering::SeqCst);
        100
    });

    let result = task.await;
    assert_eq!(result, 100);
    assert_eq!(counter.load(Ordering::SeqCst), 1);
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("<non-string panic>")
}

// Joining a spawned future that panicked must re-raise the *original* panic, not a generic
// "Runtime dropped task" message.
#[test]
fn test_spawned_future_panic_reraises_original() {
    let outcome = block_on(|handle| {
        async move {
            let task: Task<()> = handle.spawn(async move { panic!("original spawn panic") });
            AssertUnwindSafe(task).catch_unwind().await
        }
        .boxed_local()
    });

    let payload = outcome.expect_err("panicking task must propagate a panic");
    assert!(
        panic_message(&*payload).contains("original spawn panic"),
        "got: {:?}",
        panic_message(&*payload)
    );
}

// Same for CPU tasks.
#[tokio::test]
async fn test_spawned_cpu_task_panic_reraises_original() {
    let handle = TokioRuntime::current();
    let task: Task<()> = handle.spawn_cpu(|| panic!("original cpu panic"));

    let payload = AssertUnwindSafe(task)
        .catch_unwind()
        .await
        .expect_err("panicking cpu task must propagate a panic");
    assert!(
        panic_message(&*payload).contains("original cpu panic"),
        "got: {:?}",
        panic_message(&*payload)
    );
}

// ============================================================================
// Test custom VortexRead implementation
// ============================================================================

struct CountingReadAt {
    data: ByteBuffer,
    read_count: Arc<AtomicUsize>,
}

impl VortexReadAt for CountingReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        None
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let len = self.data.len() as u64;
        async move { Ok(len) }.boxed()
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
        self.read_count.fetch_add(1, Ordering::SeqCst);
        let data = self.data.clone();
        async move {
            let start = offset as usize;
            if start + length > data.len() {
                return Err(vortex_error::vortex_err!("Read out of bounds"));
            }
            let mut buffer = ByteBufferMut::with_capacity_aligned(length, alignment);
            unsafe { buffer.set_len(length) };
            buffer
                .as_mut_slice()
                .copy_from_slice(&data.as_slice()[start..start + length]);
            Ok(BufferHandle::new_host(buffer.freeze()))
        }
        .boxed()
    }
}

#[tokio::test]
async fn test_custom_vortex_read() {
    let read_count = Arc::new(AtomicUsize::new(0));

    let read_at: Arc<dyn VortexReadAt> = Arc::new(CountingReadAt {
        data: ByteBuffer::from(TEST_DATA.to_vec()),
        read_count: Arc::clone(&read_count),
    });

    // Perform several reads
    read_at.read_at(0, 5, Alignment::new(1)).await.unwrap();
    read_at.read_at(5, 5, Alignment::new(1)).await.unwrap();
    read_at.read_at(10, 5, Alignment::new(1)).await.unwrap();

    // Check that our custom VortexRead was called 3 times
    assert_eq!(read_count.load(Ordering::SeqCst), 3);
}

// ============================================================================
// Test error handling
// ============================================================================

#[tokio::test]
async fn test_read_out_of_bounds() {
    let reader: Arc<dyn VortexReadAt> = Arc::new(ByteBuffer::from(TEST_DATA.to_vec()));

    // Try to read beyond the buffer
    let result = reader.read_at(100, 10, Alignment::new(1)).await;
    assert!(result.is_err());

    // Try to read with length that exceeds buffer
    let result = reader.read_at(40, 20, Alignment::new(1)).await;
    assert!(result.is_err());
}

// ============================================================================
// Test task detaching
// ============================================================================

#[tokio::test]
async fn test_task_detach() {
    let handle = TokioRuntime::current();
    let counter = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&counter);
    let (tx, rx) = oneshot::channel::<()>();

    let task = handle.spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        c.fetch_add(1, Ordering::SeqCst);
        tx.send(())
    });

    // Detach the task so it continues running
    task.detach();

    // Wait for task to complete
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let _ = rx.await;

    // Task should have completed even though we detached it
    assert_eq!(counter.load(Ordering::SeqCst), 1);
}

// ============================================================================
// Test nested spawns
// ============================================================================

#[test]
fn test_nested_spawns() {
    let result =
        block_on(|h| h.spawn_nested(|h| async move { h.spawn(async move { 42 }).await + 10 }));
    assert_eq!(result, 52);
}
