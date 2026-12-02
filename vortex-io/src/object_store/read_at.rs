// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::poll_fn;
use std::io;
use std::sync::Arc;

use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use object_store::GetOptions;
use object_store::GetRange;
use object_store::GetResultPayload;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use vortex_array::buffer::BufferHandle;
use vortex_array::memory::DefaultHostAllocator;
use vortex_array::memory::HostAllocatorRef;
use vortex_buffer::Alignment;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::CoalesceConfig;
use crate::VortexReadAt;
use crate::runtime::Executor;
use crate::runtime::Handle;
use crate::runtime::JoinOutcome;
#[cfg(not(target_arch = "wasm32"))]
use crate::std_file::read_exact_at;

/// Default number of concurrent requests to allow.
pub const DEFAULT_CONCURRENCY: usize = 192;

/// An object store backed I/O source.
pub struct ObjectStoreReadAt {
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    uri: Arc<str>,
    handle: Handle,
    allocator: HostAllocatorRef,
    concurrency: usize,
    coalesce_config: Option<CoalesceConfig>,
    version: Option<PinnedVersion>,
}

struct PinnedVersion {
    id: String,
    size: u64,
    executor: Arc<dyn Executor>,
}

impl ObjectStoreReadAt {
    /// Create a new object store source.
    pub fn new(store: Arc<dyn ObjectStore>, path: ObjectPath, handle: Handle) -> Self {
        Self::new_with_allocator(store, path, handle, Arc::new(DefaultHostAllocator))
    }

    /// Create a new object store source with a custom writable buffer allocator.
    pub fn new_with_allocator(
        store: Arc<dyn ObjectStore>,
        path: ObjectPath,
        handle: Handle,
        allocator: HostAllocatorRef,
    ) -> Self {
        let uri = Arc::from(path.to_string());
        Self {
            store,
            path,
            uri,
            handle,
            allocator,
            concurrency: DEFAULT_CONCURRENCY,
            coalesce_config: Some(CoalesceConfig::object_storage()),
            version: None,
        }
    }

    /// Bind reads to the immutable object version and length present in a sealed manifest.
    ///
    /// Supply the canonical URL of this store and object path from the same read view.
    /// URI-keyed Vortex caches then distinguish buckets, endpoints and object versions.
    /// The reader retains the executor adapter. The caller keeps its runtime running.
    /// Use a fixed Tokio handle when reads can be invoked outside its current runtime context.
    pub fn with_version(
        mut self,
        mut object_url: url::Url,
        version: String,
        size: u64,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            !version.trim().is_empty() && version != "null",
            "Expected an immutable object version"
        );
        vortex_ensure!(
            object_url.query().is_none() && object_url.fragment().is_none(),
            "Expected a canonical object URL without a query or fragment"
        );
        object_url
            .query_pairs_mut()
            .append_pair("versionId", &version);
        self.uri = Arc::from(object_url.as_str());
        let executor = self
            .handle
            .retain_executor()
            .ok_or_else(|| vortex_err!("Cannot pin an object with a dropped I/O executor"))?;
        self.version = Some(PinnedVersion {
            id: version,
            size,
            executor,
        });
        Ok(self)
    }

    /// Set the concurrency for this source.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Set the coalesce config for this source.
    pub fn with_coalesce_config(mut self, config: CoalesceConfig) -> Self {
        self.coalesce_config = Some(config);
        self
    }
}

impl VortexReadAt for ObjectStoreReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.coalesce_config
    }

    fn concurrency(&self) -> usize {
        self.concurrency
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        if let Some(version) = &self.version {
            return futures::future::ready(Ok(version.size)).boxed();
        }
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        async move {
            store
                .head(&path)
                .await
                .map(|h| h.size)
                .map_err(VortexError::from)
        }
        .boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        let handle = self.handle.clone();
        let allocator = Arc::clone(&self.allocator);
        let version = self
            .version
            .as_ref()
            .map(|version| (version.id.clone(), version.size));

        // Requires to deal with borrowed lifetimes
        let io_handle = handle.clone();

        let task = handle
                .spawn_io(async move {
                    let end = offset.checked_add(u64::try_from(length)?)
                        .ok_or_else(|| vortex_error::vortex_err!("Object range overflow"))?;
                    let range = offset..end;
                    if let Some((_, size)) = &version {
                        vortex_ensure!(end <= *size, "Read exceeds sealed object length");
                    }
                    let mut buffer = allocator.allocate(length, alignment)?;
                    if length == 0 && version.is_some() {
                        return Ok(BufferHandle::new_host(buffer.freeze()));
                    }

                    let response = store
                        .get_opts(
                            &path,
                            GetOptions {
                                range: Some(GetRange::Bounded(range.clone())),
                                version: version.as_ref().map(|(id, _)| id.clone()),
                                ..Default::default()
                            },
                        )
                        .await?;

                    if let Some((id, size)) = version {
                        vortex_ensure!(
                            response.meta.version.as_deref() == Some(id.as_str())
                                && response.meta.size == size && response.range == range,
                            "Object response does not match the pinned version, length and range"
                        );
                    }
                    let buffer = match response.payload {
                        #[cfg(not(target_arch = "wasm32"))]
                        GetResultPayload::File(file, _) => {
                            io_handle
                                .spawn_blocking(move || {
                                    read_exact_at(&file, buffer.as_mut_slice(), range.start)?;
                                    Ok::<_, io::Error>(buffer)
                                })
                                .await
                                .map_err(io::Error::other)?
                        }
                        #[cfg(target_arch = "wasm32")]
                        GetResultPayload::File(..) => {
                            unreachable!("File payload not supported on wasm32")
                        }
                        GetResultPayload::Stream(mut byte_stream) => {
                            let mut written = 0usize;
                            while let Some(bytes) = byte_stream.next().await {
                                let bytes = bytes?;
                                let end = written + bytes.len();
                                vortex_ensure!(
                                    end <= length,
                                    "Object store stream returned too many bytes: {} > expected {} (range: {:?})",
                                    end,
                                    length,
                                    range
                                );
                                buffer.as_mut_slice()[written..end].copy_from_slice(&bytes);
                                written = end;
                            }

                            vortex_ensure!(
                                written == length,
                                "Object store stream returned {} bytes but expected {} bytes (range: {:?})",
                                written,
                                length,
                                range
                            );

                            buffer
                        }
                    };

                    Ok(BufferHandle::new_host(buffer.freeze()))
                });
        let Some(version) = &self.version else {
            return task.boxed();
        };
        let executor = Arc::clone(&version.executor);
        async move {
            // Hold the adapter across a returned future without making the spawned task own it.
            let _executor = executor;
            let mut task = task;
            match poll_fn(|cx| task.poll_join(cx)).await {
                JoinOutcome::Completed(result) => result,
                JoinOutcome::Panicked(panic) => std::panic::resume_unwind(panic),
                JoinOutcome::Aborted => {
                    Err(vortex_err!("Runtime stopped while reading a pinned object"))
                }
            }
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {

    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use object_store::PutPayload;
    use object_store::memory::InMemory;

    use super::*;
    use crate::runtime::AbortHandle;
    use crate::runtime::AbortHandleRef;
    use crate::runtime::Executor;

    const TEST_DATA: &[u8] = b"object store test data";

    #[derive(Default)]
    struct CountingExecutor {
        spawn_count: AtomicUsize,
        spawn_io_count: AtomicUsize,
    }

    impl Executor for CountingExecutor {
        fn spawn(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.spawn_count.fetch_add(1, Ordering::SeqCst);
            TokioAbortHandle::new_handle(tokio::spawn(fut).abort_handle())
        }

        fn spawn_io(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.spawn_io_count.fetch_add(1, Ordering::SeqCst);
            TokioAbortHandle::new_handle(tokio::spawn(fut).abort_handle())
        }

        fn spawn_cpu(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            TokioAbortHandle::new_handle(tokio::spawn(async move { task() }).abort_handle())
        }

        fn spawn_blocking_io(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            TokioAbortHandle::new_handle(tokio::task::spawn_blocking(task).abort_handle())
        }
    }

    struct TokioAbortHandle(tokio::task::AbortHandle);

    impl TokioAbortHandle {
        fn new_handle(handle: tokio::task::AbortHandle) -> AbortHandleRef {
            Box::new(Self(handle))
        }
    }

    impl AbortHandle for TokioAbortHandle {
        fn abort(self: Box<Self>) {
            self.0.abort();
        }
    }

    #[tokio::test]
    async fn pinned_identity_bounds_and_missing_version() -> anyhow::Result<()> {
        let executor = Arc::new(CountingExecutor::default()) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&executor));

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let path = ObjectPath::from("object.bin");
        let object_url: url::Url = "s3://bucket/object.bin".parse()?;
        let open =
            |version: &str| {
                ObjectStoreReadAt::new(Arc::clone(&store), path.clone(), handle.clone())
                    .with_version(object_url.clone(), version.to_owned(), 4)
            };
        assert!(open("null").is_err());
        assert!(open("").is_err());
        let pinned = open("first")?;
        assert_ne!(pinned.uri(), open("second")?.uri());
        assert_eq!(pinned.size().await?, 4);
        drop(executor);
        let empty = pinned.read_at(0, 0, Alignment::none()).await?;
        assert_eq!(empty.len(), 0);
        let unbound = ObjectStoreReadAt::new(Arc::clone(&store), path.clone(), handle.clone());
        assert!(unbound.read_at(0, 0, Alignment::none()).await.is_err());
        assert!(pinned.read_at(3, 2, Alignment::new(1)).await.is_err());
        assert!(
            pinned
                .read_at(u64::MAX, 2, Alignment::new(1))
                .await
                .is_err()
        );
        assert!(pinned.read_at(0, 4, Alignment::new(1)).await.is_err());
        Ok(())
    }

    #[cfg(feature = "tokio")]
    #[test]
    fn pinned_reader_reports_a_shutdown_tokio_runtime() -> anyhow::Result<()> {
        use crate::runtime::BlockingRuntime;
        use crate::runtime::tokio::TokioRuntime;

        let tokio = tokio::runtime::Builder::new_current_thread().build()?;
        let adapter = TokioRuntime::from(tokio.handle());
        let reader = ObjectStoreReadAt::new(
            Arc::new(InMemory::new()),
            ObjectPath::from("object.bin"),
            adapter.handle(),
        )
        .with_version("s3://bucket/object.bin".parse()?, "first".to_owned(), 4)?;
        drop(adapter);
        drop(tokio);
        let result = futures::executor::block_on(reader.read_at(0, 1, Alignment::none()));
        assert!(result.is_err_and(|e| e.to_string().contains("Runtime stopped")));
        Ok(())
    }

    #[tokio::test]
    async fn read_at_uses_spawn_io() -> anyhow::Result<()> {
        let executor = Arc::new(CountingExecutor::default());
        let runtime = Arc::clone(&executor) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&runtime));

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let path = ObjectPath::from("test.bin");
        store.put(&path, PutPayload::from_static(TEST_DATA)).await?;

        let reader = ObjectStoreReadAt::new(store, path, handle);
        let buffer = reader.read_at(7, 5, Alignment::new(1)).await?;

        assert_eq!(buffer.to_host().await.as_slice(), b"store");
        assert_eq!(executor.spawn_io_count.load(Ordering::SeqCst), 1);
        assert_eq!(executor.spawn_count.load(Ordering::SeqCst), 0);

        Ok(())
    }
}
