// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;

use crate::CoalesceConfig;
use crate::ReadAuthorization;
use crate::VortexReadAt;
use crate::compat::Compat;

/// Compatibility adapter for `VortexReadAt` implementations that are based on Tokio.
#[deny(clippy::missing_trait_methods)]
impl<R: VortexReadAt> VortexReadAt for Compat<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.inner().uri()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        let authorize = self.inner().read_authorization()?;
        Some(Arc::new(move || {
            Compat::new_in_runtime(|| authorize()).boxed()
        }))
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.inner().max_read_size()
    }

    fn uses_tiered_cache(&self) -> bool {
        self.inner().uses_tiered_cache()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.inner().coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.inner().concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        Compat::new_in_runtime(|| self.inner().size()).boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        Compat::new_in_runtime(|| self.inner().read_at(offset, length, alignment)).boxed()
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        Compat::new_in_runtime(|| self.inner().read_many(ranges, alignment, max_concurrency))
            .boxed()
    }

    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        Compat::new_in_runtime(|| {
            self.inner()
                .read_many_at_size(ranges, alignment, max_concurrency, expected_size)
        })
        .boxed()
    }
}
