// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_io::ReadAuthorization;
use vortex_layout::ArrayFuture;
use vortex_layout::LayoutReader;
use vortex_layout::LayoutReaderRef;
use vortex_layout::RowSplits;
use vortex_layout::SplitRange;
use vortex_layout::segments::SegmentFuture;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_mask::Mask;

#[derive(Clone)]
pub(crate) struct ReadGuard(pub Arc<ReadAuthorization>);

impl ReadGuard {
    pub(crate) async fn check(&self) -> VortexResult<()> {
        (self.0)().await
    }

    fn protect<T: Send + 'static>(
        &self,
        read: impl Future<Output = VortexResult<T>> + Send + 'static,
    ) -> BoxFuture<'static, VortexResult<T>> {
        let guard = self.clone();
        Box::pin(async move {
            guard.check().await?;
            let data = read.await?;
            guard.check().await?;
            Ok(data)
        })
    }

    pub(crate) fn layout(&self, inner: LayoutReaderRef) -> LayoutReaderRef {
        Arc::new(GuardedLayoutReader {
            inner,
            guard: self.clone(),
        })
    }

    pub(crate) fn segments(&self, inner: Arc<dyn SegmentSource>) -> Arc<dyn SegmentSource> {
        Arc::new(GuardedSegmentSource {
            inner,
            guard: self.clone(),
        })
    }
}

struct GuardedLayoutReader {
    inner: LayoutReaderRef,
    guard: ReadGuard,
}

impl LayoutReader for GuardedLayoutReader {
    fn name(&self) -> &Arc<str> {
        self.inner.name()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        Some(Arc::clone(&self.guard.0))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dtype(&self) -> &DType {
        self.inner.dtype()
    }

    fn row_count(&self) -> u64 {
        self.inner.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.inner.register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        let result = self.inner.pruning_evaluation(row_range, expr, mask)?;
        Ok(MaskFuture::new(result.len(), self.guard.protect(result)))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let result = self.inner.filter_evaluation(row_range, expr, mask)?;
        Ok(MaskFuture::new(result.len(), self.guard.protect(result)))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        Ok(self
            .guard
            .protect(self.inner.projection_evaluation(row_range, expr, mask)?))
    }
}

struct GuardedSegmentSource {
    inner: Arc<dyn SegmentSource>,
    guard: ReadGuard,
}

impl SegmentSource for GuardedSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let inner = Arc::clone(&self.inner);
        self.guard.protect(async move { inner.request(id).await })
    }
}
