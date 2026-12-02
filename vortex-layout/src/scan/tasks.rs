// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Split scanning task implementation.

use std::ops::BitAnd;
use std::sync::Arc;

use bit_vec::BitVec;
use futures::FutureExt;
use futures::Stream;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_io::ReadAuthorization;
use vortex_mask::Mask;
use vortex_scan::row_mask::RowMask;

use crate::LayoutReader;
use crate::scan::filter::FilterExpr;

pub type TaskFuture<A> = BoxFuture<'static, VortexResult<A>>;

pub(crate) fn empty_scan_tasks<A: 'static>(
    authorize: Option<Arc<ReadAuthorization>>,
) -> Vec<TaskFuture<Option<A>>> {
    authorize
        .map(|authorize| {
            async move {
                authorize().await?;
                Ok(None)
            }
            .boxed()
        })
        .into_iter()
        .collect()
}

pub(crate) fn guard_delivery<A: Send + 'static>(
    stream: impl Stream<Item = VortexResult<A>> + Send + 'static,
    authorize: Option<Arc<ReadAuthorization>>,
) -> BoxStream<'static, VortexResult<A>> {
    let Some(authorize) = authorize else {
        return stream.boxed();
    };
    async_stream::try_stream! {
        authorize().await?;
        futures::pin_mut!(stream);
        while let Some(result) = stream.next().await {
            let rows = result?;
            // A split can complete while its output is buffered behind another split.
            authorize().await?;
            yield rows;
        }
        authorize().await?;
    }
    .boxed()
}

/// Logic for executing a single split reading task.
/// N.B. read_mask should be evaluated against all_false() before calling this
/// method to avoid creating an empty TaskFuture.
///
/// # Task execution flow
///
/// First, the task's row range (split) is intersected with the global file row-range requested,
/// if any.
///
/// The intersected row range is then further reduced via expression-based pruning. After pruning
/// has eliminated more blocks, the full filter is executed over the remainder of the split.
///
/// This mask is then provided to the reader to perform a filtered projection over the split data,
/// finally mapping the Vortex columnar record batches into some result type `A`.
pub fn split_exec<A: 'static + Send>(
    ctx: Arc<TaskContext<A>>,
    read_mask: RowMask,
    limit: Option<&mut u64>,
) -> VortexResult<TaskFuture<Option<A>>> {
    let row_range = read_mask.row_range();
    let row_mask = read_mask.mask().clone();

    let filter_mask = match ctx.filter.as_ref() {
        // No filter == immediate mask
        None => {
            let row_mask = match limit {
                Some(l) if *l == 0 => Mask::new_false(row_mask.len()),
                Some(l) => {
                    let true_count = row_mask.true_count();
                    let mask_limit = usize::try_from(*l)
                        .map(|l| l.min(true_count))
                        .unwrap_or(true_count);
                    let row_mask = row_mask.limit(mask_limit);
                    *l -= mask_limit as u64;
                    row_mask
                }
                None => row_mask,
            };

            MaskFuture::ready(row_mask)
        }
        Some(filter) => {
            // NOTE: it's very important that the pruning and filter evaluations are built OUTSIDE
            // the future. Registering these row ranges eagerly is a hint to the IO system that
            // we want to start prefetching the IO for this split.
            let reader = Arc::clone(&ctx.reader);
            let filter = Arc::clone(filter);
            let row_range = row_range.clone();

            MaskFuture::new(row_mask.len(), async move {
                let mut mask = row_mask;
                let mut dynamic_versions = vec![None; filter.conjuncts().len()];

                // TODO(ngates): we could use FuturedUnordered to intersect the masks in parallel.
                for (idx, conjunct) in filter.conjuncts().iter().enumerate() {
                    if mask.all_false() {
                        return Ok(mask);
                    }

                    // Store the latest version of the dynamic expression prior to pruning.
                    // We will re-run the pruning later if the version has changed in the meantime.
                    dynamic_versions[idx] = filter.dynamic_updates(idx).map(|du| du.version());

                    let conjunct_mask = reader
                        .pruning_evaluation(&row_range, conjunct, mask.clone())?
                        .await?;
                    mask = mask.bitand(&conjunct_mask);
                }

                // Now we loop through the conjuncts in the preferred order and evaluate them.
                let mut remaining = BitVec::from_elem(filter.conjuncts().len(), true);
                while let Some(idx) = filter.next_conjunct(&remaining) {
                    remaining.set(idx, false);
                    if mask.all_false() {
                        return Ok(mask);
                    }

                    let conjunct = &filter.conjuncts()[idx];

                    // If the dynamic expression has changed since pruning, re-run the pruning.
                    // Store the dynamic update once to avoid TOCTOU race condition
                    let current_version = filter.dynamic_updates(idx).map(|du| du.version());
                    if let Some(dv) = current_version
                        && dynamic_versions[idx].is_none_or(|v| v < dv)
                    {
                        // The dynamic expression has been updated, re-run the pruning.
                        dynamic_versions[idx] = Some(dv);
                        let conjunct_mask = reader
                            .pruning_evaluation(&row_range, conjunct, mask.clone())?
                            .await?;
                        mask = mask.bitand(&conjunct_mask);
                    }
                    if mask.all_false() {
                        return Ok(mask);
                    }

                    let conjunct_mask = reader
                        .filter_evaluation(&row_range, conjunct, MaskFuture::ready(mask))?
                        .await?;
                    filter.report_selectivity(idx, conjunct_mask.density());

                    // Filter evaluations return a mask already intersected with the input mask.
                    mask = conjunct_mask;
                }

                Ok(mask)
            })
        }
    };

    // Step 4: execute the projection, only at the mask for rows which match the filter
    let projection_future =
        ctx.reader
            .projection_evaluation(&row_range, &ctx.projection, filter_mask.clone())?;

    let mapper = Arc::clone(&ctx.mapper);
    let authorize = ctx.reader.read_authorization();
    let array_fut = async move {
        if let Some(authorize) = &authorize {
            authorize().await?;
        }
        let mask = filter_mask.await?;
        let output = if mask.all_false() {
            None
        } else {
            let array = projection_future.await?;
            if let Some(authorize) = &authorize {
                authorize().await?;
            }
            Some(mapper(array)?)
        };
        if let Some(authorize) = &authorize {
            authorize().await?;
        }
        Ok(output)
    };

    Ok(array_fut.boxed())
}

/// Information needed to execute a single split task.
///
/// Row selection is evaluated before creating a split task so it's not included
pub struct TaskContext<A> {
    /// The shared filter expression.
    pub filter: Option<Arc<FilterExpr>>,
    /// The layout reader.
    pub reader: Arc<dyn LayoutReader>,
    /// The projection expression to apply to gather the scanned rows.
    pub projection: BoundExpression,
    /// Function that maps into an A.
    pub mapper: Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use futures::executor::block_on;
    use futures::stream;
    use vortex_error::vortex_err;

    use super::*;

    #[test]
    fn revocation_is_checked_between_buffered_results() {
        block_on(async {
            let allowed = Arc::new(AtomicBool::new(true));
            let authorize: Arc<ReadAuthorization> = Arc::new({
                let allowed = Arc::clone(&allowed);
                move || {
                    let allowed = allowed.load(Ordering::Acquire);
                    async move {
                        if allowed {
                            Ok(())
                        } else {
                            Err(vortex_err!("Revoked"))
                        }
                    }
                    .boxed()
                }
            });
            let buffered = stream::iter([Ok(1u8), Ok(2)]);
            let scan = guard_delivery(buffered, Some(authorize));
            futures::pin_mut!(scan);
            assert!(matches!(scan.next().await, Some(Ok(1))));
            allowed.store(false, Ordering::Release);
            assert!(matches!(scan.next().await, Some(Err(_))));
            assert!(scan.next().await.is_none());
        });
    }
}
