use super::*;
use std::ops::Range;

/// Results in request order. Failed members expose no bytes. A corrupt
/// predictor fails exactly the requests that depend on it.
pub struct Batch {
    pub outputs: Vec<Result<Vec<u8>, String>>,
    /// Distinct scheduled payloads, including any failed verifications.
    pub blocks: usize,
    /// Encoded bytes scheduled, excluding alignment and the shared index.
    pub encoded_bytes: usize,
}

type Cache = Vec<Option<Result<Vec<u8>, String>>>;
fn lookup(cache: &Cache, i: usize) -> Result<&[u8], String> {
    cache[i]
        .as_ref()
        .ok_or("missing collective block")?
        .as_deref()
        .map_err(Clone::clone)
}
type Plan<'a> = Result<(&'a [usize], Range<usize>), String>;
struct Prepared<'a> {
    plans: Vec<Plan<'a>>,
    cache: Cache,
    blocks: usize,
    encoded_bytes: usize,
}
impl Archive<'_> {
    /// Restore one complete snapshot.
    pub fn restore(&self, index: usize) -> Result<Vec<u8>, String> {
        self.restore_range(index, 0..self.len)
    }
    /// Restore only blocks intersecting this nonempty, word-aligned byte range.
    pub fn restore_range(&self, index: usize, range: Range<usize>) -> Result<Vec<u8>, String> {
        self.ranges(&[(index, range)], 1)?
            .outputs
            .pop()
            .ok_or("missing output")?
    }
    /// Decode each distinct block once per call. Up to 16 requests and 256 MiB
    /// total output. Jobs is an upper bound (1..=16). Duplicate requests allowed.
    pub fn restore_many(&self, indices: &[usize], jobs: usize) -> Result<Batch, String> {
        if indices.len() > MAX_ROWS {
            return Err("too many requests".into());
        }
        self.ranges(
            &indices
                .iter()
                .map(|&i| (i, 0..self.len))
                .collect::<Vec<_>>(),
            jobs,
        )
    }
    /// Batched byte ranges. Admission failures reject the whole call. Invalid
    /// indices and ranges return errors only for those individual requests.
    pub fn ranges(&self, requests: &[(usize, Range<usize>)], jobs: usize) -> Result<Batch, String> {
        let Prepared {
            plans,
            cache,
            blocks,
            encoded_bytes,
        } = self.prepare(requests, jobs)?;
        let outputs = plans
            .into_iter()
            .map(|plan| {
                let (ids, r) = plan?;
                let mut out = Vec::new();
                out.try_reserve_exact(r.len()).map_err(|e| e.to_string())?;
                for (j, &i) in ids.iter().enumerate() {
                    let bytes = lookup(&cache, i)?;
                    let start = if j == 0 { r.start % BLOCK } else { 0 };
                    let n = (r.len() - out.len()).min(bytes.len() - start);
                    out.extend_from_slice(&bytes[start..start + n]);
                }
                if out.len() != r.len() {
                    return Err("incomplete collective output".into());
                }
                Ok(out)
            })
            .collect();
        Ok(Batch {
            outputs,
            blocks,
            encoded_bytes,
        })
    }

    /// Fill caller-owned destinations after verification. Each failed member's
    /// destination remains completely unchanged. Successful members are
    /// independent. Destination sizes must equal the full snapshot length.
    pub fn restore_into(
        &self,
        targets: &mut [(usize, &mut [u8])],
        jobs: usize,
    ) -> Result<Vec<Result<(), String>>, String> {
        if targets.len() > MAX_ROWS || targets.iter().any(|(_, out)| out.len() != self.len) {
            return Err("invalid collective destinations".into());
        }
        let requests = targets
            .iter()
            .map(|(id, _)| (*id, 0..self.len))
            .collect::<Vec<_>>();
        let Prepared { plans, cache, .. } = self.prepare(&requests, jobs)?;
        Ok(plans
            .into_iter()
            .zip(targets)
            .map(|(plan, (_, out))| {
                let (ids, _) = plan?;
                let pieces = ids
                    .iter()
                    .map(|&i| lookup(&cache, i))
                    .collect::<Result<Vec<_>, _>>()?;
                // Header validation binds each record to its exact tile length.
                // No further fallible processing after the first write.
                for (dst, bytes) in out.chunks_mut(BLOCK).zip(pieces) {
                    dst.copy_from_slice(bytes);
                }
                Ok(())
            })
            .collect())
    }

    fn prepare(
        &self,
        requests: &[(usize, Range<usize>)],
        jobs: usize,
    ) -> Result<Prepared<'_>, String> {
        if !(1..=MAX_ROWS).contains(&requests.len()) || !(1..=16).contains(&jobs) {
            return Err("invalid batch limits".into());
        }
        let mut wanted = vec![false; self.records.len()];
        let mut total = 0usize;
        let mut plans = Vec::new();
        for (index, r) in requests {
            let plan = self.row(*index).and_then(|row| {
                if r.is_empty()
                    || r.end > self.len
                    || !r.start.is_multiple_of(2)
                    || !r.end.is_multiple_of(2)
                {
                    return Err("invalid collective byte range".into());
                }
                let blocks = &row[r.start / BLOCK..r.end.div_ceil(BLOCK)];
                for &i in blocks {
                    wanted[i] = true;
                    if let Some(b) = self.records[i].base {
                        wanted[b] = true
                    }
                }
                total = total.saturating_add(r.len());
                Ok((blocks, r.clone()))
            });
            plans.push(plan);
        }
        if total > MAX_TOTAL {
            return Err("batch output limit".into());
        }
        let mut cache: Cache = vec![None; wanted.len()];
        let mut blocks = 0;
        let mut encoded_bytes = 0;
        for dependent in [false, true] {
            let ids: Vec<_> = self
                .records
                .iter()
                .enumerate()
                .filter_map(|(i, r)| {
                    if wanted[i] && r.base.is_some() == dependent {
                        encoded_bytes += r.body.len();
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            if ids.is_empty() {
                continue;
            }
            blocks += ids.len();
            let work = |&i: &usize| {
                let parent = self.records[i]
                    .base
                    .map(|b| lookup(&cache, b))
                    .transpose()?;
                self.decode(i, parent)
            };
            let mut results = vec![None; ids.len()];
            if jobs == 1 || ids.len() == 1 {
                for (slot, i) in results.iter_mut().zip(&ids) {
                    *slot = Some(work(i));
                }
            } else {
                let width = ids.len().div_ceil(jobs);
                std::thread::scope(|scope| -> Result<(), String> {
                    let mut handles = Vec::new();
                    for (part, out) in ids.chunks(width).zip(results.chunks_mut(width)) {
                        let f = &work;
                        handles.push(
                            std::thread::Builder::new()
                                .spawn_scoped(scope, move || {
                                    for (slot, i) in out.iter_mut().zip(part) {
                                        *slot = Some(f(i));
                                    }
                                })
                                .map_err(|e| e.to_string())?,
                        );
                    }
                    for h in handles {
                        h.join().map_err(|_| "batch worker stopped")?
                    }
                    Ok(())
                })?;
            }
            for (i, result) in ids.into_iter().zip(results) {
                cache[i] = result
            }
        }
        Ok(Prepared {
            plans,
            cache,
            blocks,
            encoded_bytes,
        })
    }
}
