use super::*;
use std::collections::HashSet;

impl Snapshot<'_> {
    /// Share complete records and rewrite only the last partial record per stream.
    /// Branch from this pin with Store::append. Identical branches share a pin.
    pub fn prefix(&self, tokens: usize) -> Fallible<Commit> {
        if !(1..=self.tokens()).contains(&tokens) {
            return Err("invalid fork point".into());
        }
        let mut m = self.m.clone();
        m.tokens = tokens;
        m.pages.clear();
        let mut c = Commit::default();
        for (stream, s) in m.streams.iter_mut().enumerate() {
            let mut left = tokens;
            for i in 0..s.len() {
                if s[i].rows > left {
                    let raw = self.unpack(stream, i)?;
                    let tail = &raw[..left * self.stride];
                    s[i] = self.store.save(
                        tail,
                        self.stride,
                        &encode(tail, self.geometry())?,
                        &mut c,
                    )?;
                } else {
                    c.copied += 1
                }
                left -= s[i].rows;
                if left == 0 {
                    s.truncate(i + 1);
                    break;
                }
            }
        }
        self.store.commit(m, c)
    }
    /// Copy this generation into a separate store with no ancestor dependencies.
    pub fn export(&self, dst: &Store) -> Fallible<Commit> {
        let mut c = Commit::default();
        for (stream, s) in self.m.streams.iter().enumerate() {
            for (index, b) in s.iter().enumerate() {
                let data = self.payload(b)?;
                self.verify(stream, index, &data)?;
                dst.publish(&format!("b-{}", b.object), &data, &mut c)?;
            }
        }
        let mut m = self.m.clone();
        m.pages.clear();
        dst.commit(m, c)
    }
}
impl Store {
    /// Delete a single content identity, including all aliases of this pin.
    /// Requires exclusive access, including absence of live snapshot borrows.
    pub fn forget(&mut self, pin: &str) -> Fallible<()> {
        self.snapshot(pin)?;
        fs::remove_file(self.path.join(format!("g-{pin}"))).map_err(err)?;
        self.barrier()
    }
    /// Sweep unreferenced objects only after reading every surviving manifest.
    pub fn collect(&mut self) -> Fallible<usize> {
        self.collect_bounded(RECORDS * 4)
    }
    pub(super) fn collect_bounded(&mut self, max_live: usize) -> Fallible<usize> {
        self.barrier()?;
        let mut live = HashSet::new();
        for e in fs::read_dir(&self.path).map_err(err)? {
            let name = e.map_err(err)?.file_name();
            if let Some(pin) = name
                .to_str()
                .and_then(|s| s.strip_prefix("g-"))
                .filter(|s| is_digest(s))
            {
                let m = self.snapshot(pin)?.m;
                for id in m
                    .streams
                    .into_iter()
                    .flatten()
                    .map(|b| b.object)
                    .chain(m.pages.into_iter().flatten())
                {
                    live.insert(id);
                    if live.len() > max_live {
                        return Err("collection requires smaller store".into());
                    }
                }
            }
        }
        let mut removed = 0;
        for e in fs::read_dir(&self.path).map_err(err)? {
            let e = e.map_err(err)?;
            let name = e.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_prefix("b-"))
                .filter(|s| is_digest(s))
                && !live.contains(id)
                && e.file_type().map_err(err)?.is_file()
            {
                fs::remove_file(e.path()).map_err(err)?;
                removed += 1;
            }
        }
        self.barrier()?;
        Ok(removed)
    }
}
impl Snapshot<'_> {
    /// Replace complete token rows in a single stream. Detach any affected
    /// dependent prediction so all other streams retain their original values.
    pub fn replace(&self, stream: usize, first: usize, rows: &[u8]) -> Fallible<Commit> {
        if stream >= self.m.streams.len()
            || rows.is_empty()
            || !rows.len().is_multiple_of(self.stride)
            || first > self.tokens()
            || rows.len() / self.stride > self.tokens() - first
        {
            return Err("invalid replacement range".into());
        }
        let mut m = self.m.clone();
        m.pages.clear();
        let mut c = Commit::default();
        let end = first + rows.len() / self.stride;
        let mut at = 0;
        for (i, b) in self.m.streams[stream].iter().enumerate() {
            let next = at + b.rows;
            let a = first.max(at);
            let z = end.min(next);
            if a < z {
                let mut raw = self.unpack(stream, i)?;
                let dst = &mut raw[(a - at) * self.stride..(z - at) * self.stride];
                let src = &rows[(a - first) * self.stride..(z - first) * self.stride];
                if dst != src {
                    dst.copy_from_slice(src);
                    let dep = stream + 2;
                    if stream % 4 < 2
                        && dep < m.streams.len()
                        && self.payload(&m.streams[dep][i])?.first() == Some(&5)
                    {
                        let value = self.unpack(dep, i)?;
                        m.streams[dep][i] = self.store.save(
                            &value,
                            self.stride,
                            &encode(&value, self.geometry())?,
                            &mut c,
                        )?;
                    }
                    m.streams[stream][i] = self.store.save(
                        &raw,
                        self.stride,
                        &encode(&raw, self.geometry())?,
                        &mut c,
                    )?;
                }
            }
            at = next;
            if at >= end {
                break;
            }
        }
        self.store.commit(m, c)
    }
}
