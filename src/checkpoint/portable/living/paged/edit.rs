use super::*;

/// Differences between authenticated record commitments on the same grid.
/// Payload integrity is checked separately by Paged::verify.
#[derive(Debug, Serialize)]
pub struct Difference {
    pub changed_tiles: usize,
    pub changed_tile_bytes: u64,
    pub first_changed: Option<(usize, u64, u64)>,
    pub payloads_checked: bool,
}

impl Paged {
    pub fn diff(&mut self, other: &mut Paged) -> Fallible<Difference> {
        if self.geometry() != other.geometry()
            || self.tokens() != other.tokens()
            || self.count != other.count
        {
            return Err("diff requires matching geometry and cuts".into());
        }
        let mut d = Difference {
            changed_tiles: 0,
            changed_tile_bytes: 0,
            first_changed: None,
            payloads_checked: false,
        };
        let tokens = self.tokens();
        let stride = self.shape.stride as u64;
        for i in 0..self.pages.len() {
            for (a, b) in self.table(i)?.iter().zip(other.table(i)?) {
                if a.rows != b.rows {
                    return Err("diff requires identical cuts".into());
                }
                if a.raw != b.raw {
                    let n = a.rows.end - a.rows.start;
                    let start = a.rows.start % tokens;
                    d.changed_tiles += 1;
                    d.changed_tile_bytes += n * stride;
                    d.first_changed.get_or_insert((
                        (a.rows.start / tokens) as usize,
                        start,
                        start + n,
                    ));
                }
            }
        }
        Ok(d)
    }
    // Copy complete authenticated payloads verbatim. Strict copies also verify the decoded
    // bytes. Partial tiles always require expansion. A detached pin must come from a trusted encoder.
    fn copy_rows(&mut self, w: &mut Writer<'_>, stream: usize, r: Range<u64>) -> Fallible<()> {
        if r.is_empty() {
            return Ok(());
        }
        self.visit(self.shape.range(stream, r)?, |tile, part| {
            if part.len() == tile.len() {
                w.copy(tile)
            } else {
                tile.fill_validated(&mut w.planes, &mut w.decoded)?;
                w.push(Tile::encode(&w.decoded[part])?, false)
            }
        })
    }
    /// Keep the same token interval from every K and V stream.
    pub fn slice(&mut self, out: &Path, range: Range<u64>) -> Fallible<Receipt> {
        self.shape.range(0, range.clone())?;
        let shape = Shape::new(self.geometry().clone(), range.end - range.start)?;
        publish(out, shape, |w| {
            w.reuse = self.reuse;
            for i in 0..self.geometry().layers.len() * 2 {
                self.copy_rows(w, i, range.clone())?
            }
            Ok(())
        })
    }
    /// Replace a token interval across all streams. Empty destination inserts.
    /// This rearranges bytes only. The caller owns position and context semantics.
    pub fn splice(
        &mut self,
        out: &Path,
        replace: Range<u64>,
        donor: &mut Paged,
        take: Range<u64>,
    ) -> Fallible<Receipt> {
        if self.geometry() != donor.geometry()
            || replace.start > replace.end
            || replace.end > self.tokens()
        {
            return Err("invalid splice geometry or destination".into());
        }
        donor.shape.range(0, take.clone())?;
        let shape = Shape::new(
            self.geometry().clone(),
            self.tokens() - (replace.end - replace.start) + (take.end - take.start),
        )?;
        publish(out, shape, |w| {
            w.reuse = self.reuse && donor.reuse;
            for i in 0..self.geometry().layers.len() * 2 {
                self.copy_rows(w, i, 0..replace.start)?;
                donor.copy_rows(w, i, take.clone())?;
                self.copy_rows(w, i, replace.end..self.tokens())?;
            }
            Ok(())
        })
    }
    /// Preserve the original cuts for equal-length updates. By default all selected tiles are verified. Only affected
    /// destination tiles are re-encoded. Donor windows are always decoded.
    pub fn patch(&mut self, out: &Path, range: Range<u64>, donor: &mut Paged) -> Fallible<Receipt> {
        if self.geometry() != donor.geometry() || self.tokens() != donor.tokens() {
            return Err("patch requires matching shape and identity".into());
        }
        self.shape.range(0, range.clone())?;
        let tokens = self.tokens();
        let stride = self.shape.stride;
        publish(out, self.shape.clone(), |w| {
            w.reuse = self.reuse;
            let mut cache = None;
            let mut patch = Vec::new();
            for i in 0..self.count {
                let r = self.table(i / PAGE)?[i % PAGE].clone();
                let start = r.rows.start % tokens;
                let end = start + (r.rows.end - r.rows.start);
                let a = start.max(range.start);
                let b = end.min(range.end);
                let tile = self.load(&r)?;
                if a >= b {
                    w.copy(tile)?
                } else {
                    tile.fill_validated(&mut w.planes, &mut w.decoded)?;
                    let raw = &mut w.decoded;
                    patch.clear();
                    donor.read_rows(
                        donor.shape.range((r.rows.start / tokens) as usize, a..b)?,
                        None,
                        &mut cache,
                        &mut patch,
                    )?;
                    raw[(a - start) as usize * stride..(b - start) as usize * stride]
                        .copy_from_slice(&patch);
                    let encoded = Tile::encode(raw)?;
                    w.push(encoded, false)?
                }
            }
            if let Some((_, buf)) = cache {
                donor.decoded = buf;
            }
            Ok(())
        })
    }
    /// Rebuild the grid one decoded tile at a time, optionally isolating a prefix.
    pub fn repack(&mut self, out: &Path, prefix: usize) -> Fallible<Receipt> {
        let stride = self.shape.stride;
        let step = tile_rows(stride, self.tokens(), prefix);
        if prefix > BLOCK / stride || prefix as u64 > self.tokens() {
            return Err("invalid prefix".into());
        }
        publish(out, self.shape.clone(), |w| {
            w.reuse = self.reuse;
            for i in 0..self.geometry().layers.len() * 2 {
                let mut cache = None;
                let mut start = 0;
                while start < self.tokens() {
                    let n = if start == 0 && prefix > 0 {
                        prefix
                    } else {
                        step
                    };
                    let end = (start + n as u64).min(self.tokens());
                    let global = self.shape.range(i, start..end)?;
                    let record = self.locate(global.start)?;
                    if record.rows == global {
                        w.copy(self.load(&record)?)?
                    } else {
                        let mut raw = Vec::with_capacity((end - start) as usize * stride);
                        self.read_rows(global, None, &mut cache, &mut raw)?;
                        w.push(Tile::encode(&raw)?, false)?
                    }
                    start = end;
                }
                if let Some((_, buf)) = cache {
                    self.decoded = buf;
                }
            }
            Ok(())
        })
    }
}
