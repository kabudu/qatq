use super::*;
/// Reorder or select existing layer/head IDs and repack a bounded tile at a time.
pub struct Transform {
    pub layers: Vec<u32>,
    pub heads: Vec<u32>,
    pub tile_rows: usize,
    pub mode: Mode,
}
#[derive(Clone, Copy)]
pub enum Mode {
    /// Preserve compatible payloads verbatim and recompress changed boundaries.
    Reuse,
    /// Force the standard split/raw choice.
    Fast,
    /// Trial codecs on every output tile, excluding cross-layer prediction.
    Optimise(Policy),
}
impl Snapshot<'_> {
    /// Pass the same store to compact in place, or a new one for standalone export.
    pub fn transform(&self, dst: &Store, t: Transform) -> Fallible<Commit> {
        let g = self.geometry();
        let out = Geometry {
            layers: t.layers,
            heads: t.heads,
            ..g.clone()
        };
        let stride = out.check()?;
        if t.tile_rows == 0
            || t.tile_rows > TILE / stride
            || self.tokens().div_ceil(t.tile_rows) > RECORDS / (2 * out.layers.len())
        {
            return Err("invalid target tile count".into());
        }
        let map = |ids: &[u32], all: &[u32]| {
            ids.iter()
                .map(|id| all.iter().position(|a| a == id).ok_or("unknown axis"))
                .collect::<Result<Vec<_>, _>>()
        };
        let layers = map(&out.layers, &g.layers)?;
        let heads = map(&out.heads, &g.heads)?;
        let total = (stride as u64) * (self.tokens() as u64) * (2 * layers.len() as u64);
        let width = g.width * 2;
        let mut c = Commit::default();
        let mut streams = Vec::new();
        for layer in layers {
            for stream in [layer * 2, layer * 2 + 1] {
                let mut blocks = Vec::new();
                let mut buffer = Vec::with_capacity(t.tile_rows * stride);
                let mut left = self.tokens();
                let mut last: Option<&Tile> = None;
                for (i, b) in self.m.streams[stream].iter().enumerate() {
                    let data = self.payload(b)?;

                    if matches!(t.mode, Mode::Reuse)
                        && out.heads == g.heads
                        && buffer.is_empty()
                        && b.rows == left.min(t.tile_rows)
                        && data.first() != Some(&5)
                    {
                        if !last.is_some_and(|x| {
                            x.object == b.object && x.raw == b.raw && x.rows == b.rows
                        }) {
                            self.verify(stream, i, &data)?;
                            last = Some(b);
                            if !std::ptr::eq(dst, self.store) {
                                dst.publish(&format!("b-{}", b.object), &data, &mut c)?
                            }
                        }
                        c.copied += 1;
                        blocks.push(b.clone());
                        left -= b.rows;
                        continue;
                    }
                    let raw = self.verify(stream, i, &data)?;
                    for row in raw.chunks_exact(self.stride) {
                        for &head in &heads {
                            buffer.extend_from_slice(&row[head * width..(head + 1) * width])
                        }
                        left -= 1;
                        if buffer.len() == stride * t.tile_rows || left == 0 {
                            let packed = match t.mode {
                                Mode::Optimise(p) => {
                                    p.select(&buffer, &out, None, total, &mut c.plan)?
                                }
                                _ => encode(&buffer, &out)?,
                            };
                            blocks.push(dst.save(&buffer, stride, &packed, &mut c)?);
                            buffer.clear();
                        }
                    }
                }
                streams.push(blocks)
            }
        }
        dst.commit(
            Manifest {
                geometry: out,
                format: "QATQLG01".into(),
                tokens: self.tokens(),
                streams,
                pages: Vec::new(),
            },
            c,
        )
    }
}
