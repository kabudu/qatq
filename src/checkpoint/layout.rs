use std::{
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use serde::Deserialize;

use super::{
    Layout, MAX_FORMAT, digest, open_regular, read_bounded, read_json, validate_layout,
    write_staged,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayoutMap {
    version: u32,
    layout_sha256: String,
    blocks: Vec<Option<Mapping>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mapping {
    shape: [usize; 3],
    order: [usize; 3],
    #[serde(default)]
    big_endian: bool,
}

impl Mapping {
    fn strides(&self, width: usize, len: usize) -> Result<[usize; 3], String> {
        let mut strides = [0; 3];
        let mut size = width;
        for axis in self.order.into_iter().rev() {
            if axis >= 3 || strides[axis] != 0 || self.shape[axis] == 0 {
                return Err("invalid dense tensor layout permutation or shape".into());
            }
            strides[axis] = size;
            size = size
                .checked_mul(self.shape[axis])
                .ok_or("tensor layout size overflow")?;
        }
        if size != len {
            return Err("tensor layout shape differs from checkpoint block size".into());
        }
        Ok(strides)
    }

    fn convert(
        &self,
        input: &[u8],
        output: &mut [u8],
        normalize: bool,
        width: usize,
        strides: [usize; 3],
    ) {
        let [tokens, heads, channels] = self.shape;
        if strides[2] == width {
            let row_bytes = channels * width;
            for token in 0..tokens {
                for head in 0..heads {
                    let physical = token * strides[0] + head * strides[1];
                    let canonical = (token * heads + head) * row_bytes;
                    let (src, dst) = if normalize {
                        (physical, canonical)
                    } else {
                        (canonical, physical)
                    };
                    let destination = &mut output[dst..dst + row_bytes];
                    destination.copy_from_slice(&input[src..src + row_bytes]);
                    if self.big_endian {
                        match width {
                            2 => destination
                                .as_chunks_mut::<2>()
                                .0
                                .iter_mut()
                                .for_each(|word| word.reverse()),
                            4 => destination
                                .as_chunks_mut::<4>()
                                .0
                                .iter_mut()
                                .for_each(|word| word.reverse()),
                            _ => unreachable!("validated native tensor width"),
                        }
                    }
                }
            }
            return;
        }
        let mut canonical = 0;
        for token in 0..tokens {
            for head in 0..heads {
                let row = token * strides[0] + head * strides[1];
                for channel in 0..channels {
                    let packed = row + channel * strides[2];
                    let (src, dst) = if normalize {
                        (packed, canonical)
                    } else {
                        (canonical, packed)
                    };
                    let from = &input[src..src + width];
                    let to = &mut output[dst..dst + width];
                    to.copy_from_slice(from);
                    if self.big_endian {
                        to.reverse();
                    }
                    canonical += width;
                }
            }
        }
    }
}

pub(super) fn convert(
    layout: &Path,
    map: &Path,
    input: &Path,
    output: &Path,
    normalize: bool,
) -> Result<(), String> {
    let bytes = read_bounded(layout, MAX_FORMAT)?;
    let map: LayoutMap = read_json(map, MAX_FORMAT)?;
    if map.layout_sha256 != digest(&bytes) {
        return Err("layout map SHA-256 does not match checkpoint layout".into());
    }
    let layout: Layout = serde_json::from_slice(&bytes).map_err(|err| err.to_string())?;
    let size = validate_layout(
        layout.version,
        &layout.identity,
        layout.spans.iter().enumerate(),
    )?;
    if map.version != 1 || map.blocks.len() != layout.spans.len() {
        return Err("layout map must describe every checkpoint block".into());
    }
    let strides = layout
        .spans
        .iter()
        .zip(&map.blocks)
        .map(|(span, rule)| {
            let Some(rule) = rule else {
                return Ok(None);
            };
            let width = span
                .dtype
                .tensor()
                .ok_or("layout conversion requires typed tensor blocks")?
                .element_width();
            if u64::try_from(rule.shape[0]).ok() != Some(span.token_count) {
                return Err("layout token axis differs from checkpoint span".into());
            }
            Ok(Some((rule, width, rule.strides(width, span.len)?)))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let input = open_regular(input).map_err(|err| err.to_string())?;
    if input.metadata().map_err(|err| err.to_string())?.len() != size {
        return Err("input length does not match checkpoint layout".into());
    }
    let mut input = BufReader::new(input);
    write_staged(output, false, |file| {
        let mut output = BufWriter::new(file);
        let mut source = Vec::new();
        let mut converted = Vec::new();
        for (span, mapping) in layout.spans.iter().zip(strides) {
            source.resize(span.len, 0);
            input
                .read_exact(&mut source)
                .map_err(|err| err.to_string())?;
            let bytes = if let Some((rule, width, strides)) = mapping
                && (rule.order != [0, 1, 2] || rule.big_endian)
            {
                converted.resize(span.len, 0);
                rule.convert(&source, &mut converted, normalize, width, strides);
                &converted
            } else {
                &source
            };
            output.write_all(bytes).map_err(|err| err.to_string())?;
        }
        if input.read(&mut [0]).map_err(|err| err.to_string())? != 0 {
            return Err("input grew during layout conversion".into());
        }
        output.flush().map_err(|err| err.to_string())
    })
}
