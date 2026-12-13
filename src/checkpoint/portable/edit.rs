//! Compose pinned standalone bundles by copying complete records verbatim.
use super::*;

/// Half-open range in 16-bit values, indexed from the start of a source.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub source: usize,
    pub first: usize,
    pub end: usize,
}

#[derive(Default, serde::Serialize)]
pub struct Work {
    pub decoded_bytes: usize,
    pub copied_raw_bytes: usize,
    pub reencoded_bytes: usize,
}

// Group adjacent clipped slices. Buffer at most two maximum chunks and
// wait for a full cut window unless an opaque record or EOF intervenes.
fn flush(
    pending: &mut Vec<u8>,
    finish: bool,
    ty: TensorDType,
    output: &mut Builder,
    work: &mut Work,
) -> Result<(), String> {
    let mut rest = pending.as_slice();
    while !rest.is_empty() && (finish || rest.len() >= MAX_CHUNK) {
        let (bytes, tail) = rest.split_at(cut(rest));
        let id = key(ty, bytes);
        if output.seen.contains(&id) {
            output.push(id, bytes.len(), &[])?;
        } else {
            work.reencoded_bytes += bytes.len();
            output.push(id, bytes.len(), &native::encode_block(bytes, ty)?)?;
        }
        rest = tail;
    }
    let consumed = pending.len() - rest.len();
    if consumed != 0 {
        pending.drain(..consumed);
    }
    Ok(())
}

/// Apply an explicit destination layout to ordered source ranges. A split uses
/// one call per output. Unmodified records retain the trust of the source pin.
pub fn compose(
    json: &[u8],
    inputs: &[Bundle<'_>],
    parts: &[Part],
) -> Result<(Vec<u8>, Work), String> {
    let (map, ty, len) = layout(json)?;
    if inputs.len() > 16 || parts.len() > MAX_BLOCKS {
        return Err("too many sources or ranges".into());
    }
    let mut offsets = Vec::new();
    for source in inputs {
        compatible(&map, ty, Some(source))?;
        let mut end = 0;
        offsets.push(
            source
                .chunks
                .iter()
                .map(|c| {
                    end += c.len;
                    end
                })
                .collect::<Vec<_>>(),
        );
    }
    let mut remaining = len;
    let mut output = Builder::new(json);
    let mut work = Work::default();
    let mut pending = Vec::new();
    let mut last = None;
    let mut raw = Vec::new();
    for part in parts {
        let source = inputs.get(part.source).ok_or("invalid source")?;
        if part.first >= part.end || part.end > source.len / 2 {
            return Err("invalid range".into());
        }
        let (mut first, end) = (part.first * 2, part.end * 2);
        remaining = remaining
            .checked_sub(end - first)
            .ok_or("excess edit length")?;
        let ends = &offsets[part.source];
        let mut i = ends.partition_point(|&x| x <= first);
        while first < end {
            let c = source.chunks[i];
            let start = ends[i] - c.len;
            let stop = end.min(ends[i]);
            if first == start && stop == ends[i] {
                flush(&mut pending, true, ty, &mut output, &mut work)?;
                output.push(c.key, c.len, c.body)?;
                work.copied_raw_bytes += c.len;
            } else {
                if last != Some(c.key) {
                    work.decoded_bytes += c.len;
                    if work.decoded_bytes > MAX_RAW * 2 {
                        return Err("edit decode budget exceeded".into());
                    }
                    raw = c.decode(ty)?;
                    last = Some(c.key);
                }
                pending.extend_from_slice(&raw[first - start..stop - start]);
                flush(&mut pending, false, ty, &mut output, &mut work)?;
            }
            first = stop;
            i += 1;
        }
    }
    if remaining != 0 {
        return Err("short edit".into());
    }
    flush(&mut pending, true, ty, &mut output, &mut work)?;
    Ok((output.finish(), work))
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let [map, recipe, out, sources @ ..] = args else {
        return Err(HELP.into());
    };
    if sources.is_empty() || sources.len() > 32 || sources.len() % 2 != 0 {
        return Err(HELP.into());
    }
    let parts: Vec<Part> = super::super::read_json(Path::new(recipe), MAX_FORMAT)?;
    let mut files = Vec::new();
    let mut budget = MAX_FILE * 2;
    for pair in sources.chunks_exact(2) {
        let bytes = read_bounded(Path::new(pair[0]), budget.min(MAX_FILE))
            .map_err(|e| format!("edit input ({} bytes remaining): {e}", budget.min(MAX_FILE)))?;
        budget -= bytes.len();
        files.push(bytes);
    }
    let inputs = files
        .iter()
        .zip(sources.chunks_exact(2))
        .map(|(bytes, pair)| Bundle::open(bytes, pair[1], None))
        .collect::<Result<Vec<_>, _>>()?;
    let (packed, work) = compose(&read_bounded(Path::new(map), MAX_FORMAT)?, &inputs, &parts)?;
    publish(out, &packed)?;
    println!(
        "{}",
        serde_json::json!({"sha256":digest(&packed),"work":work})
    );
    Ok(())
}
