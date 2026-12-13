//! Compare incremental bytes against a single authenticated v1 object set.
//! Stage only the winning representation. No network or placement policy.
use super::*;
use crate::checkpoint::{self as cp, Block, Identity, Manifest, Span};

const SELECTED: &[u8; 8] = b"QATQPS01";

fn validate(m: &Manifest, dtype: Dtype) -> Result<usize, String> {
    if !matches!(dtype, Dtype::F16 | Dtype::Bf16) || m.blocks.iter().any(|b| b.span.dtype != dtype)
    {
        return Err("expected matching f16 or bf16 spans".into());
    }
    let total = cp::validate_layout(1, &m.identity, m.blocks.iter().map(|b| &b.span).enumerate())?;
    if total > MAX_RAW as u64 {
        return Err("selection exceeds 64 MiB".into());
    }
    Ok(total as usize)
}

struct Base {
    layout: Layout,
    ids: Vec<String>,
    raw: Vec<u8>,
    pin: String,
}

impl Base {
    fn load(
        store: &Path,
        identity: &Identity,
        dtype: Dtype,
        path: &str,
        pin: &str,
    ) -> Result<Self, String> {
        let m = cp::read_manifest(Path::new(path), pin, identity)?;
        if m.version != 1 {
            return Err("selection requires a standalone v1 base".into());
        }
        let mut raw = Vec::with_capacity(validate(&m, dtype)?);
        let mut offsets = HashMap::new();
        for b in &m.blocks {
            if let Some(&start) = offsets.get(&b.digest) {
                raw.extend_from_within(start..start + b.span.len)
            } else {
                offsets.insert(&b.digest, raw.len());
                raw.extend(cp::read_resolved(store, b)?);
            }
        }
        Ok(Self {
            ids: m.blocks.iter().map(|b| b.digest.clone()).collect(),
            layout: Layout {
                version: 1,
                identity: m.identity,
                spans: m.blocks.into_iter().map(|b| b.span).collect(),
            },
            raw,
            pin: pin.to_owned(),
        })
    }

    // Use the verified raw bytes directly, without storing or re-encoding a
    // second base. This view never escapes into the public editing API.
    fn view(&self) -> Result<Bundle<'_>, String> {
        let dtype = self.layout.spans[0]
            .dtype
            .tensor()
            .ok_or("invalid base dtype")?;
        let mut chunks = Vec::new();
        let mut known = HashMap::new();
        let mut rest = self.raw.as_slice();
        while !rest.is_empty() {
            let (body, tail) = rest.split_at(cut(rest));
            let chunk = Chunk {
                key: key(dtype, body),
                len: body.len(),
                body,
                is_raw: true,
            };
            chunks.push(chunk);
            known.insert(chunk.key, chunk);
            rest = tail;
        }
        Ok(Bundle {
            map: self.layout.clone(),
            layout_bytes: &[],
            dtype,
            len: self.raw.len(),
            chunks,
            known,
            dependent: false,
            pin: self.pin.clone(),
        })
    }
}

fn spans<'a>(layout: &'a Layout, mut raw: &'a [u8]) -> impl Iterator<Item = (&'a Span, &'a [u8])> {
    layout.spans.iter().map(move |s| {
        let (body, tail) = raw.split_at(s.len);
        raw = tail;
        (s, body)
    })
}

struct Conventional {
    manifest: Vec<u8>,
    objects: Vec<(String, Vec<u8>)>,
    bytes: usize,
}

// Match pack-delta's decisions. Charge for every object outside the declared
// base even if an unrelated sender-side cache already contains it.
fn conventional(map: &Layout, raw: &[u8], base: Option<&Base>) -> Result<Conventional, String> {
    let mut prior = HashMap::new();
    let mut known = HashMap::new();
    if let Some(b) = base {
        for ((span, data), id) in spans(&b.layout, &b.raw).zip(b.ids.iter().cloned()) {
            known.insert(id.clone(), None::<String>);
            prior.insert(span, (id, data));
        }
    }
    let mut objects = Vec::new();
    let mut blocks = Vec::new();
    for (span, data) in spans(map, raw) {
        let id = match prior.get(span) {
            Some((id, old)) if *old == data => id.clone(),
            _ => cp::block_digest(span.dtype, data),
        };
        let mut block = Block {
            digest: id.clone(),
            span: span.clone(),
            base: None,
        };
        if let Some(previous) = known.get(&id) {
            block.base = previous.clone()
        } else {
            let mut name = id.clone();
            let mut body = cp::encode_object(data, span.dtype)?;
            if let Some((parent, bytes)) = prior.get(span)
                && body.len() > cp::DELTA_MANIFEST_OVERHEAD
            {
                let delta = cp::encode_delta(bytes.to_vec(), data)?;
                if delta.len() + cp::DELTA_MANIFEST_OVERHEAD < body.len() {
                    block.base = Some(parent.clone());
                    name = block.delta_name(&Block {
                        digest: parent.clone(),
                        span: span.clone(),
                        base: None,
                    });
                    body = delta;
                }
            }
            known.insert(id, block.base.clone());
            objects.push((name, body));
        }
        blocks.push(block);
    }
    let version = if blocks.iter().any(|b| b.base.is_some()) {
        2
    } else {
        1
    };
    let manifest = serde_json::to_vec(&Manifest {
        version,
        identity: map.identity.clone(),
        blocks,
    })
    .map_err(|e| e.to_string())?;

    let bytes = manifest.len() + objects.iter().map(|(_, body)| body.len()).sum::<usize>();
    Ok(Conventional {
        manifest,
        objects,
        bytes,
    })
}

// Resolve existing ancestors before creating any directories. Reject ".."
// below a missing component because its meaning could change on creation.
fn destination(path: &Path) -> Result<std::path::PathBuf, String> {
    let mut missing = Vec::new();
    let mut next = path;
    loop {
        let current = if next.as_os_str().is_empty() {
            Path::new(".")
        } else {
            next
        };
        match current.canonicalize() {
            Ok(mut absolute) => {
                for part in missing.into_iter().rev() {
                    absolute.push(part)
                }
                return Ok(absolute);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                missing.push(next.file_name().ok_or("invalid destination path")?);
                next = next.parent().ok_or("missing destination parent")?;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

fn select(
    json: &[u8],
    raw: &[u8],
    store: &Path,
    out: &str,
    source: Option<(&str, &str)>,
) -> Result<(), String> {
    let (map, _, len) = layout(json)?;
    if len != raw.len() {
        return Err("input length differs from layout".into());
    }
    let output = Path::new(out);
    match output.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        _ => return Err("output already exists or inaccessible".into()),
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let store_path = destination(store)?;
    let output_path = parent
        .canonicalize()
        .map_err(|e| e.to_string())?
        .join(output.file_name().ok_or("invalid output")?);
    if output_path.starts_with(&store_path) || store_path.starts_with(&output_path) {
        return Err("selection output must be outside the object store".into());
    }
    if source.is_some() && !store.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return Err("expected a real base object directory".into());
    }
    let base = source
        .map(|(path, pin)| Base::load(store, &map.identity, map.spans[0].dtype, path, pin))
        .transpose()?;
    let ordinary = conventional(&map, raw, base.as_ref())?;
    let fits = ordinary.manifest.len() <= MAX_FORMAT;
    // A prefix-preserving append already deduplicates the complete base.
    // Avoid chunking either stream again on this common fast path.
    let candidate = if let Some(b) = &base
        && (!fits
            || !(raw.len() > b.raw.len()
                && map.spans.starts_with(&b.layout.spans)
                && raw.starts_with(&b.raw)))
    {
        let canonical = serde_json::to_vec(&map).map_err(|e| e.to_string())?;
        if fits && (canonical.len() > MAX_FORMAT || ordinary.bytes <= canonical.len() + 56) {
            None
        } else {
            let mut data = if raw == b.raw {
                let mut file = Builder::new(&canonical).finish();
                file.extend(b.pin.as_bytes());
                file
            } else {
                pack(&canonical, raw, Some(&b.view()?))?
            };
            data[..8].copy_from_slice(SELECTED);
            Some(data)
        }
    } else {
        None
    };
    let portable_bytes = candidate.as_ref().map(Vec::len);
    let (format, bytes, artifact) = if let Some(data) = candidate
        && (!fits || data.len() < ordinary.bytes)
    {
        ("portable", data.len(), data)
    } else {
        if !fits {
            return Err("manifest exceeds size limit".into());
        }
        cp::ensure_store(store)?;
        for (name, data) in ordinary.objects {
            let path = store.join(name);

            // A concurrent writer can win only with the same object. Never
            // replace a symlink, unrelated file or different encoding.
            if let Err(error) = cp::write_staged(&path, false, |f| {
                f.write_all(&data).map_err(|e| e.to_string())
            }) && !read_bounded(&path, data.len()).is_ok_and(|existing| existing == data)
            {
                return Err(error);
            }
        }
        ("manifest", ordinary.bytes, ordinary.manifest)
    };
    publish(out, &artifact)?;
    println!(
        "{}",
        serde_json::json!({"format":format,"sha256":digest(&artifact),"new_bytes":bytes,"manifest_and_objects_bytes":ordinary.bytes,"portable_bytes":portable_bytes})
    );
    Ok(())
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let (args, base) = match args {
        [rest @ .., "--base", path, sha] if rest.len() >= 5 => (rest, Some((*path, *sha))),
        _ => (args, None),
    };
    match args {
        ["select", map, raw, store, out] => select(
            &read_bounded(Path::new(map), MAX_FORMAT)?,
            &read_bounded(Path::new(raw), MAX_RAW)?,
            Path::new(store),
            out,
            base,
        ),
        ["resolve", path, pin, id, store, out] => {
            use std::io::Read;
            let store = Path::new(store);
            let identity: Identity = cp::read_json(Path::new(id), 4096)?;
            let mut input = cp::open_regular(Path::new(path)).map_err(|e| e.to_string())?;
            let mut magic = [0; 8];
            input.read_exact(&mut magic).map_err(|e| e.to_string())?;
            let mut file = magic.to_vec();
            let limit = if &magic == SELECTED {
                MAX_FILE
            } else {
                MAX_FORMAT
            };
            input
                .take((limit - 7) as u64)
                .read_to_end(&mut file)
                .map_err(|e| e.to_string())?;
            if file.len() > limit {
                return Err("selected artifact exceeds size limit".into());
            }
            if &magic != SELECTED {
                let m = cp::parse_manifest(&file, pin, &identity)?;
                let dtype = m.blocks[0].span.dtype;
                validate(&m, dtype)?;
                if let Some((path, sha)) = base {
                    let b = cp::read_manifest(Path::new(path), sha, &identity)?;
                    validate(&b, dtype)?;
                    if b.version != 1 {
                        return Err("expected v1 base".into());
                    }
                }
                return cp::restore(&m, Path::new(out), |b| cp::read_resolved(store, b));
            }
            let h = header(&file, pin, SELECTED)?;
            let (map, _, len) = layout(h.0)?;
            if map.identity != identity {
                return Err("checkpoint identity mismatch".into());
            }
            let (path, sha) = base.ok_or("selected portable file requires --base v1 manifest")?;
            let base = Base::load(store, &identity, map.spans[0].dtype, path, sha)?;
            if h.1 == 0 {
                if h.2 != sha.as_bytes() || len != base.raw.len() {
                    return Err("whole-base commitment mismatch".into());
                }
                return publish(out, &base.raw);
            }
            let view = base.view()?;
            publish(out, &Bundle::from_header(h, pin, Some(&view))?.restore()?)
        }
        _ => Err(HELP.into()),
    }
}
