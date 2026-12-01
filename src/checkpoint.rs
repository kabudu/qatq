use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use qatq::{
    QatcDecodeLimits, TensorDType, decode_qatq_exact_bytes_container_with_limits,
    encode_qatq_exact_bytes_container, try_encode_qatq_exact_tensor_le,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_BLOCK: usize = 1024 * 1024;
const MAX_FORMAT: usize = 16 * 1024 * 1024;
const MAX_BLOCKS: usize = 65_536;
const MAX_SNAPSHOT: u64 = 64 * 1024 * 1024 * 1024;

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    model_sha256: String,
    runtime: String,
    position_semantics: String,
    kv_layout: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Dtype {
    Bytes,
    F16,
    Bf16,
    F32,
}

impl Dtype {
    fn tensor(self) -> Option<TensorDType> {
        match self {
            Self::Bytes => None,
            Self::F16 => Some(TensorDType::F16),
            Self::Bf16 => Some(TensorDType::BF16),
            Self::F32 => Some(TensorDType::F32),
        }
    }

    fn id(self) -> u8 {
        match self {
            Self::Bytes => 0,
            Self::F16 => 1,
            Self::Bf16 => 2,
            Self::F32 => 3,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    name: String,
    first_token: u64,
    token_count: u64,
    len: usize,
    dtype: Dtype,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    version: u32,
    identity: Identity,
    spans: Vec<Span>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    span: Span,
    digest: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    identity: Identity,
    blocks: Vec<Block>,
}

const HELP: &str = "\
qatq checkpoint pack <layout.json> <input> <store> <manifest.json>
qatq checkpoint missing <manifest.json> <manifest-sha256> <identity.json> <store>
qatq checkpoint pull <manifest.json> <manifest-sha256> <identity.json> <source-store> <store>
qatq checkpoint verify <manifest.json> <manifest-sha256> <identity.json> <store>
qatq checkpoint read <manifest.json> <manifest-sha256> <identity.json> <store> <block-index> <output>
qatq checkpoint recover <manifest.json> <manifest-sha256> <identity.json> <source-store> <store> <output>
qatq checkpoint restore <manifest.json> <manifest-sha256> <identity.json> <store> <output>";

pub(super) fn run(args: &[String]) -> Result<(), String> {
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["--help"] | ["-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["pack", layout, input, store, manifest] => {
            let digest = pack(
                Path::new(layout),
                Path::new(input),
                Path::new(store),
                Path::new(manifest),
            )?;
            println!("{digest}");
            Ok(())
        }
        ["missing", manifest, digest, identity, store] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            let mut out = io::stdout().lock();
            for block in manifest.unique_blocks() {
                if !have(Path::new(store), block)? {
                    writeln!(out, "{}", block.digest).map_err(|err| err.to_string())?;
                }
            }
            Ok(())
        }
        ["pull", manifest, digest, identity, source, store] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            let store = Path::new(store);
            ensure_store(store)?;
            let mut received = 0;
            let mut received_bytes = 0;
            for block in manifest.unique_blocks() {
                if !have(store, block)? {
                    let (_, length) = import_object(Path::new(source), store, block)?;
                    received += 1;
                    received_bytes += length;
                }
            }
            println!("received {received} blocks ({received_bytes} encoded bytes)");
            Ok(())
        }
        ["verify", manifest, digest, identity, store] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            for block in manifest.unique_blocks() {
                let encoded = read_object(Path::new(store), block)?;
                decode_object(&encoded, block)?;
            }
            println!("verified {} blocks", manifest.blocks.len());
            Ok(())
        }
        ["read", manifest, digest, identity, store, index, output] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            let index = index.parse::<usize>().map_err(|_| "invalid block index")?;
            let block = manifest
                .blocks
                .get(index)
                .ok_or("block index out of range")?;
            let encoded = read_object(Path::new(store), block)?;
            let raw = decode_object(&encoded, block)?;
            write_staged(Path::new(output), false, |file| {
                file.write_all(&raw).map_err(|err| err.to_string())
            })
        }
        ["recover", manifest, digest, identity, source, store, output] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            let store = Path::new(store);
            ensure_store(store)?;
            let mut received = 0;
            let mut bytes = 0;
            restore(&manifest, Path::new(output), |block| {
                if let Some(raw) = read_cached(store, block)? {
                    return Ok(raw);
                }
                let (raw, length) = import_object(Path::new(source), store, block)?;
                received += 1;
                bytes += length;
                Ok(raw)
            })?;
            println!("received {received} blocks ({bytes} encoded bytes)");
            Ok(())
        }
        ["restore", manifest, digest, identity, store, output] => {
            let manifest = load_manifest(manifest, digest, identity)?;
            restore(&manifest, Path::new(output), |block| {
                decode_object(&read_object(Path::new(store), block)?, block)
            })
        }
        _ => Err(HELP.to_string()),
    }
}

impl Manifest {
    fn unique_blocks(&self) -> impl Iterator<Item = &Block> {
        let mut seen = HashSet::new();
        self.blocks
            .iter()
            .filter(move |block| seen.insert(&block.digest))
    }
}

fn digest(data: &[u8]) -> String {
    hex_digest(&Sha256::digest(data))
}

fn block_digest(dtype: Dtype, raw: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"QATQ checkpoint block v1\0");
    hash.update([dtype.id()]);
    hash.update(raw);
    hex_digest(&hash.finalize())
}

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_layout<'a>(
    version: u32,
    identity: &Identity,
    spans: impl Iterator<Item = (usize, &'a Span)>,
) -> Result<u64, String> {
    if version != 1
        || !is_digest(&identity.model_sha256)
        || [
            &identity.runtime,
            &identity.position_semantics,
            &identity.kv_layout,
        ]
        .iter()
        .any(|s| s.is_empty() || s.len() > 256 || s.chars().any(char::is_control))
    {
        return Err("invalid checkpoint version or identity".into());
    }
    let mut end_by_tensor = HashMap::new();
    let mut total = 0;
    for (index, span) in spans {
        let width = span.dtype.tensor().map_or(1, TensorDType::element_width);
        let end = span.first_token.checked_add(span.token_count);
        if index >= MAX_BLOCKS
            || span.len == 0
            || span.len > MAX_BLOCK
            || !span.len.is_multiple_of(width)
            || span.name.is_empty()
            || span.name.len() > 128
            || !span
                .name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
            || span.token_count == 0
            || end.is_none()
        {
            return Err(format!("invalid checkpoint span {index}"));
        }
        let end = end.expect("span end is validated");
        if end_by_tensor
            .insert(&span.name, (end, span.dtype))
            .is_some_and(|(previous, dtype)| previous > span.first_token || dtype != span.dtype)
        {
            return Err(format!(
                "out-of-order or overlapping spans for {}",
                span.name
            ));
        }
        total += span.len as u64;
    }
    if total == 0 || total > MAX_SNAPSHOT {
        return Err("checkpoint size exceeds limit or is empty".into());
    }
    Ok(total)
}

fn load_manifest(path: &str, expected: &str, identity_path: &str) -> Result<Manifest, String> {
    let bytes = read_bounded(Path::new(path), MAX_FORMAT)?;
    if !is_digest(expected) || digest(&bytes) != expected {
        return Err("manifest SHA-256 mismatch".into());
    }
    let manifest: Manifest =
        serde_json::from_slice(&bytes).map_err(|err| format!("manifest: {err}"))?;
    let identity: Identity = read_json(Path::new(identity_path), 4096)?;
    if manifest.identity != identity {
        return Err("checkpoint identity mismatch".into());
    }
    validate_layout(
        manifest.version,
        &identity,
        manifest.blocks.iter().map(|block| &block.span).enumerate(),
    )?;
    let mut seen = HashMap::new();
    for block in &manifest.blocks {
        let attributes = (block.span.len, block.span.dtype);
        if !is_digest(&block.digest)
            || seen
                .insert(&block.digest, attributes)
                .is_some_and(|old| old != attributes)
        {
            return Err("invalid or inconsistent block digest".into());
        }
    }
    Ok(manifest)
}

fn ensure_store(path: &Path) -> Result<(), String> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(path)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    if !fs::symlink_metadata(path)
        .map_err(|err| err.to_string())?
        .is_dir()
    {
        return Err(format!("{} must be a directory", path.display()));
    }
    Ok(())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path, max: usize) -> Result<T, String> {
    serde_json::from_slice(&read_bounded(path, max)?)
        .map_err(|err| format!("{}: {err}", path.display()))
}

fn open_regular(path: &Path) -> io::Result<File> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected regular file",
        ));
    }
    File::open(path)
}

fn read_file(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    open_regular(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds size limit",
        ));
    }
    Ok(bytes)
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    read_file(path, limit).map_err(|err| format!("{}: {err}", path.display()))
}

fn read_object(store: &Path, block: &Block) -> Result<Vec<u8>, String> {
    read_bounded(&store.join(&block.digest), block.span.len + 1)
}

fn have(store: &Path, block: &Block) -> Result<bool, String> {
    Ok(read_cached(store, block)?.is_some())
}

fn read_cached(store: &Path, block: &Block) -> Result<Option<Vec<u8>>, String> {
    let path = store.join(&block.digest);
    match read_file(&path, block.span.len + 1) {
        Ok(bytes) => Ok(decode_object(&bytes, block).ok()),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
            ) =>
        {
            Ok(None)
        }
        Err(err) => Err(format!("{}: {err}", path.display())),
    }
}

fn import_object(source: &Path, store: &Path, block: &Block) -> Result<(Vec<u8>, u64), String> {
    let encoded = read_object(source, block)?;
    let raw = decode_object(&encoded, block)?;
    write_staged(&store.join(&block.digest), true, |file| {
        file.write_all(&encoded).map_err(|err| err.to_string())
    })?;
    Ok((raw, encoded.len() as u64))
}

fn restore(
    manifest: &Manifest,
    output: &Path,
    mut read: impl FnMut(&Block) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    write_staged(output, false, |file| {
        let mut file = io::BufWriter::with_capacity(128 * 1024, file);
        for block in &manifest.blocks {
            file.write_all(&read(block)?)
                .map_err(|err| err.to_string())?;
        }
        file.flush().map_err(|err| err.to_string())
    })
}

fn encode_object(raw: &[u8], dtype: Dtype) -> Result<Vec<u8>, String> {
    let mut object = match dtype.tensor() {
        Some(tensor) => {
            try_encode_qatq_exact_tensor_le(raw, tensor).map_err(|err| err.to_string())?
        }
        None => {
            encode_qatq_exact_bytes_container(raw, MAX_BLOCK / 4).map_err(|err| err.to_string())?
        }
    };
    if object.len() >= raw.len() {
        let mut stored = Vec::with_capacity(raw.len() + 1);
        stored.push(0);
        stored.extend_from_slice(raw);
        return Ok(stored);
    }
    object.insert(0, 1);
    Ok(object)
}

fn decode_object(object: &[u8], block: &Block) -> Result<Vec<u8>, String> {
    let invalid = || format!("invalid object {}", block.digest);
    let raw = match object.split_first() {
        Some((&0, raw)) => raw.to_vec(),
        Some((&1, encoded)) => match block.span.dtype.tensor() {
            Some(dtype) => {
                qatq::decode_qatq_exact_tensor_le_sized(encoded, dtype, block.span.len)
                    .map_err(|err| format!("{}: {err}", block.digest))?
                    .bytes_le
            }
            None => decode_qatq_exact_bytes_container_with_limits(
                encoded,
                block.span.len,
                QatcDecodeLimits {
                    max_total_values: MAX_BLOCK / 4,
                    max_chunks: 1,
                    max_encoded_bytes: MAX_BLOCK,
                    max_chunk_bytes: MAX_BLOCK,
                },
                MAX_BLOCK / 4,
            )
            .map_err(|err| format!("{}: {err}", block.digest))?,
        },
        _ => return Err(invalid()),
    };
    if raw.len() != block.span.len || block_digest(block.span.dtype, &raw) != block.digest {
        return Err(invalid());
    }
    Ok(raw)
}

fn pack(layout: &Path, input: &Path, store: &Path, output: &Path) -> Result<String, String> {
    let layout: Layout = read_json(layout, MAX_FORMAT)?;
    let expected_len = validate_layout(
        layout.version,
        &layout.identity,
        layout.spans.iter().enumerate(),
    )?;
    let input = open_regular(input).map_err(|err| format!("{}: {err}", input.display()))?;
    if input.metadata().map_err(|err| err.to_string())?.len() != expected_len {
        return Err("input length does not match checkpoint layout".into());
    }
    ensure_store(store)?;
    let mut input = io::BufReader::new(input);
    let mut blocks = Vec::with_capacity(layout.spans.len());
    let mut raw = Vec::new();
    for span in layout.spans {
        raw.resize(span.len, 0);
        input
            .read_exact(&mut raw)
            .map_err(|err| format!("read checkpoint: {err}"))?;
        let block = Block {
            digest: block_digest(span.dtype, &raw),
            span,
        };
        if !have(store, &block)? {
            let encoded = encode_object(&raw, block.span.dtype)?;
            write_staged(&store.join(&block.digest), true, |file| {
                file.write_all(&encoded).map_err(|err| err.to_string())
            })?;
        }
        blocks.push(block);
    }
    if input.read(&mut [0]).map_err(|err| err.to_string())? != 0 {
        return Err("input grew while packing".into());
    }
    let manifest = Manifest {
        version: layout.version,
        identity: layout.identity,
        blocks,
    };
    let bytes = serde_json::to_vec(&manifest).map_err(|err| err.to_string())?;
    if bytes.len() > MAX_FORMAT {
        return Err("manifest exceeds size limit".into());
    }
    write_staged(output, false, |file| {
        file.write_all(&bytes).map_err(|err| err.to_string())
    })?;
    Ok(digest(&bytes))
}

fn write_staged(
    path: &Path,
    replace: bool,
    write: impl FnOnce(&mut File) -> Result<(), String>,
) -> Result<(), String> {
    let temp: PathBuf = super::temp_output_path(path);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&temp)
        .map_err(|err| format!("{}: {err}", temp.display()))?;
    let result = write(&mut file);
    drop(file);
    let result = result.and_then(|()| {
        if replace {
            fs::rename(&temp, path)
        } else {
            fs::hard_link(&temp, path)
        }
        .map_err(|err| format!("publish {}: {err}", path.display()))
    });
    let _ = fs::remove_file(&temp);
    result
}
