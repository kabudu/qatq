//! Exact checkpoint transfer planning and CLI support.

mod adaptive;
pub mod archive;
mod layout;
pub mod native;
mod parallel;
pub mod portable;

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use crate::{
    QatcDecodeLimits, TensorDType, decode_qatq_exact_bytes_container_with_limits,
    encode_qatq_exact_bytes_container, try_encode_qatq_exact_tensor_le,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_BLOCK: usize = 1024 * 1024;
const MAX_FORMAT: usize = 16 * 1024 * 1024;
const MAX_BLOCKS: usize = 65_536;
const DELTA_MANIFEST_OVERHEAD: usize = 74; // ,"base":"<64 hex digits>"
const MAX_SNAPSHOT: u64 = 64 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    name: String,
    first_token: u64,
    token_count: u64,
    len: usize,
    dtype: Dtype,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    version: u32,
    identity: Identity,
    spans: Vec<Span>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    span: Span,
    digest: String,
    #[serde(
        default,
        deserialize_with = "deserialize_base",
        skip_serializing_if = "Option::is_none"
    )]
    base: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    identity: Identity,
    blocks: Vec<Block>,
}

fn deserialize_base<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

const HELP: &str = "\
qatq checkpoint portable --help
qatq checkpoint archive --help
qatq checkpoint layout <normalize|denormalize> <layout.json> <map.json> <input> <output>
qatq checkpoint native encode <f16|bf16> <input> <output> [--sub-blocks|--indexed-sub-blocks|--dense-indexed-sub-blocks]
qatq checkpoint native decode <input> <output> [--jobs <1-16>]
qatq checkpoint native range <input> <root-sha256> <first-value> <end-value> <output>
qatq checkpoint native export <input> <root-sha256> <first-value> <end-value> <output>
qatq checkpoint pack <layout.json> <input> <store> <manifest.json> [--jobs <1-16>]
qatq checkpoint pack-delta <layout.json> <input> <store> <manifest.json> <base-manifest.json> <base-sha256>
qatq checkpoint plan-adaptive <manifest> <sha> <identity> <source-store> <receiver-store> <new-store> <output-manifest> <request-cost-bytes> <delta-cost-bytes> [<v1-base-manifest> <sha> ...]
qatq checkpoint plan <manifest.json> <manifest-sha256> <identity.json> <source-store> <store>
qatq checkpoint missing <manifest.json> <manifest-sha256> <identity.json> <store>
qatq checkpoint pull <manifest.json> <manifest-sha256> <identity.json> <source-store> <store>
qatq checkpoint verify <manifest.json> <manifest-sha256> <identity.json> <store>
qatq checkpoint read <manifest.json> <manifest-sha256> <identity.json> <store> <block-index> <output>
qatq checkpoint recover <manifest.json> <manifest-sha256> <identity.json> <source-store> <store> <output>
qatq checkpoint restore <manifest.json> <manifest-sha256> <identity.json> <store> <output> [--jobs <1-16>]";

#[doc(hidden)]
pub fn run_cli(args: &[String]) -> Result<(), String> {
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (args, jobs) = match args.as_slice() {
        ["pack", _, _, _, _, "--jobs", jobs] | ["restore", _, _, _, _, _, "--jobs", jobs] => {
            let jobs = jobs
                .parse::<usize>()
                .ok()
                .filter(|jobs| (1..=parallel::MAX_JOBS).contains(jobs))
                .ok_or("checkpoint --jobs must be between 1 and 16")?;
            (&args[..args.len() - 2], jobs)
        }
        _ => (args.as_slice(), 1),
    };
    match args {
        [] | ["--help"] | ["-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["portable", rest @ ..] => portable::run(rest),
        ["archive", rest @ ..] => archive::run(rest),
        ["native", rest @ ..] => native::run(rest),
        ["plan-adaptive", rest @ ..] => adaptive::run(rest),
        [
            "layout",
            direction @ ("normalize" | "denormalize"),
            layout_path,
            map,
            input,
            output,
        ] => layout::convert(
            Path::new(layout_path),
            Path::new(map),
            Path::new(input),
            Path::new(output),
            *direction == "normalize",
        ),
        ["pack", layout, input, store, manifest] => {
            let digest = pack(
                Path::new(layout),
                Path::new(input),
                Path::new(store),
                Path::new(manifest),
                None,
                jobs,
            )?;
            println!("{digest}");
            Ok(())
        }
        [
            "pack-delta",
            layout,
            input,
            store,
            manifest,
            base,
            base_digest,
        ] => {
            let digest = pack(
                Path::new(layout),
                Path::new(input),
                Path::new(store),
                Path::new(manifest),
                Some((Path::new(base), base_digest)),
                1,
            )?;
            println!("{digest}");
            Ok(())
        }
        ["plan", manifest, digest, identity, source, store] => {
            let plan = plan_transfer(
                Path::new(manifest),
                digest,
                Path::new(identity),
                Path::new(source),
                Path::new(store),
            )
            .map_err(|err| err.to_string())?;
            serde_json::to_writer(io::stdout().lock(), &plan).map_err(|err| err.to_string())?;
            println!();
            Ok(())
        }
        ["missing", manifest, digest, identity, store] => {
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
            let mut out = io::stdout().lock();
            let mut seen = HashSet::new();
            for block in manifest.unique_blocks() {
                for name in missing_objects(Path::new(store), block)? {
                    if seen.insert(name.clone()) {
                        writeln!(out, "{name}").map_err(|err| err.to_string())?;
                    }
                }
            }
            Ok(())
        }
        ["pull", manifest, digest, identity, source, store] => {
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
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
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
            for block in manifest.unique_blocks() {
                read_resolved(Path::new(store), block)?;
            }
            println!("verified {} blocks", manifest.blocks.len());
            Ok(())
        }
        ["read", manifest, digest, identity, store, index, output] => {
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
            let index = index.parse::<usize>().map_err(|_| "invalid block index")?;
            let block = manifest
                .blocks
                .get(index)
                .ok_or("block index out of range")?;
            let raw = read_resolved(Path::new(store), block)?;
            write_staged(Path::new(output), false, |file| {
                file.write_all(&raw).map_err(|err| err.to_string())
            })
        }
        ["recover", manifest, digest, identity, source, store, output] => {
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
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
            let manifest = load_manifest(Path::new(manifest), digest, Path::new(identity))?;
            let store = Path::new(store);
            let output = Path::new(output);
            if jobs > 1 && manifest.blocks.len() > 1 {
                parallel::restore(&manifest, store, output, jobs)
            } else {
                restore(&manifest, output, |block| read_resolved(store, block))
            }
        }
        _ => Err(HELP.to_string()),
    }
}

/// A sender object required by the receiver, in transfer order.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct TransferObject {
    /// A validated filename relative to the sender store.
    pub name: String,
    /// Size of the encoded object, including any format header.
    pub encoded_bytes: u64,
}

/// An advisory plan for a snapshot of the sender and receiver stores.
///
/// The caller supplies transport and should replan after an interruption.
/// QATQ verifies objects again when importing and restoring them.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct TransferPlan {
    /// Number of distinct target blocks already verified at the receiver.
    pub reusable_blocks: usize,
    /// Deduplicated missing objects, with each missing base preceding its delta.
    pub objects: Vec<TransferObject>,
    /// Sum of the encoded object lengths, excluding the manifest and transport framing.
    pub encoded_bytes: u64,
}

/// The manifest, identity or one of the stores could not be verified.
#[derive(Debug)]
pub struct PlanError(String);

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PlanError {}

/// Verify a manifest and plan the objects a receiver still needs.
///
/// Supply the expected manifest SHA-256 and identity from a trusted source.
/// Both stores must be operator-controlled. A missing receiver directory is
/// treated as empty. This function performs bounded reads and writes nothing.
///
/// # Errors
///
/// Returns an error for incompatible identity, invalid metadata, unreadable
/// stores or missing or corrupt required objects at the sender.
pub fn plan_transfer(
    manifest: &Path,
    expected_sha256: &str,
    identity: &Path,
    source: &Path,
    receiver: &Path,
) -> Result<TransferPlan, PlanError> {
    let manifest = load_manifest(manifest, expected_sha256, identity).map_err(PlanError)?;
    let mut plan = TransferPlan {
        reusable_blocks: 0,
        objects: Vec::new(),
        encoded_bytes: 0,
    };
    let mut seen = HashSet::new();
    for block in manifest.unique_blocks() {
        if have(receiver, block).map_err(PlanError)? {
            plan.reusable_blocks += 1;
            continue;
        }
        visit_transfer_objects(source, receiver, block, |name, bytes| {
            if seen.insert(name.to_owned()) {
                let encoded_bytes = bytes.len() as u64;
                plan.encoded_bytes += encoded_bytes;
                plan.objects.push(TransferObject {
                    name: name.to_owned(),
                    encoded_bytes,
                });
            }
            Ok(())
        })
        .map_err(PlanError)?;
    }
    Ok(plan)
}

impl Block {
    fn base_block(&self) -> Option<Self> {
        Some(Self {
            span: self.span.clone(),
            digest: self.base.clone()?,
            base: None,
        })
    }

    fn delta_name(&self, base: &Self) -> String {
        format!("{}.{}.delta", self.digest, base.digest)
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
    hex_digest(&block_sha256(dtype, raw))
}

fn block_sha256(dtype: Dtype, raw: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"QATQ checkpoint block v1\0");
    hash.update([dtype.id()]);
    hash.update(raw);
    hash.finalize().into()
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

fn load_manifest(path: &Path, expected: &str, identity_path: &Path) -> Result<Manifest, String> {
    let identity: Identity = read_json(identity_path, 4096)?;
    read_manifest(path, expected, &identity)
}

fn read_manifest(path: &Path, expected: &str, identity: &Identity) -> Result<Manifest, String> {
    let bytes = read_bounded(path, MAX_FORMAT)?;
    parse_manifest(&bytes, expected, identity)
}

fn parse_manifest(bytes: &[u8], expected: &str, identity: &Identity) -> Result<Manifest, String> {
    if bytes.len() > MAX_FORMAT || !is_digest(expected) || digest(bytes) != expected {
        return Err("manifest SHA-256 mismatch".into());
    }
    let manifest: Manifest =
        serde_json::from_slice(bytes).map_err(|err| format!("manifest: {err}"))?;
    if &manifest.identity != identity {
        return Err("checkpoint identity mismatch".into());
    }
    if !matches!(manifest.version, 1 | 2) {
        return Err("invalid checkpoint version or identity".into());
    }
    validate_layout(
        1,
        identity,
        manifest.blocks.iter().map(|block| &block.span).enumerate(),
    )?;
    let mut seen = HashMap::new();
    let mut bases = HashMap::new();
    for block in &manifest.blocks {
        let attributes = (block.span.len, block.span.dtype);
        if !is_digest(&block.digest)
            || seen
                .insert(&block.digest, (attributes, &block.base))
                .is_some_and(|old| old != (attributes, &block.base))
        {
            return Err("invalid or inconsistent block digest".into());
        }
        if let Some(base) = &block.base
            && (manifest.version != 2
                || !is_digest(base)
                || base == &block.digest
                || bases
                    .insert(base, attributes)
                    .is_some_and(|old| old != attributes))
        {
            return Err("invalid or inconsistent checkpoint delta base".into());
        }
    }
    if bases.into_iter().any(|(base, attributes)| {
        seen.get(base)
            .is_some_and(|(other, _)| *other != attributes)
    }) {
        return Err("inconsistent checkpoint base attributes".into());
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
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Inspect the opened object without following its final symlink or
        // blocking on a named pipe that replaces it.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected regular file",
        ));
    }
    let file = options.open(path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(libc::ELOOP) {
            return io::Error::new(io::ErrorKind::InvalidInput, "expected regular file");
        }
        err
    })?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected regular file",
        ));
    }
    Ok(file)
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

fn read_independent(store: &Path, block: &Block) -> Result<Option<Vec<u8>>, String> {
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

fn read_resolved(store: &Path, block: &Block) -> Result<Vec<u8>, String> {
    if block.base.is_none() {
        return decode_object(&read_object(store, block)?, block);
    }
    read_cached(store, block)?
        .ok_or_else(|| format!("missing or invalid checkpoint object {}", block.digest))
}

fn read_cached(store: &Path, block: &Block) -> Result<Option<Vec<u8>>, String> {
    if let Some(raw) = read_independent(store, block)? {
        return Ok(Some(raw));
    }
    let Some(base) = block.base_block() else {
        return Ok(None);
    };
    let path = store.join(block.delta_name(&base));
    let encoded = match read_file(&path, block.span.len) {
        Ok(bytes) => bytes,
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
            ) =>
        {
            return Ok(None);
        }
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    let Some(raw) = read_independent(store, &base)? else {
        return Ok(None);
    };
    Ok(decode_delta(&encoded, raw, block).ok())
}

fn missing_objects(store: &Path, block: &Block) -> Result<Vec<String>, String> {
    if have(store, block)? {
        return Ok(Vec::new());
    }
    let Some(base) = block.base_block() else {
        return Ok(vec![block.digest.clone()]);
    };
    let mut names = Vec::new();
    if read_independent(store, &base)?.is_none() {
        names.push(base.digest.clone());
    }
    names.push(block.delta_name(&base));
    Ok(names)
}

fn visit_transfer_objects(
    source: &Path,
    receiver: &Path,
    block: &Block,
    mut verified: impl FnMut(&str, &[u8]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    let Some(base) = block.base_block() else {
        let encoded = read_object(source, block)?;
        let raw = decode_object(&encoded, block)?;
        verified(&block.digest, &encoded)?;
        return Ok(raw);
    };
    let raw_base = if let Some(bytes) = read_independent(receiver, &base)? {
        bytes
    } else {
        let encoded = read_object(source, &base)?;
        let raw = decode_object(&encoded, &base)?;
        verified(&base.digest, &encoded)?;
        raw
    };
    let name = block.delta_name(&base);
    let encoded = read_bounded(&source.join(&name), block.span.len)?;
    let raw = decode_delta(&encoded, raw_base, block)?;
    verified(&name, &encoded)?;
    Ok(raw)
}

fn import_object(source: &Path, store: &Path, block: &Block) -> Result<(Vec<u8>, u64), String> {
    let mut bytes = 0;
    let raw = visit_transfer_objects(source, store, block, |name, encoded| {
        write_staged(&store.join(name), true, |file| {
            file.write_all(encoded).map_err(|err| err.to_string())
        })?;
        bytes += encoded.len() as u64;
        Ok(())
    })?;
    Ok((raw, bytes))
}

fn decode_delta(encoded: &[u8], base: Vec<u8>, block: &Block) -> Result<Vec<u8>, String> {
    decode_delta_sized(
        encoded,
        &base,
        block.span.dtype,
        block.span.len,
        &block.digest,
    )
}

fn decode_delta_sized(
    encoded: &[u8],
    base: &[u8],
    dtype: Dtype,
    len: usize,
    expected: &str,
) -> Result<Vec<u8>, String> {
    let invalid = || format!("invalid delta object {expected}");
    if zstd::zstd_safe::find_frame_compressed_size(encoded) != Ok(encoded.len())
        || zstd::zstd_safe::get_frame_content_size(encoded)
            .ok()
            .flatten()
            != Some(len as u64)
    {
        return Err(invalid());
    }
    let mut delta = crate::fast_paths::zstd_decompress(encoded, len).map_err(|_| invalid())?;
    if delta.len() != len || base.len() != len {
        return Err(invalid());
    }
    for (value, mask) in delta.iter_mut().zip(base) {
        *value ^= mask;
    }
    if block_digest(dtype, &delta) != expected {
        return Err(invalid());
    }
    Ok(delta)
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
    decode_object_sized(object, block.span.dtype, block.span.len, &block.digest)
}

fn decode_object_sized(
    object: &[u8],
    dtype: Dtype,
    len: usize,
    expected: &str,
) -> Result<Vec<u8>, String> {
    let invalid = || format!("invalid object {expected}");
    let raw = match object.split_first() {
        Some((&0, raw)) => raw.to_vec(),
        Some((&1, encoded)) => match dtype.tensor() {
            Some(dtype) => {
                crate::decode_qatq_exact_tensor_le_sized(encoded, dtype, len)
                    .map_err(|err| format!("{expected}: {err}"))?
                    .bytes_le
            }
            None => decode_qatq_exact_bytes_container_with_limits(
                encoded,
                len,
                QatcDecodeLimits {
                    max_total_values: MAX_BLOCK / 4,
                    max_chunks: 1,
                    max_encoded_bytes: MAX_BLOCK,
                    max_chunk_bytes: MAX_BLOCK,
                },
                MAX_BLOCK / 4,
            )
            .map_err(|err| format!("{expected}: {err}"))?,
        },
        _ => return Err(invalid()),
    };
    if raw.len() != len || block_digest(dtype, &raw) != expected {
        return Err(invalid());
    }
    Ok(raw)
}

fn pack(
    layout: &Path,
    input: &Path,
    store: &Path,
    output: &Path,
    base: Option<(&Path, &str)>,
    jobs: usize,
) -> Result<String, String> {
    let layout: Layout = read_json(layout, MAX_FORMAT)?;
    let expected_len = validate_layout(
        layout.version,
        &layout.identity,
        layout.spans.iter().enumerate(),
    )?;
    let base = base
        .map(|(path, digest)| read_manifest(path, digest, &layout.identity))
        .transpose()?;
    if base.as_ref().is_some_and(|base| base.version != 1) {
        return Err("delta packing requires an independent v1 base manifest".into());
    }
    let bases: HashMap<_, _> = base
        .iter()
        .flat_map(|manifest| &manifest.blocks)
        .map(|block| (&block.span, block))
        .collect();
    let input = open_regular(input).map_err(|err| format!("{}: {err}", input.display()))?;
    if input.metadata().map_err(|err| err.to_string())?.len() != expected_len {
        return Err("input length does not match checkpoint layout".into());
    }
    ensure_store(store)?;
    let mut input = io::BufReader::new(input);
    let blocks = if jobs > 1 && layout.spans.len() > 1 {
        parallel::pack(store, &mut input, layout.spans, jobs)?
    } else {
        let mut blocks = Vec::with_capacity(layout.spans.len());
        let mut raw = Vec::new();
        let mut representations = HashMap::new();
        for span in layout.spans {
            let mut block = read_pack_block(&mut input, span, &mut raw)?;
            if let Some(previous) = representations.get(&block.digest) {
                block.base = Option::<String>::clone(previous);
            } else {
                if !have(store, &block)? {
                    block.base =
                        store_new_block(store, &block, &raw, bases.get(&block.span).copied())?;
                }
                representations.insert(block.digest.clone(), block.base.clone());
            }
            blocks.push(block);
        }
        blocks
    };
    if input.read(&mut [0]).map_err(|err| err.to_string())? != 0 {
        return Err("input grew while packing".into());
    }
    let manifest = Manifest {
        version: if blocks.iter().any(|block| block.base.is_some()) {
            2
        } else {
            1
        },
        identity: layout.identity,
        blocks,
    };
    publish_manifest(output, &manifest)
}

fn read_pack_block(input: &mut impl Read, span: Span, raw: &mut Vec<u8>) -> Result<Block, String> {
    raw.resize(span.len, 0);
    input
        .read_exact(raw)
        .map_err(|err| format!("read checkpoint: {err}"))?;
    Ok(Block {
        digest: block_digest(span.dtype, raw),
        span,
        base: None,
    })
}

fn publish_manifest(output: &Path, manifest: &Manifest) -> Result<String, String> {
    let bytes = serde_json::to_vec(manifest).map_err(|err| err.to_string())?;
    if bytes.len() > MAX_FORMAT {
        return Err("manifest exceeds size limit".into());
    }
    write_staged(output, false, |file| {
        file.write_all(&bytes).map_err(|err| err.to_string())
    })?;
    Ok(digest(&bytes))
}

fn store_new_block(
    store: &Path,
    block: &Block,
    raw: &[u8],
    base: Option<&Block>,
) -> Result<Option<String>, String> {
    let ordinary = encode_object(raw, block.span.dtype)?;
    if let Some(base) = base
        && ordinary.len() > DELTA_MANIFEST_OVERHEAD
        && let Some(raw_base) = read_independent(store, base)?
    {
        let encoded = encode_delta(raw_base, raw)?;
        if encoded.len() + DELTA_MANIFEST_OVERHEAD < ordinary.len() {
            write_staged(&store.join(block.delta_name(base)), true, |file| {
                file.write_all(&encoded).map_err(|err| err.to_string())
            })?;
            return Ok(Some(base.digest.clone()));
        }
    }
    write_staged(&store.join(&block.digest), true, |file| {
        file.write_all(&ordinary).map_err(|err| err.to_string())
    })?;
    Ok(None)
}

fn encode_delta(mut raw_base: Vec<u8>, raw: &[u8]) -> Result<Vec<u8>, String> {
    debug_assert_eq!(raw_base.len(), raw.len());
    for (value, target) in raw_base.iter_mut().zip(raw) {
        *value ^= target;
    }
    crate::fast_paths::zstd_compress(&raw_base, 1).map_err(|err| err.to_string())
}

fn write_staged(
    path: &Path,
    replace: bool,
    write: impl FnOnce(&mut File) -> Result<(), String>,
) -> Result<(), String> {
    let mut temp = path.as_os_str().to_owned();
    use std::hash::{BuildHasher, RandomState};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let nonce = RandomState::new().hash_one(SERIAL.fetch_add(1, Ordering::Relaxed));
    temp.push(format!(".tmp.{}.{nonce:016x}", std::process::id()));
    let temp = PathBuf::from(temp);
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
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

/// Contextual command help, drawn from the legacy usage strings.
#[doc(hidden)]
pub fn command_help(words: &[&str]) -> Option<String> {
    let (prefix, usage, rest) = match words {
        ["portable", "living", rest @ ..] => (
            "qatq checkpoint portable living",
            portable::living::cli::HELP,
            rest,
        ),
        ["portable", "collective", rest @ ..] => (
            "qatq checkpoint portable collective",
            portable::collective::cli::HELP,
            rest,
        ),
        ["archive", rest @ ..] => ("qatq checkpoint archive", archive::HELP, rest),
        ["portable", rest @ ..] => ("qatq checkpoint portable", portable::HELP, rest),
        rest => ("qatq checkpoint", HELP, rest),
    };
    if rest.is_empty() {
        return Some(usage.to_owned());
    }
    let needle = format!("{} ", rest.join(" "));
    let mut result = Vec::new();
    for line in usage.lines() {
        let Some(command) = line
            .strip_prefix("  ")
            .or_else(|| line.strip_prefix(prefix).and_then(|s| s.strip_prefix(' ')))
        else {
            continue;
        };
        if command.starts_with(&needle) {
            result.push(format!("{prefix} {command}"))
        }
    }
    (!result.is_empty()).then(|| result.join("\n"))
}
