//! SHA-256 inclusion proofs. The verifier needs only a trusted root and
//! candidate values. PF02 reveals opening seeds only for requested subtrees. Keep the producer key private.
use super::super::hex_digest;
use super::*;
use sha2::{Digest, Sha256};
use std::ops::Range;

const MAGIC: &[u8; 8] = b"QATQPF02";
const LIMIT: usize = 4096;
fn hash(tag: u8, a: &[u8], b: &[u8]) -> Key {
    Sha256::new()
        .chain_update(MAGIC)
        .chain_update([tag])
        .chain_update(a)
        .chain_update(b)
        .finalize()
        .into()
}
// Preserve the exact split even on machines with fewer CPUs. Each invocation
// uses at most four lanes including the caller. Small witnesses stay serial.
fn tree(bytes: &[u8], seed: Key) -> Key {
    if bytes.len() < 2 << 20 {
        return serial(bytes, seed);
    }
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    parallel_tree(bytes, seed, jobs)
}

fn parallel_tree(bytes: &[u8], seed: Key, jobs: usize) -> Key {
    if jobs <= 1 || bytes.len() < 256 << 10 {
        return serial(bytes, seed);
    }
    let (a, b) = bytes.split_at(bytes.len() / 4 * 2);
    std::thread::scope(|scope| {
        let Ok(left) = std::thread::Builder::new()
            .spawn_scoped(scope, || parallel_tree(a, hash(3, &seed, &[]), jobs / 2))
        else {
            return serial(bytes, seed);
        };
        let right = parallel_tree(b, hash(4, &seed, &[]), jobs - jobs / 2);
        let left = left
            .join()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
        hash(1, &left, &right)
    })
}

fn serial(bytes: &[u8], seed: Key) -> Key {
    if bytes.len() == 2 {
        return hash(0, &seed, bytes);
    }
    let (a, b) = bytes.split_at(bytes.len() / 4 * 2);
    hash(
        1,
        &serial(a, hash(3, &seed, &[])),
        &serial(b, hash(4, &seed, &[])),
    )
}

// Bind the seed to both canonical layout and raw contents, so a proof
// for an older snapshot never supplies opening seeds for a changed one.
fn derive(secret: &Key, meta: &[u8], raw: &[u8]) -> Key {
    use hmac::{Hmac, KeyInit, Mac};
    let mut mac =
        <Hmac<Sha256> as KeyInit>::new_from_slice(secret).expect("HMAC accepts a 32-byte key");
    mac.update(meta);
    mac.update(raw);
    mac.finalize().into_bytes().into()
}

// Traverse the canonical frontier. Disjoint nodes supply opaque digests.
// Fully included nodes supply private opening seeds for just that interval.
fn walk(
    node: Range<usize>,
    wanted: &Range<usize>,
    seed: Option<Key>,
    leaf: &mut impl FnMut(Range<usize>, bool, Option<Key>) -> Result<Key, String>,
) -> Result<Key, String> {
    if node.end <= wanted.start || node.start >= wanted.end {
        return leaf(node, false, seed);
    }
    if wanted.start <= node.start && wanted.end >= node.end {
        return leaf(node, true, seed);
    }
    let mid = node.start + node.len() / 2;
    let left = walk(
        node.start..mid,
        wanted,
        seed.map(|s| hash(3, &s, &[])),
        leaf,
    )?;
    let right = walk(mid..node.end, wanted, seed.map(|s| hash(4, &s, &[])), leaf)?;
    Ok(hash(1, &left, &right))
}
fn frontier(node: Range<usize>, wanted: &Range<usize>) -> usize {
    if node.end <= wanted.start
        || node.start >= wanted.end
        || (wanted.start <= node.start && wanted.end >= node.end)
    {
        return 1;
    }
    let mid = node.start + node.len() / 2;
    frontier(node.start..mid, wanted) + frontier(mid..node.end, wanted)
}

fn check(range: &Range<usize>, count: usize) -> Result<(), String> {
    if range.is_empty() || range.end > count || count > MAX_RAW / 2 {
        return Err("invalid proof range".into());
    }
    Ok(())
}
fn text(h: &mut Sha256, s: &str) -> Result<(), String> {
    h.update(
        u32::try_from(s.len())
            .map_err(|_| "metadata field too long")?
            .to_le_bytes(),
    );
    h.update(s.as_bytes());
    Ok(())
}

// Canonical binary encoding, independent of JSON libraries and field order.
fn metadata(b: &Bundle<'_>) -> Result<Vec<u8>, String> {
    if b.len == 0 || !b.len.is_multiple_of(2) || b.len > MAX_RAW {
        return Err("invalid proof extent".into());
    }
    let mut bytes = MAGIC.to_vec();
    bytes.extend(
        u32::try_from(b.len / 2)
            .map_err(|_| "too many words")?
            .to_le_bytes(),
    );
    let dtype = b.map.spans.first().ok_or("empty layout")?.dtype;
    bytes.push(dtype.id());
    let id = &b.map.identity;
    let mut identity = Sha256::new();
    for field in [
        &id.model_sha256,
        &id.runtime,
        &id.position_semantics,
        &id.kv_layout,
    ] {
        text(&mut identity, field)?;
    }
    let identity = identity.finalize();
    bytes.extend(identity);
    let mut layout = Sha256::new();
    layout.update([u8::try_from(b.map.version).map_err(|_| "invalid layout version")?]);
    layout.update(identity);
    for span in &b.map.spans {
        if span.dtype != dtype {
            return Err("inconsistent proof dtype".into());
        }
        text(&mut layout, &span.name)?;
        layout.update(span.first_token.to_le_bytes());
        layout.update(span.token_count.to_le_bytes());
        layout.update(
            u32::try_from(span.len)
                .map_err(|_| "bad span length")?
                .to_le_bytes(),
        );
        layout.update([span.dtype.id()]);
    }
    bytes.extend(layout.finalize());
    Ok(bytes)
}
/// Compute independently at the trusted producer. Bind identity, dtype,
/// layout, total word count and all tensor bits, independent of compression.
pub fn root(b: &Bundle<'_>, secret: &[u8; 32]) -> Result<String, String> {
    let meta = metadata(b)?;
    let raw = b.restore()?;
    let seed = derive(secret, &meta, &raw);
    Ok(hex_digest(&hash(2, &meta, &tree(&raw, seed))))
}
/// Use the same private random producer key as for root generation.
/// The verifier receives only the proof and a separately authenticated root.
pub fn create(
    b: &Bundle<'_>,
    range: Range<usize>,
    secret: &[u8; 32],
) -> Result<(Vec<u8>, String), String> {
    check(&range, b.len / 2)?;
    let raw = b.restore()?;
    let mut proof = metadata(b)?;
    let seed = derive(secret, &proof, &raw);
    let header = proof.len();
    proof.extend((range.start as u32).to_le_bytes());
    proof.extend((range.end as u32).to_le_bytes());
    let node = walk(0..b.len / 2, &range, Some(seed), &mut |r, inside, seed| {
        let opening = seed.ok_or("missing opening seed")?;
        let subtree = tree(&raw[r.start * 2..r.end * 2], opening);
        proof.extend(if inside { opening } else { subtree });
        Ok(subtree)
    })?;
    let root = hash(2, &proof[..header], &node);
    Ok((proof, hex_digest(&root)))
}
/// Verify an externally specified range and candidate. Returns the authenticated
/// dtype and identity commitment for compatibility checks.
pub fn verify(
    proof: &[u8],
    trusted: &str,
    range: Range<usize>,
    raw: &[u8],
) -> Result<(TensorDType, Key), String> {
    if !(85..=LIMIT).contains(&proof.len()) || !proof.starts_with(MAGIC) || !is_digest(trusted) {
        return Err("invalid proof header".into());
    }
    let dtype = match proof[12] {
        1 => TensorDType::F16,
        2 => TensorDType::BF16,
        _ => return Err("invalid proof dtype".into()),
    };
    let count = word(&mut &proof[8..])?;
    check(&range, count)?;
    let mut witness = &proof[77..];
    if word(&mut witness)? != range.start
        || word(&mut witness)? != range.end
        || raw.len() != 2 * range.len()
        || witness.len() != 32 * frontier(0..count, &range)
    {
        return Err("proof extent mismatch".into());
    }
    let node = walk(0..count, &range, None, &mut |r, inside, _| {
        let part: Key = witness
            .split_off(..32)
            .and_then(|s| s.try_into().ok())
            .ok_or("short proof")?;
        Ok(if inside {
            tree(
                &raw[(r.start - range.start) * 2..(r.end - range.start) * 2],
                part,
            )
        } else {
            part
        })
    })?;
    if !witness.is_empty() || hex_digest(&hash(2, &proof[..77], &node)) != trusted {
        return Err("proof root mismatch".into());
    }
    Ok((
        dtype,
        proof[13..45].try_into().map_err(|_| "invalid identity")?,
    ))
}

fn range(first: &str, end: &str) -> Result<Range<usize>, String> {
    Ok(first.parse().map_err(|_| HELP)?..end.parse().map_err(|_| HELP)?)
}
pub(super) fn run(args: &[&str]) -> Result<(), String> {
    #[cfg(not(unix))]
    if matches!(args, ["keygen", _]) {
        return Err(
            "keygen requires private Unix permissions; supply an externally protected 32-byte key"
                .into(),
        );
    }
    #[cfg(unix)]
    if let ["keygen", path] = args {
        let mut secret = [0; 32];
        getrandom::fill(&mut secret).map_err(|e| e.to_string())?;
        return publish(path, &secret);
    }
    let secret = |path: &str| -> Result<Key, String> {
        read_bounded(Path::new(path), 32)?
            .try_into()
            .map_err(|_| "expected a 32-byte proof key".into())
    };
    let data;
    let (args, base) = if matches!(
        args,
        ["root", _, _, _, "--base", _, _] | ["create", _, _, _, _, _, _, "--base", _, _]
    ) {
        let (cmd, flags) = args.split_at(args.len() - 3);
        data = read(flags[1])?;
        (cmd, Some(Bundle::open(&data, flags[2], None)?))
    } else {
        (args, None)
    };
    match args {
        ["root", path, pin, key] => println!(
            "{}",
            root(
                &Bundle::open(&read(path)?, pin, base.as_ref())?,
                &secret(key)?
            )?
        ),
        ["create", path, pin, first, end, out, key] => {
            let (bytes, root) = create(
                &Bundle::open(&read(path)?, pin, base.as_ref())?,
                range(first, end)?,
                &secret(key)?,
            )?;
            publish(out, &bytes)?;
            println!("{root}");
        }
        ["verify", path, pin, first, end, candidate, more @ ..] => {
            let wanted = range(first, end)?;
            check(&wanted, MAX_RAW / 2)?;
            match more {
                [] => (),
                ["--also", _, _, start, stop] => {
                    let other = range(start, stop)?;
                    check(&other, MAX_RAW / 2)?;
                    if other.len() != wanted.len() {
                        return Err("different range lengths".into());
                    }
                }
                _ => return Err(HELP.into()),
            }
            let raw = read_bounded(Path::new(candidate), 2 * wanted.len())?;
            let validate = |path: &str, pin: &str, first: &str, end: &str| {
                verify(
                    &read_bounded(Path::new(path), LIMIT)?,
                    pin,
                    range(first, end)?,
                    &raw,
                )
            };
            let identity = validate(path, pin, first, end)?;
            match more {
                [] => (),
                ["--also", other, root, start, stop] => {
                    if identity != validate(other, root, start, stop)? {
                        return Err("incompatible proven content".into());
                    }
                }
                _ => return Err(HELP.into()),
            }
            println!("{}", digest(&raw));
        }
        _ => return Err(HELP.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "multi-million SHA-256 parity test runs in release mode"
    )]
    fn parallel_odd_split() {
        let raw = vec![31u8; (4 << 20) + 2];
        let seed = [9; 32];
        assert_eq!(parallel_tree(&raw, seed, 4), serial(&raw, seed));
    }
}
