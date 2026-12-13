//! SHA-256 inclusion proofs. The verifier needs only a trusted root and
//! candidate values. One word per leaf avoids disclosing adjacent values.
use super::super::hex_digest;
use super::*;
use sha2::{Digest, Sha256};
use std::ops::Range;

const MAGIC: &[u8; 8] = b"QATQPF01";
const LIMIT: usize = 2048;
fn hash(tag: u8, a: &[u8], b: &[u8]) -> Key {
    Sha256::new()
        .chain_update(MAGIC)
        .chain_update([tag])
        .chain_update(a)
        .chain_update(b)
        .finalize()
        .into()
}
fn tree(bytes: &[u8]) -> Key {
    if bytes.len() == 2 {
        return hash(0, bytes, &[]);
    }
    let (a, b) = bytes.split_at(bytes.len() / 4 * 2);
    hash(1, &tree(a), &tree(b))
}

// Both sides traverse exactly the same implicit tree, left to right. The
// witness contains one sibling hash per maximal disjoint subtree.
fn walk(
    node: Range<usize>,
    wanted: &Range<usize>,
    local: &[u8],
    outside: &mut impl FnMut(Range<usize>) -> Result<Key, String>,
) -> Result<Key, String> {
    if node.end <= wanted.start || node.start >= wanted.end {
        return outside(node);
    }
    if wanted.start <= node.start && wanted.end >= node.end {
        return Ok(tree(
            &local[(node.start - wanted.start) * 2..(node.end - wanted.start) * 2],
        ));
    }
    let mid = node.start + node.len() / 2;
    let left = walk(node.start..mid, wanted, local, outside)?;
    let right = walk(mid..node.end, wanted, local, outside)?;
    Ok(hash(1, &left, &right))
}
fn check(range: &Range<usize>, count: usize) -> Result<(), String> {
    if range.is_empty() || range.end > count || count > MAX_RAW / 2 {
        return Err("invalid proof range".into());
    }
    Ok(())
}
fn metadata(b: &Bundle<'_>) -> Result<Vec<u8>, String> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend(((b.len / 2) as u32).to_le_bytes());
    bytes.push(b.map.spans[0].dtype.id());
    bytes.extend(Sha256::digest(
        serde_json::to_vec(&b.map.identity).map_err(|e| e.to_string())?,
    ));
    bytes.extend(Sha256::digest(
        serde_json::to_vec(&b.map).map_err(|e| e.to_string())?,
    ));
    Ok(bytes)
}
/// Compute independently at the trusted producer. Bind identity, dtype,
/// layout, total word count and all tensor bits, independent of compression.
pub fn root(b: &Bundle<'_>) -> Result<String, String> {
    Ok(hex_digest(&hash(2, &metadata(b)?, &tree(&b.restore()?))))
}
pub fn create(b: &Bundle<'_>, range: Range<usize>) -> Result<(Vec<u8>, String), String> {
    check(&range, b.len / 2)?;
    let raw = b.restore()?;
    let mut proof = metadata(b)?;
    let header = proof.len();
    proof.extend((range.start as u32).to_le_bytes());
    proof.extend((range.end as u32).to_le_bytes());
    let node = walk(
        0..b.len / 2,
        &range,
        &raw[range.start * 2..range.end * 2],
        &mut |r| {
            let sibling = tree(&raw[r.start * 2..r.end * 2]);
            proof.extend(sibling);
            Ok(sibling)
        },
    )?;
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
) -> Result<(u8, Key), String> {
    if !(85..=LIMIT).contains(&proof.len()) || !proof.starts_with(MAGIC) || !is_digest(trusted) {
        return Err("invalid proof header".into());
    }
    let count = word(&mut &proof[8..])?;
    check(&range, count)?;
    let mut witness = &proof[77..];
    if word(&mut witness)? != range.start
        || word(&mut witness)? != range.end
        || raw.len() != 2 * range.len()
    {
        return Err("proof extent mismatch".into());
    }
    let node = walk(0..count, &range, raw, &mut |_| {
        witness
            .split_off(..32)
            .and_then(|s| s.try_into().ok())
            .ok_or("short proof".into())
    })?;
    if !witness.is_empty() || hex_digest(&hash(2, &proof[..77], &node)) != trusted {
        return Err("proof root mismatch".into());
    }
    Ok((
        proof[12],
        proof[13..45].try_into().map_err(|_| "invalid identity")?,
    ))
}

fn range(first: &str, end: &str) -> Result<Range<usize>, String> {
    Ok(first.parse().map_err(|_| HELP)?..end.parse().map_err(|_| HELP)?)
}
pub(super) fn run(args: &[&str]) -> Result<(), String> {
    match args {
        ["root", path, pin] => println!("{}", root(&Bundle::open(&read(path)?, pin, None)?)?),
        ["create", path, pin, first, end, out] => {
            let (bytes, root) =
                create(&Bundle::open(&read(path)?, pin, None)?, range(first, end)?)?;
            publish(out, &bytes)?;
            println!("{root}");
        }
        ["verify", path, pin, first, end, candidate, more @ ..] => {
            let raw = read_bounded(Path::new(candidate), MAX_RAW)?;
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
