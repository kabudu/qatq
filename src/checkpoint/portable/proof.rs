//! SHA-256 inclusion proofs. The verifier needs only a trusted root and
//! candidate values. Adjacent leaf hashes are guessable. Share only within a trust boundary.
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
// Preserve the exact split even on machines with fewer CPUs. Each invocation
// uses at most four lanes including the caller. Small witnesses stay serial.
fn tree(bytes: &[u8]) -> Key {
    if bytes.len() < 2 << 20 {
        return serial(bytes);
    }
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    parallel_tree(bytes, jobs)
}

fn parallel_tree(bytes: &[u8], jobs: usize) -> Key {
    if jobs <= 1 || bytes.len() < 2 << 20 {
        return serial(bytes);
    }
    let (a, b) = bytes.split_at(bytes.len() / 4 * 2);
    std::thread::scope(|scope| {
        let Ok(left) =
            std::thread::Builder::new().spawn_scoped(scope, || parallel_tree(a, jobs / 2))
        else {
            return serial(bytes);
        };
        let right = parallel_tree(b, jobs - jobs / 2);
        let left = left
            .join()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
        hash(1, &left, &right)
    })
}

fn serial(bytes: &[u8]) -> Key {
    if bytes.len() == 2 {
        return hash(0, bytes, &[]);
    }
    let (a, b) = bytes.split_at(bytes.len() / 4 * 2);
    hash(1, &serial(a), &serial(b))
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
fn siblings(node: Range<usize>, wanted: &Range<usize>) -> usize {
    if node.end <= wanted.start || node.start >= wanted.end {
        return 1;
    }
    if wanted.start <= node.start && wanted.end >= node.end {
        return 0;
    }
    let mid = node.start + node.len() / 2;
    siblings(node.start..mid, wanted) + siblings(mid..node.end, wanted)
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
        || witness.len() != 32 * siblings(0..count, &range)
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
        dtype,
        proof[13..45].try_into().map_err(|_| "invalid identity")?,
    ))
}

fn range(first: &str, end: &str) -> Result<Range<usize>, String> {
    Ok(first.parse().map_err(|_| HELP)?..end.parse().map_err(|_| HELP)?)
}
pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let data;
    let (args, base) = if matches!(
        args,
        ["root", _, _, "--base", _, _] | ["create", _, _, _, _, _, "--base", _, _]
    ) {
        let (cmd, flags) = args.split_at(args.len() - 3);
        data = read(flags[1])?;
        (cmd, Some(Bundle::open(&data, flags[2], None)?))
    } else {
        (args, None)
    };
    match args {
        ["root", path, pin] => println!(
            "{}",
            root(&Bundle::open(&read(path)?, pin, base.as_ref())?)?
        ),
        ["create", path, pin, first, end, out] => {
            let (bytes, root) = create(
                &Bundle::open(&read(path)?, pin, base.as_ref())?,
                range(first, end)?,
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
