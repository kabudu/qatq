use super::super::{MAX_RAW, publish, read_bounded};
use super::*;
use std::path::Path;

pub(crate) const HELP: &str = "qatq checkpoint portable collective
  pack <layout> <out> [--train <sample>] <raw> ...
  inspect <file> <pin>
  restore <file> <pin> <member> <out>
  range <file> <pin> <member> <start-byte> <end-byte> <out>
  batch <file> <pin> <jobs> <member> <out> [<member> <out> ...]
  diff <file> <pin> <from> <to> <out>
  compose <ab> <pin> <bc> <pin> <out>
  rebase <ac> <pin> <ab> <pin> <out>
  invert <delta> <pin> <out>
  apply <delta> <pin> <layout> <raw> <out>
Member indices are zero-based. Pins must come from trusted metadata.
Inspect verifies the index only. Batch publishes successful members independently.";
fn num(s: &str) -> Result<usize, String> {
    s.parse().map_err(|_| "expected nonnegative integer".into())
}
fn load(path: &str, max: usize) -> Result<Vec<u8>, String> {
    read_bounded(Path::new(path), max)
}
fn delta(path: &str, pin: &str) -> Result<Delta, String> {
    Delta::open(&super::super::read(path)?, pin)
}
fn save(out: &str, (data, pin): (Vec<u8>, String)) -> Result<(), String> {
    publish(out, &data)?;
    println!("{pin}");
    Ok(())
}
pub(in crate::checkpoint::portable) fn run(args: &[&str]) -> Result<(), String> {
    match args {
        [] | ["--help" | "-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["pack", map, out, rest @ ..] => {
            let json = load(map, 1 << 20)?;
            let (_, _, len) = layout(&json)?;
            let (training, paths) = match rest {
                ["--train", sample, paths @ ..] => (Some(load(sample, MAX_RAW)?), paths),
                _ => (None, rest),
            };
            if !(1..=MAX_ROWS).contains(&paths.len()) || paths.len().saturating_mul(len) > MAX_TOTAL
            {
                return Err("invalid collection size".into());
            }
            let inputs = paths
                .iter()
                .map(|p| load(p, len))
                .collect::<Result<Vec<_>, _>>()?;
            let refs = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
            save(
                out,
                match training {
                    Some(bytes) => pack_trained(&json, &refs, &bytes)?,
                    None => pack(&json, &refs)?,
                },
            )
        }
        ["apply", path, pin, map, input, out] => publish(
            out,
            &delta(path, pin)?.apply(&load(map, 1 << 20)?, &load(input, MAX_RAW)?)?,
        ),
        ["invert", path, pin, out] => save(out, delta(path, pin)?.invert().encode()),
        [cmd @ ("compose" | "rebase"), a, p, b, q, out] => {
            let x = delta(a, p)?;
            let y = delta(b, q)?;
            save(
                out,
                if *cmd == "compose" {
                    x.then(&y)?
                } else {
                    x.rebase(&y)?
                }
                .encode(),
            )
        }
        [
            cmd @ ("inspect" | "restore" | "range" | "batch" | "diff"),
            path,
            pin,
            rest @ ..,
        ] => {
            let bytes = load(path, MAX_FILE)?;
            let archive = Archive::open(&bytes, pin)?;
            match (*cmd, rest) {
                ("inspect", []) => {
                    let s = archive.stats();
                    println!("{}", serde_json::to_string(&s).map_err(|e| e.to_string())?);
                    Ok(())
                }
                ("restore", [member, out]) => publish(out, &archive.restore(num(member)?)?),
                ("range", [member, start, end, out]) => publish(
                    out,
                    &archive.restore_range(num(member)?, num(start)?..num(end)?)?,
                ),
                ("diff", [a, b, out]) => save(out, archive.difference(num(a)?, num(b)?)?.encode()),
                ("batch", [jobs, targets @ ..])
                    if targets.len().is_multiple_of(2) && targets.len() <= 2 * MAX_ROWS =>
                {
                    let ids = targets
                        .chunks_exact(2)
                        .map(|t| num(t[0]))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut names = std::collections::HashSet::new();
                    if targets.chunks_exact(2).any(|t| !names.insert(t[1])) {
                        return Err("duplicate output".into());
                    }
                    let batch = archive.restore_many(&ids, num(jobs)?)?;
                    let mut errors = Vec::new();
                    for (target, result) in targets.chunks_exact(2).zip(batch.outputs) {
                        if let Err(e) = result.and_then(|data| publish(target[1], &data)) {
                            errors.push(format!("member {}: {e}", target[0]));
                        }
                    }
                    if errors.is_empty() {
                        Ok(())
                    } else {
                        Err(errors.join(", "))
                    }
                }
                _ => Err(HELP.into()),
            }
        }
        _ => Err(HELP.into()),
    }
}
