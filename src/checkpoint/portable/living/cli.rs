use super::*;
use std::sync::atomic::AtomicBool;
pub(crate) const HELP: &str = "qatq checkpoint portable living
  create <store>
  append <store> <pin|new> <geometry.json> <tile-rows> <fast|auto> <tails.raw>
  replace <store> <pin> <stream-index> <first-token> <rows.raw>
  inspect <store> <pin>
  verify <store> <pin>
  restore <store> <pin> <new-output>
  pipeline <store> <pin> <jobs> <new-output>
  prefix <store> <pin> <tokens>
  seal <store> <pin> <new-file>
  seal-adaptive-llama <store> <pin> <new-file>
  unseal <file> <LP01-pin> <new-output>
  export <store> <pin> <new-store>
  transform <store> <pin> <tile-rows> <reuse|fast|auto> <layers|all> <heads|all>
  forget <store> <pin>
  collect <store>
Use a private dedicated directory. Pins must be trusted. Append input contains
equal-size K,V streams per layer, up to 256 MiB combined. Axis selections are
comma-separated IDs. Forget removes all aliases of one pin. Collect sweeps
unreferenced objects. Inspect validates the index only.";
fn num(n: &str) -> Fallible<usize> {
    n.parse().map_err(|_| "expected integer".into())
}
fn ids(s: &str, all: &[u32]) -> Fallible<Vec<u32>> {
    if s == "all" {
        return Ok(all.to_vec());
    }
    if s.len() > 6000 {
        return Err("too many IDs".into());
    }
    s.split(',')
        .map(|x| x.parse().map_err(|_| "invalid ID".into()))
        .collect()
}
pub(super) fn run(args: &[&str]) -> Fallible<()> {
    if matches!(args, [] | ["--help" | "-h"]) {
        println!("{HELP}");
        return Ok(());
    }
    let &[op, dir, ref rest @ ..] = args else {
        return Err(HELP.into());
    };
    if op == "create" && rest.is_empty() {
        Store::create(Path::new(dir))?;
        return Ok(());
    }
    if let ("unseal", [pin, out]) = (op, rest) {
        return Sealed::open(Path::new(dir), pin)?.restore_file(Path::new(out));
    }
    let mut store = Store::open(Path::new(dir))?;
    let commit = match (op, rest) {
        ("collect", []) => {
            println!("{}", store.collect()?);
            return Ok(());
        }
        ("forget", [pin]) => return store.forget(pin),
        ("append", [pin, json, rows, mode, path]) => {
            let shape: Geometry = serde_json::from_slice(&read_bounded(Path::new(json), 65536)?)
                .map_err(|e| e.to_string())?;
            shape.check()?;
            let raw = read_bounded(Path::new(path), 256 << 20)?;
            let streams = shape.layers.len() * 2;
            if raw.is_empty() || !raw.len().is_multiple_of(streams) {
                return Err("invalid tail size".into());
            }
            let tails = raw.chunks_exact(raw.len() / streams).collect::<Vec<_>>();
            let policy = match *mode {
                "fast" => None,
                "auto" => Some(Policy::default()),
                _ => return Err(HELP.into()),
            };
            store.append_with(
                (*pin != "new").then_some(*pin),
                &shape,
                &tails,
                num(rows)?,
                policy,
            )?
        }
        (_, [pin, args @ ..]) => {
            let s = store.snapshot(pin)?;
            let g = s.geometry();
            match (op, args) {
                ("seal", [out]) => {
                    println!("LP01 {}", s.seal(Path::new(out))?);
                    return Ok(());
                }
                ("seal-adaptive-llama", [out]) => {
                    let selection = s.seal_adaptive_llama(Path::new(out))?;
                    let format = if selection.is_portable() {
                        "PB01"
                    } else {
                        "LP01"
                    };
                    println!("{format} {}", selection.pin);
                    return Ok(());
                }
                ("replace", [stream, first, path]) => s.replace(
                    num(stream)?,
                    num(first)?,
                    &read_bounded(Path::new(path), 64 << 20)?,
                )?,
                ("inspect", []) => {
                    println!(
                        "{} {}",
                        s.tokens(),
                        serde_json::to_string(g).map_err(|e| e.to_string())?
                    );
                    return Ok(());
                }
                ("verify", []) => {
                    for i in 0..g.layers.len() * 2 {
                        for tile in s.tiles(i)? {
                            tile?;
                        }
                    }
                    return Ok(());
                }
                ("restore", [out]) => {
                    return write_staged(Path::new(out), false, |f| {
                        for i in 0..g.layers.len() * 2 {
                            for tile in s.tiles(i)? {
                                f.write_all(&tile?).map_err(err)?
                            }
                        }
                        Ok(())
                    });
                }
                ("pipeline", [jobs, out]) => {
                    return write_staged(Path::new(out), false, |f| {
                        s.with_workers(num(jobs)?, 1, &AtomicBool::new(false), |it| {
                            for layer in it {
                                let layer = layer?;
                                f.write_all(&layer.k)
                                    .and_then(|_| f.write_all(&layer.v))
                                    .map_err(err)?
                            }
                            Ok(())
                        })
                    });
                }
                ("prefix", [n]) => s.prefix(num(n)?)?,
                ("export", [dst]) => s.export(&Store::create(Path::new(dst))?)?,
                ("transform", [n, mode, layers, heads]) => s.transform(
                    &store,
                    Transform {
                        tile_rows: num(n)?,
                        layers: ids(layers, &g.layers)?,
                        heads: ids(heads, &g.heads)?,
                        mode: match *mode {
                            "fast" => Mode::Fast,
                            "auto" => Mode::Optimise(Policy::default()),
                            "reuse" => Mode::Reuse,
                            _ => return Err(HELP.into()),
                        },
                    },
                )?,
                _ => return Err(HELP.into()),
            }
        }
        _ => return Err(HELP.into()),
    };
    println!("{}", commit.pin);
    Ok(())
}
