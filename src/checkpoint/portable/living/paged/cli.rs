use super::*;
use serde_json::json;
pub const HELP: &str = "qatq paged pack RAW OUT GEOMETRY PREFIX WORKERS
qatq paged plan RAW OUT GEOMETRY PROFILE PREFIX WORKERS [MAX_BYTES]
qatq paged restore FILE PIN OUT WORKERS
qatq paged verify FILE PIN WORKERS
qatq paged gather FILE PIN OUT STREAM:START:END [...]
qatq paged slice FILE PIN OUT START END
qatq paged splice FILE PIN OUT START END DONOR DONOR_PIN FROM TO
qatq paged patch FILE PIN OUT START END DONOR DONOR_PIN
qatq paged diff FILE PIN OTHER OTHER_PIN
qatq paged repack FILE PIN OUT PREFIX
For previously verified immutable inputs only, append --reuse-verified to slice, patch or repack.
Splice requires both --reuse-verified --reuse-verified-donor for this shortcut.
Use 0 for no prefix cut and 1 to 8 workers. End tokens are exclusive.";
fn num<T: std::str::FromStr>(v: &str) -> Fallible<T> {
    v.parse().map_err(|_| "invalid number".into())
}
#[doc(hidden)]
pub fn run(args: &[String]) -> Fallible<()> {
    let mut a: Vec<_> = args.iter().map(String::as_str).collect();
    let splice_reuse = matches!(
        a.as_slice(),
        ["splice", .., "--reuse-verified", "--reuse-verified-donor"]
    );
    if splice_reuse {
        a.pop();
    }
    let reuse = splice_reuse
        || matches!(
            a.as_slice(),
            ["slice" | "patch" | "repack", .., "--reuse-verified"]
        );
    if reuse {
        a.pop();
    }
    let open = |f: &str, pin: &str| {
        Paged::open(Path::new(f), pin).map(|p| if reuse { p.reuse_verified_tiles() } else { p })
    };
    let value = match a.as_slice() {
        ["slice", f, p, o, a, b] => json!(open(f, p)?.slice(Path::new(o), num(a)?..num(b)?)?),
        ["splice", f, p, o, a, b, d, q, x, y] => json!(open(f, p)?.splice(
            Path::new(o),
            num(a)?..num(b)?,
            &mut open(d, q)?,
            num(x)?..num(y)?
        )?),
        ["patch", f, p, o, a, b, d, q] => {
            json!(open(f, p)?.patch(
                Path::new(o),
                num(a)?..num(b)?,
                &mut Paged::open(Path::new(d), q)?
            )?)
        }
        ["diff", f, p, d, q] => json!(open(f, p)?.diff(&mut open(d, q)?)?),
        ["repack", f, p, o, n] => json!(open(f, p)?.repack(Path::new(o), num(n)?)?),
        ["plan", raw, out, g, profile, p, j, extra @ ..] if extra.len() <= 1 => json!(Paged::plan(
            Path::new(raw),
            Path::new(out),
            crate::checkpoint::read_json(Path::new(g), 16384)?,
            &crate::checkpoint::read_json(Path::new(profile), 65536)?,
            num(p)?,
            num(j)?,
            extra.first().map(|n| num(n)).transpose()?
        )?),
        ["pack", raw, out, g, p, j] => json!(Paged::pack(
            Path::new(raw),
            Path::new(out),
            crate::checkpoint::read_json(Path::new(g), 16384)?,
            num(p)?,
            num(j)?
        )?),
        ["restore", file, pin, out, j] => {
            let mut f = Paged::open(Path::new(file), pin)?;
            f.restore(Path::new(out), num(j)?)?;
            json!({"bytes":f.raw_bytes()})
        }
        ["verify", file, pin, j] => {
            let mut f = Paged::open(Path::new(file), pin)?;
            f.verify(num(j)?)?;
            json!({"verified":true,"tokens":f.tokens(),"geometry":f.geometry()})
        }
        ["gather", file, pin, out, ranges @ ..] if ranges.len() <= 256 => {
            let mut requests = vec![];
            for r in ranges {
                let mut parts = r.split(':');
                let (Some(i), Some(start), Some(end), None) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    return Err(HELP.into());
                };
                requests.push((num(i)?, num(start)?..num(end)?))
            }
            json!({"bytes":Paged::open(Path::new(file),pin)?.gather(Path::new(out),&requests)?})
        }
        _ => return Err(HELP.into()),
    };
    println!("{value}");
    Ok(())
}
