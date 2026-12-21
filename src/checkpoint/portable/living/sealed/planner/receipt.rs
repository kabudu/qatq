//! Receipts are trusted statements about a completed verification. Comparing
//! two receipts says nothing about the current availability of their payloads.
use super::*;
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(deny_unknown_fields)]
struct Scope {
    stream: usize,
    start: usize,
    end: usize,
}
fn scope(opts: &mut BTreeMap<&str, &str>) -> Fallible<Option<Scope>> {
    if !opts.contains_key("--stream") {
        return Ok(None);
    }
    let mut number = |k: &str| {
        opts.remove(k)
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| format!("expected integer {k}"))
    };
    Ok(Some(Scope {
        stream: number("--stream")?,
        start: number("--start")?,
        end: number("--end")?,
    }))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    version: u32,
    file_pin: String,
    content_id: String,
    window: Option<Scope>,
}
const MAX_RECEIPT: usize = 1024;
fn receipt_pin(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b"qatq:verification-receipt:v1\0");
    h.update(bytes);
    format!("qr1:{}", crate::checkpoint::hex_digest(&h.finalize()))
}
fn load(path: &str, pin: &str, expected: Option<Scope>) -> Fallible<Receipt> {
    let bytes = read_bounded(Path::new(path), MAX_RECEIPT)?;
    if receipt_pin(&bytes) != pin {
        return Err("untrusted receipt".into());
    }
    let r: Receipt = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if r.version != 1
        || !is_digest(&r.file_pin)
        || !is_digest(&r.content_id)
        || r.window != expected
        || expected.is_some_and(|w| w.start >= w.end)
    {
        return Err("invalid receipt or wrong scope".into());
    }
    Ok(r)
}

pub(super) fn compare(a: &str, b: &str, opts: &mut BTreeMap<&str, &str>) -> Fallible<Value> {
    let window = scope(opts)?;
    let a = load(
        a,
        opts.remove("--pin").ok_or("supply trusted receipt --pin")?,
        window,
    )?;
    let b = load(
        b,
        opts.remove("--other-pin")
            .ok_or("supply trusted receipt --other-pin")?,
        window,
    )?;
    if !opts.is_empty() {
        return Err("unexpected receipt option".into());
    }
    if a.content_id != b.content_id {
        return Err("different committed content".into());
    }
    Ok(
        json!({"committed_equivalent":true,"content_id":a.content_id,"file_pins":[a.file_pin,b.file_pin],"window":window,"payloads_checked":false}),
    )
}
pub(super) fn create(source: &str, opts: &mut BTreeMap<&str, &str>) -> Fallible<Value> {
    let window = scope(opts)?;
    let pin = opts.remove("--pin").ok_or("supply trusted file --pin")?;
    let path = opts.remove("--receipt");
    let dict = opts.remove("--dictionary");
    if !opts.is_empty() {
        return Err("unexpected identity option".into());
    }
    let s = if let Some(dict) = dict {
        Sealed::open_with_dictionary(Path::new(source), pin, Path::new(dict))?
    } else {
        Sealed::open(Path::new(source), pin)?
    };
    let content_id = if let Some(w) = window {
        let raw = s.read_window(w.stream, w.start..w.end)?;
        let mut h = Sha256::new();
        h.update(b"qatq:ordered-window:v1\0");
        h.update(identity(&s.geometry, s.tokens)?.finalize());
        for n in [w.stream, w.start, w.end] {
            h.update((n as u64).to_le_bytes())
        }
        h.update(raw);
        crate::checkpoint::hex_digest(&h.finalize())
    } else {
        s.content_id()?
    };
    let r = Receipt {
        version: 1,
        file_pin: pin.into(),
        content_id,
        window,
    };
    let mut report = json!({"content_id":r.content_id,"file_pin":pin,"window":window});
    if let Some(path) = path {
        let bytes = serde_json::to_vec(&r).map_err(|e| e.to_string())?;
        write_staged(Path::new(path), false, |f| {
            f.write_all(&bytes).map_err(err)?;
            f.sync_all().map_err(err)
        })?;
        report["receipt_pin"] = json!(receipt_pin(&bytes));
    }
    Ok(report)
}
