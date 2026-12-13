#![no_main]

use libfuzzer_sys::fuzz_target;
use qatq::{
    checkpoint::portable::{pack, progressive, proof, Bundle},
    TensorDType,
};
use sha2::{Digest, Sha256};

fn hash(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fuzz_target!(|bytes: &[u8]| {
    let Some((&flags, input)) = bytes.split_first() else {
        return;
    };
    let raw = &input[..input.len().min(8192) & !1];
    if raw.is_empty() {
        return;
    }
    let (ty, name) = if flags & 1 == 0 {
        (TensorDType::F16, "f16")
    } else {
        (TensorDType::BF16, "bf16")
    };
    let pos = u16::from_le_bytes([raw[0], raw[1]]) as usize;
    let corrupt = |b: &mut [u8]| {
        let index = pos % b.len();
        b[index] ^= 1 << (flags % 8)
    };
    let (mut pg, pin) = progressive::encode(raw, ty).unwrap();
    assert_eq!(
        progressive::Reader::open(pg.as_slice(), &pin)
            .unwrap()
            .restore()
            .unwrap(),
        raw
    );
    corrupt(&mut pg);
    assert!(progressive::Reader::open(pg.as_slice(), &pin)
        .and_then(|r| r.restore())
        .is_err());
    if let Ok(r) = progressive::Reader::open(pg.as_slice(), &hash(&pg[..progressive::HEADER])) {
        let _ = r.restore();
    }
    let layout = format!(
        r#"{{"version":1,"identity":{{"model_sha256":"{}","runtime":"test","position_semantics":"absolute","kv_layout":"test"}},"spans":[{{"name":"k","len":{},"first_token":0,"token_count":1,"dtype":"{}"}}]}}"#,
        "0".repeat(64),
        raw.len(),
        name
    );
    let mut packed = pack(layout.as_bytes(), raw, None).unwrap();
    let b = Bundle::open(&packed, &hash(&packed), None).unwrap();
    assert_eq!(b.restore().unwrap(), raw);
    if flags & 2 != 0 {
        let start = pos % (raw.len() / 2);
        let range = start..(start + 5).min(raw.len() / 2);
        let (mut p, r) = proof::create(&b, range.clone()).unwrap();
        let slice = &raw[2 * range.start..2 * range.end];
        proof::verify(&p, &r, range.clone(), slice).unwrap();
        corrupt(&mut p);
        assert!(proof::verify(&p, &r, range, slice).is_err());
    }
    corrupt(&mut packed);
    if let Ok(b) = Bundle::open(&packed, &hash(&packed), None) {
        if let Ok(out) = b.restore() {
            assert_eq!(out, raw)
        }
    }
});
