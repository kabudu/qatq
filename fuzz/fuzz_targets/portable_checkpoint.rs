#![no_main]

use libfuzzer_sys::fuzz_target;
use qatq::{
    checkpoint::portable::{edit, optimise, pack, progressive, proof, Bundle},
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
    // Reach parsers with arbitrary bytes and valid outer pins.
    if let Ok(b) = Bundle::open(input, &hash(input), None) {
        let _ = b.restore();
    }
    if let Some(header) = input.get(..progressive::HEADER) {
        if let Ok(r) = progressive::Reader::open(input, &hash(header)) {
            let _ = r.restore();
        }
    }
    let _ = proof::verify(input, &"0".repeat(64), 0..1, &[0, 0]);
    let raw = &input[..input.len().min(1 << 20) & !1];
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
    let pivot = pos % (raw.len() / 2);
    if pivot != 0 {
        let parts = [
            edit::Part {
                source: 0,
                first: pivot,
                end: raw.len() / 2,
            },
            edit::Part {
                source: 0,
                first: 0,
                end: pivot,
            },
        ];
        let (result, _) =
            edit::compose(layout.as_bytes(), std::slice::from_ref(&b), &parts).unwrap();
        let mut rotated = raw.to_vec();
        rotated.rotate_left(pivot * 2);
        assert_eq!(
            Bundle::open(&result, &hash(&result), None)
                .unwrap()
                .restore()
                .unwrap(),
            rotated
        );
        let warm = pack(layout.as_bytes(), &rotated, Some(&b)).unwrap();
        assert_eq!(
            Bundle::open(&warm, &hash(&warm), Some(&b))
                .unwrap()
                .restore()
                .unwrap(),
            rotated
        );
    }
    if flags & 31 == 8 && raw.len() <= 4096 {
        let (artifact, _) = optimise::choose(raw, ty, &Default::default()).unwrap();
        assert_eq!(
            qatq::checkpoint::native::decode_block(&artifact).unwrap().1,
            raw
        );
    }
    if flags & 2 != 0 {
        let start = pos % (raw.len() / 2);
        let range = start..(start + 5).min(raw.len() / 2);
        let (mut p, r) = proof::create(&b, range.clone(), &[5; 32]).unwrap();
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
