use super::*;
fn map(ty: &str, len: usize) -> Vec<u8> {
    use serde_json::json;
    let spans: Vec<_> = (0..len)
        .step_by(1 << 20)
        .enumerate()
        .map(|(i, start)| {
            json!({
                "name":"k","first_token":i,"token_count":1,"len":(len-start).min(1<<20),"dtype":ty
            })
        })
        .collect();
    serde_json::to_vec(&json!({
        "version":1, "identity":{"runtime":"test","kv_layout":"le",
           "position_semantics":"absolute","model_sha256":"a".repeat(64)},
        "spans":spans
    }))
    .unwrap()
}
fn noise(n: usize) -> Vec<u8> {
    let mut s = 12345u32;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}
#[test]
fn exact_batch_and_composition() {
    for dtype in ["f16", "bf16"] {
        let a = noise(BLOCK * 2 + 2);
        let mut b = a.clone();
        b[211] ^= 1;
        let mut c = a.clone();
        c[107] ^= 8;
        let json = map(dtype, a.len());
        let (file, pin) = pack(&json, &[&a, &b, &c, &a]).unwrap();
        let archive = Archive::open(&file, &pin).unwrap();
        assert_eq!(archive.stats().predicted, 2);
        assert_eq!(archive.layout_json(), json);
        for jobs in [1, 2, 16] {
            let batch = archive.restore_many(&[3, 2, 0, 1, 1, 99], jobs).unwrap();
            assert_eq!(batch.blocks, 5);
            for (i, expected) in [&a, &c, &a, &b, &b].iter().enumerate() {
                assert_eq!(batch.outputs[i].as_ref().unwrap(), *expected)
            }
            assert!(batch.outputs[5].is_err());
        }
        assert_eq!(
            archive.restore_range(2, BLOCK - 2..BLOCK + 4).unwrap(),
            c[BLOCK - 2..BLOCK + 4]
        );
        for r in [0..1, 0..0, 2..usize::MAX, 1..4] {
            assert!(archive.restore_range(0, r).is_err())
        }
        let ab = archive.difference(0, 1).unwrap();
        let bc = archive.difference(1, 2).unwrap();
        let ac = ab.then(&bc).unwrap();
        assert_eq!(bc.decoded + ab.decoded, 0);
        assert_eq!(ac.apply(&json, &a).unwrap(), c);
        assert_eq!(ac.rebase(&ab).unwrap().apply(&json, &b).unwrap(), c);
        assert!(bc.then(&ab).is_err());
        assert!(ab.apply(&json, &c).is_err());
        assert!(ab.apply(b"wrong", &a).is_err());
        let (delta, p) = ac.invert().encode();
        assert_eq!(
            Delta::open(&delta, &p).unwrap().apply(&json, &c).unwrap(),
            a
        );
        for i in [0, 8, delta.len() - 1] {
            let mut bad = delta.clone();
            bad[i] ^= 1;
            assert!(Delta::open(&bad, &p).is_err());
        }
        for jobs in [0, 17] {
            assert!(archive.restore_many(&[0], jobs).is_err());
        }
        assert!(archive.restore_many(&[0; 17], 2).is_err());
    }
}
#[test]
fn isolate_payload_failure_and_reject_forged_extents() {
    let raw = noise(BLOCK);
    let mut b = raw.clone();
    b[1] ^= 1;
    let json = map("f16", raw.len());
    let other = vec![17; BLOCK];
    let (file, pin) = pack(&json, &[&raw, &b, &other]).unwrap();
    let a = Archive::open(&file, &pin).unwrap();
    let header = a.header_bytes;
    assert_eq!(header % 64, 0);
    assert!(a.difference(0, 2).unwrap().decoded > 0);
    let mut bad = file.clone();
    bad[header] ^= 4;
    let a = Archive::open(&bad, &pin).unwrap();
    let mut dst = vec![37; BLOCK];
    let mut healthy = vec![0; BLOCK];
    let results = a
        .restore_into(&mut [(1, &mut dst), (2, &mut healthy)], 4)
        .unwrap();
    assert!(results[0].is_err() && results[1].is_ok());
    assert_eq!(dst, vec![37; BLOCK]);
    assert_eq!(healthy, other);
    let batch = a.restore_many(&[0, 1, 2], 4).unwrap();
    assert!(batch.outputs[0].is_err() && batch.outputs[1].is_err());
    assert_eq!(batch.outputs[2].as_ref().unwrap(), &other);
    assert_eq!(Archive::open(&file, &pin).unwrap().restore(1).unwrap(), b);
    for n in [0, 7, 11, header - 1, header, file.len() - 1] {
        assert!(Archive::open(&file[..n], &pin).is_err())
    }
    assert!(Archive::open(&file, "bad").is_err());
    let mut trailing = file.clone();
    trailing.push(0);
    assert!(Archive::open(&trailing, &pin).is_err());
    for i in 0..header {
        let mut changed = file.clone();
        changed[i] ^= 0xff;
        assert!(Archive::open(&changed, &pin).is_err());
        if let Ok(a) = Archive::open(&changed, &digest(&changed[..header])) {
            let _ = a.restore_many(&[0, 1, 2], 1);
        }
    }
}
#[test]
fn dictionary_exact_and_malformed() {
    for ty in [TensorDType::F16, TensorDType::BF16] {
        let mut data = noise(64 * BLOCK);
        for (i, p) in data.chunks_exact_mut(2).enumerate() {
            p[1] = ((i * 337) % 1024 / 128 * 12) as u8 + (p[1] & 7);
        }
        let table = profile::Table::train(&data, ty).unwrap();
        for piece in data.chunks(BLOCK) {
            let encoded = table.encode(piece, 0);
            assert_eq!(table.decode(&encoded, piece.len()).unwrap(), piece);
            let mut trailing = encoded.clone();
            trailing.push(0);
            assert!(table.decode(&trailing, piece.len()).is_err());
            for n in [0, 3, piece.len() / 2, encoded.len() - 1] {
                assert!(table.decode(&encoded[..n], piece.len()).is_err());
            }
        }
        let json = map(
            if ty == TensorDType::F16 {
                "f16"
            } else {
                "bf16"
            },
            data.len(),
        );
        let (file, pin) = pack_trained(&json, &[&data], &data).unwrap();
        let archive = Archive::open(&file, &pin).unwrap();
        assert!(archive.stats().profiled > 0);
        assert_eq!(archive.restore(0).unwrap(), data);
        assert!(file.len() < pack(&json, &[&data]).unwrap().0.len());
        let mut bad = file.clone();
        bad[16 + json.len() + 12] = 255;
        assert!(Archive::open(&bad, &digest(&bad[..archive.header_bytes])).is_err());
    }
}
#[test]
fn every_word_and_small_tails() {
    let data: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for ty in ["f16", "bf16"] {
        for n in [2, 4, 62, 64, 66, BLOCK - 2, BLOCK, BLOCK + 2, data.len()] {
            let json = map(ty, n);
            let bytes = &data[..n];
            let (file, pin) = pack_trained(&json, &[bytes, bytes], bytes).unwrap();
            let archive = Archive::open(&file, &pin).unwrap();
            assert_eq!(archive.restore(1).unwrap(), bytes);
            assert_eq!(
                archive.restore_many(&[0, 1], 1).unwrap().blocks,
                n.div_ceil(BLOCK)
            );
            assert!(pack(&json, &[]).is_err());
            assert!(pack(&json, &[bytes; 17]).is_err());
            assert!(pack(&json, &[&[]]).is_err());
        }
    }
}
#[test]
fn hostile_re_pinned_deltas_and_profile_states() {
    let a = noise(BLOCK);
    let mut b = a.clone();
    b[0] ^= 3;
    let json = map("f16", BLOCK);
    let (file, pin) = pack(&json, &[&a, &b]).unwrap();
    let archive = Archive::open(&file, &pin).unwrap();
    let (bytes, _) = archive.difference(0, 1).unwrap().encode();
    let size = 12 + json.len() + 64;
    for n in [0u32, 1, (BLOCK + 1025) as u32, u32::MAX] {
        let mut bad = bytes.clone();
        bad[size..size + 4].copy_from_slice(&n.to_le_bytes());
        assert!(Delta::open(&bad, &digest(&bad)).is_err());
    }
    let mut bad = bytes.clone();
    bad[size + 4] ^= 1;
    assert!(Delta::open(&bad, &digest(&bad)).is_err());
    let mut bad = bytes.clone();
    bad.push(0);
    assert!(Delta::open(&bad, &digest(&bad)).is_err());
    let mut bad = bytes;
    bad[size - 1] ^= 1;
    assert!(
        Delta::open(&bad, &digest(&bad))
            .unwrap()
            .apply(&json, &a)
            .is_err()
    );
    let t = profile::Table::train(&a, TensorDType::F16).unwrap();
    let encoded = t.encode(&a[..2], 0);
    for state in [0u32, (1 << 23) + 1, 1 << 31, u32::MAX] {
        let mut bad = encoded.clone();
        let offset = bad.len() - 1 - 4;
        bad[offset..offset + 4].copy_from_slice(&state.to_le_bytes());
        assert!(t.decode(&bad, 2).is_err());
    }
    let mut bad = encoded;
    bad[0] = 4;
    assert!(t.decode(&bad, 2).is_err());
    assert!(t.decode(&bad, 1).is_err());
}

#[test]
fn reject_chained_or_cross_column_prediction() {
    let a = noise(2 * BLOCK);
    let mut b = a.clone();
    b[19] ^= 2;
    b[BLOCK + 31] ^= 4;
    let json = map("bf16", a.len());
    let (file, pin) = pack(&json, &[&a, &b]).unwrap();
    let archive = Archive::open(&file, &pin).unwrap();
    assert_eq!(archive.stats().predicted, 2);
    let first_delta = 16 + json.len() + 12 + 4 * 4 + 2 * 77;
    assert_eq!(file[first_delta], XOR);
    for parent in [0, 2, 3, 4, u32::MAX] {
        let mut bad = file.clone();
        bad[first_delta + 1..first_delta + 5].copy_from_slice(&parent.to_le_bytes());
        let new_pin = digest(&bad[..archive.header_bytes]);
        assert!(Archive::open(&bad, &new_pin).is_err());
    }
}
