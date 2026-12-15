// Exercise the maximum combined input, distinct records and caller-owned buffers.
use qatq::checkpoint::portable::collective::{Archive, pack};
fn main() {
    let mut s = 173u32;
    let mut data = vec![vec![0u8; 16 << 20]; 16];
    for byte in data.iter_mut().flatten() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *byte = s as u8;
    }
    let refs: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let spans = (0..16)
        .map(|i| {
            format!(
                r#"{{"name":"k","first_token":{i},"token_count":1,"len":1048576,"dtype":"f16"}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let json = format!(
        r#"{{"version":1,"identity":{{"model_sha256":"{}","runtime":"stress","kv_layout":"le","position_semantics":"absolute"}},"spans":[{}]}}"#,
        "b".repeat(64),
        spans
    );
    let (file, pin) = pack(json.as_bytes(), &refs).unwrap();
    let archive = Archive::open(&file, &pin).unwrap();
    assert_eq!(archive.stats().unique_blocks, 4096);
    let mut outputs = vec![vec![0u8; 16 << 20]; 16];
    let mut dst = outputs
        .iter_mut()
        .enumerate()
        .map(|(i, v)| (i, v.as_mut_slice()))
        .collect::<Vec<_>>();
    assert!(
        archive
            .restore_into(&mut dst, 16)
            .unwrap()
            .into_iter()
            .all(|r| r.is_ok())
    );
    assert_eq!(outputs, data);
    println!(
        "{} raw bytes, {} encoded with pin, {} unique records",
        16 << 24,
        file.len() + 32,
        archive.stats().unique_blocks
    );
}
