use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};
fn main() {
    for file in std::env::args().skip(1) {
        // This diagnostic is restricted to the four pinned release fixtures.
        use std::io::Read;
        let pin = include_str!("../captures.txt")
            .lines()
            .find_map(|l| {
                let mut words = l.split_whitespace();
                (format!("{}/base", words.next()?) == file && file.contains("README"))
                    .then(|| words.last().unwrap())
            })
            .expect("expected a reference capture");
        let mut b = Vec::new();
        std::fs::File::open(&file)
            .unwrap()
            .take(65 << 20)
            .read_to_end(&mut b)
            .unwrap();
        assert!(b.len() >= 16 && &b[..8] == b"QATQLP01");
        let word = |i| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        assert!(word(8) <= 16384 && word(12) <= 4096);
        let header = 16 + word(8);
        let n = word(12);
        assert!(header + 72 * n <= b.len());
        assert_eq!(
            Sha256::digest(&b[..header + 72 * n])
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            pin
        );
        let mut z = zstd::bulk::Decompressor::new().unwrap();
        for round in 0..8 {
            let mut ns = [0u128; 4];
            let mut at = header + 72 * n;
            for i in 0..n {
                let offset = header + i * 72;
                let len = word(offset + 4);
                assert!(len >= 2 && len <= 1048577 && at + len <= b.len());
                let bytes = &b[at..at + len];
                at += len;
                let t = Instant::now();
                let encoded = Sha256::digest(black_box(bytes));
                ns[0] += t.elapsed().as_nanos();
                assert_eq!(encoded[..], b[offset + 8..offset + 40]);
                let t = Instant::now();
                let split = match bytes[0] {
                    1 => {
                        let frame = &bytes[1..];
                        let size = zstd::zstd_safe::get_frame_content_size(frame)
                            .unwrap()
                            .unwrap() as usize;
                        assert!(size <= 1048576 && size % 2 == 0);
                        assert_eq!(
                            zstd::zstd_safe::find_frame_compressed_size(frame).unwrap(),
                            frame.len()
                        );
                        z.decompress(frame, size).unwrap()
                    }
                    0 => bytes[1..].to_vec(),
                    _ => panic!(),
                };
                ns[1] += t.elapsed().as_nanos();
                let t = Instant::now();
                let raw = if bytes[0] == 1 {
                    let (a, b) = split.split_at(split.len() / 2);
                    let mut y = vec![0; split.len()];
                    for ((pair, &x), &v) in y.chunks_exact_mut(2).zip(a).zip(b) {
                        pair[0] = x;
                        pair[1] = v
                    }
                    y
                } else {
                    split
                };
                ns[2] += t.elapsed().as_nanos();
                let t = Instant::now();
                let decoded = Sha256::digest(black_box(&raw));
                ns[3] += t.elapsed().as_nanos();
                assert_eq!(decoded[..], b[offset + 40..offset + 72]);
            }
            if round > 0 {
                println!("{} {} {} {} {}", file, ns[0], ns[1], ns[2], ns[3]);
            }
        }
    }
}
