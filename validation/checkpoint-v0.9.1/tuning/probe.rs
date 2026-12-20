use std::{io::Write, time::Instant};
use zstd::zstd_safe::{CParameter as P, Strategy};
fn main() {
    for path in std::env::args().skip(1) {
        let raw = std::fs::read(format!("{path}/raw")).unwrap();
        let dict = std::fs::read(format!("{path}/reviewed/training.qdict"))
            .or_else(|_| std::fs::read(format!("{path}/tuned/reference/training.qdict")))
            .unwrap();
        let cols = if path.contains("phi") { 1024 } else { 128 };
        let streams = if cols == 1024 { 64 } else { 48 };
        let mut splits = vec![];
        for stream in raw.chunks(raw.len() / streams) {
            for b in stream.chunks(128 * cols * 2) {
                let split: Vec<_> = b
                    .iter()
                    .step_by(2)
                    .chain(b.iter().skip(1).step_by(2))
                    .copied()
                    .collect();
                splits.push(split);
            }
        }
        let train = std::fs::read(format!("{}/raw", path.replace("README", "CHANGELOG"))).unwrap();
        let hi: Vec<_> = train.iter().skip(1).step_by(2).copied().collect();
        let samples: Vec<_> = hi
            .chunks(2048)
            .step_by(hi.len().div_ceil(2048 * 4096))
            .collect();
        let focused = zstd::dict::from_samples(&samples, 8192).unwrap();
        let mut z = zstd::bulk::Decompressor::new().unwrap();
        let mut zd = zstd::bulk::Decompressor::with_dictionary(&dict).unwrap();
        let mut zh = zstd::bulk::Decompressor::with_dictionary(&focused).unwrap();
        for variant in 0..10 {
            let t = Instant::now();
            let mut enc = vec![];
            for split in &splits {
                let mut e = zstd::stream::write::Encoder::with_dictionary(
                    Vec::new(),
                    if variant == 1 { 6 } else { 1 },
                    if variant >= 8 {
                        &focused
                    } else if variant >= 5 {
                        &dict
                    } else {
                        &[]
                    },
                )
                .unwrap();
                e.set_pledged_src_size(Some(split.len() as u64)).unwrap();
                if [3, 4, 6, 7, 9].contains(&variant) {
                    e.set_parameter(P::Strategy(Strategy::ZSTD_fast)).unwrap();
                    e.set_parameter(P::MinMatch(7)).unwrap();
                }
                if [4, 7].contains(&variant) {
                    e.set_parameter(P::TargetLength(256)).unwrap();
                }
                let n = split.len() / 2;
                e.write_all(&split[..n]).unwrap();
                if variant > 1 {
                    e.flush().unwrap()
                }
                e.write_all(&split[n..]).unwrap();
                enc.push(e.finish().unwrap());
            }
            let encode = t.elapsed().as_millis();
            let len = enc.iter().map(Vec::len).sum::<usize>();
            let dec = if variant >= 8 {
                &mut zh
            } else if variant >= 5 {
                &mut zd
            } else {
                &mut z
            };
            let mut ns = vec![];
            for _ in 0..7 {
                let t = Instant::now();
                for (x, y) in enc.iter().zip(&splits) {
                    assert_eq!(dec.decompress(x, y.len()).unwrap(), *y)
                }
                ns.push(t.elapsed().as_micros());
            }
            ns.sort();
            println!("{} {} {} {} {}", path, variant, len, encode, ns[3]);
        }
    }
}
