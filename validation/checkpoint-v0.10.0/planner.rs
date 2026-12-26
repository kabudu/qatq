//! Same-process, same-decoder layout comparison. Timings in nanoseconds.
use qatq::checkpoint::portable::living::{Sealed, paged::Paged};
use std::{path::Path, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&args[1]).unwrap();
    let dir = Path::new(&args[2]);
    let lp = Sealed::open(&dir.join("lp"), &args[3]).unwrap();
    let mut px = [
        Paged::open(&dir.join("prior"), &args[4]).unwrap(),
        Paged::open(&dir.join("current"), &args[5]).unwrap(),
        Paged::open(&dir.join("strict"), &args[6]).unwrap(),
    ];
    let streams = lp.geometry().layers.len() * 2;
    let tokens = lp.tokens();
    let stride = raw.len() / tokens / streams;
    let output = dir.join("copy");
    for round in 0..17 {
        for offset in 0..4 {
            let id = if round == 0 {
                offset
            } else {
                ((round - 1) / 2 + if round % 2 == 1 { offset } else { 3 - offset }) % 4
            };
            let now = Instant::now();
            if id == 0 {
                Sealed::open(&dir.join("lp"), &args[3])
                    .unwrap()
                    .restore_file(&output)
                    .unwrap();
            } else {
                Paged::open(
                    &dir.join(["lp", "prior", "current", "strict"][id]),
                    &args[id + 3],
                )
                .unwrap()
                .restore(&output, 1)
                .unwrap();
            }
            let mut row = vec![now.elapsed().as_nanos()];
            assert!(std::fs::read(&output).unwrap() == raw);
            std::fs::remove_file(&output).unwrap();
            for (start, len) in [
                (0, 8),
                (37, 13),
                (tokens - 4, 4),
                (tokens - 8, 8),
                (tokens - 16, 16),
                (tokens - 32, 32),
                (17, 7),
                (53, 19),
                (5, 7),
                (45, 10),
            ] {
                let now = Instant::now();
                let values: Vec<_> = (0..streams)
                    .map(|stream| {
                        if id == 0 {
                            lp.read_window(stream, start..start + len).unwrap()
                        } else {
                            px[id - 1]
                                .window(stream, start as u64..(start + len) as u64)
                                .unwrap()
                        }
                    })
                    .collect();
                row.push(now.elapsed().as_nanos());
                for (i, data) in values.iter().enumerate() {
                    let pos = (i * tokens + start) * stride;
                    assert_eq!(data.as_slice(), &raw[pos..pos + len * stride]);
                }
            }
            if id > 0 {
                let now = Instant::now();
                Paged::open(
                    &dir.join(["lp", "prior", "current", "strict"][id]),
                    &args[id + 3],
                )
                .unwrap()
                .restore(&output, 4)
                .unwrap();
                row.push(now.elapsed().as_nanos());
                assert!(std::fs::read(&output).unwrap() == raw);
                std::fs::remove_file(&output).unwrap();
            }
            if round > 0 {
                println!("[{round},{id},{row:?}]");
            }
        }
    }
}
