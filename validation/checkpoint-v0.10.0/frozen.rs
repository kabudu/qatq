//! Link once per decoder revision. Parent serializes all trials via stdin.
#[cfg(lp)]
use qatq::checkpoint::portable::living::Sealed;
#[cfg(not(lp))]
use qatq::checkpoint::portable::living::paged::Paged;
use std::{io::BufRead, path::Path, time::Instant};

fn main() {
    let a: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let path = Path::new(&a[2]);
    let pin = &a[3];
    let out = path.with_file_name(format!("staged-output-{}", std::process::id()));
    #[cfg(lp)]
    let reader = Sealed::open(path, pin).unwrap();
    #[cfg(not(lp))]
    let mut reader = Paged::open(path, pin).unwrap();
    let streams = 2 * reader.geometry().layers.len();
    let tokens = reader.tokens() as usize;
    assert!(tokens >= 72);
    let stride = raw.len() / streams / tokens;
    for line in std::io::stdin().lock().lines() {
        let op = line.unwrap();
        let mut row = vec![];
        if op == "fresh" {
            for (lo, hi) in [(0, 8), (37, 50), (tokens - 32, tokens)] {
                let start = Instant::now();
                #[cfg(lp)]
                let fresh = Sealed::open(path, pin).unwrap();
                #[cfg(not(lp))]
                let mut fresh = Paged::open(path, pin).unwrap();
                for attempt in 0..3 {
                    let start = if attempt == 0 { start } else { Instant::now() };
                    let prefix: Vec<_> = (0..streams)
                        .map(|i| {
                            #[cfg(lp)]
                            let bytes = fresh.read_window(i, lo..hi).unwrap();
                            #[cfg(not(lp))]
                            let bytes = fresh.window(i, lo as u64..hi as u64).unwrap();
                            bytes
                        })
                        .collect();
                    row.push(start.elapsed().as_nanos());
                    for (i, data) in prefix.iter().enumerate() {
                        let pos = (i * tokens + lo) * stride;
                        assert_eq!(data.as_slice(), &raw[pos..pos + (hi - lo) * stride]);
                    }
                }
            }
        } else {
            assert!(op == "mixed" || op == "full");
            let start = Instant::now();
            #[cfg(lp)]
            Sealed::open(path, pin).unwrap().restore_file(&out).unwrap();
            #[cfg(not(lp))]
            Paged::open(path, pin).unwrap().restore(&out, 1).unwrap();
            row.push(start.elapsed().as_nanos());
            assert!(std::fs::read(&out).unwrap() == raw);
            std::fs::remove_file(&out).unwrap();
        }
        if op == "mixed" {
            for (lo, hi) in [(0, 8), (37, 50), (tokens - 32, tokens), (17, 24), (53, 72)] {
                let start = Instant::now();
                let windows: Vec<_> = (0..streams)
                    .map(|stream| {
                        #[cfg(lp)]
                        let bytes = reader.read_window(stream, lo..hi).unwrap();
                        #[cfg(not(lp))]
                        let bytes = reader.window(stream, lo as u64..hi as u64).unwrap();
                        bytes
                    })
                    .collect();
                row.push(start.elapsed().as_nanos());
                for (i, data) in windows.iter().enumerate() {
                    let pos = (i * tokens + lo) * stride;
                    assert_eq!(data.as_slice(), &raw[pos..pos + (hi - lo) * stride]);
                }
            }
        }
        println!("{row:?}");
    }
}
