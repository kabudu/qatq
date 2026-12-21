use qatq::checkpoint::portable::living::Sealed;
use std::{path::Path, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&args[3]).unwrap();
    let open = || Sealed::open(Path::new(&args[1]), &args[2]).unwrap();
    let file = open();
    let streams = file.geometry().layers.len() * 2;
    let size = raw.len() / streams;
    let stride = size / file.tokens();
    let mut all = vec![0; raw.len()];
    for _ in 0..4 {
        let start = Instant::now();
        let current = open();
        for (i, out) in all.chunks_exact_mut(size).enumerate() {
            current.restore_into(i, out).unwrap();
        }
        let full = start.elapsed().as_nanos();
        assert_eq!(all, raw);
        print!("{full}");
        for range in [0..8, 80..88, 0..file.tokens()] {
            let start = Instant::now();
            let chunks: Vec<_> = (0..streams)
                .map(|i| file.read_window(i, range.clone()).unwrap())
                .collect();
            let t = start.elapsed().as_nanos();
            for (data, expected) in chunks.iter().zip(raw.chunks_exact(size)) {
                assert_eq!(data, &expected[range.start * stride..range.end * stride]);
            }
            print!(" {t}");
        }
        println!();
    }
}
