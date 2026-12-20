use qatq::checkpoint::portable::living::Sealed;
use std::{path::Path, time::Instant};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let raw = std::fs::read(&args[3]).unwrap();
    let open = || {
        #[cfg(dictionary)]
        if args.len() > 4 {
            return Sealed::open_with_dictionary(path, &args[2], Path::new(&args[4])).unwrap();
        }
        Sealed::open(path, &args[2]).unwrap()
    };
    let n = open().geometry().layers.len() * 2;
    let mut out = vec![0; raw.len()];
    for _ in 0..4 {
        let start = Instant::now();
        let file = open();
        for (i, b) in out.chunks_exact_mut(raw.len() / n).enumerate() {
            file.restore_into(i, b).unwrap()
        }
        let ns = start.elapsed().as_nanos();
        assert_eq!(out, raw);
        println!("{ns}");
    }
}
