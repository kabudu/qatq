#![no_main]
//! Only harness-generated digest names enter the private scratch store.
use libfuzzer_sys::fuzz_target;
use qatq::checkpoint::portable::living::{Geometry, Mode, Policy, Precision, Store, Transform};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

fn pin(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap()
    }
}
fuzz_target!(|bytes: &[u8]| {
    let Some((&mode, input)) = bytes.split_first() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!(
        "qatq-living-fuzz-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&dir).unwrap();
    let _guard = Dir(dir.clone());
    fs::write(dir.join("QATQLG01"), []).unwrap();
    let mut store = Store::open(&dir).unwrap();
    let data = &input[..input.len().min(65536)];
    if mode == 255 && data.len() >= 8 {
        let raw = &data[..data.len().min(2048) & !1];
        let shape = Geometry {
            identity: pin(raw),
            dtype: Precision::Bf16,
            layers: vec![2, 8],
            heads: vec![0],
            width: 1,
        };
        let mut y = raw.to_vec();
        y[0] ^= 1;
        let p = store
            .append_with(
                None,
                &shape,
                &[raw, raw, &y, &y],
                1024,
                Some(Policy::default()),
            )
            .unwrap();
        let snap = store.snapshot(&p.pin).unwrap();
        let sealed = dir.join("window");
        let trusted = snap.seal(&sealed).unwrap();
        let f = qatq::checkpoint::portable::living::Sealed::open(&sealed, &trusted).unwrap();
        let start = usize::from(data[0]) % f.tokens();
        let end = start + 1 + usize::from(data[1]) % (f.tokens() - start);
        assert_eq!(f.read_window(2, start..end).unwrap(), y[2 * start..2 * end]);
        assert!(f.read_window(0, start..start).is_err());
        drop(f);
        fs::remove_file(sealed).unwrap();
        let q = snap.replace(0, 0, &[13, 14]).unwrap();
        let mut out = vec![0; raw.len()];
        store
            .snapshot(&q.pin)
            .unwrap()
            .restore_into(2, &mut out)
            .unwrap();
        assert_eq!(out, y);
        let head = snap.prefix(raw.len() / 4).unwrap();
        let spec = Transform {
            layers: vec![8],
            heads: vec![0],
            tile_rows: 1024,
            mode: Mode::Reuse,
        };
        let short = store
            .snapshot(&head.pin)
            .unwrap()
            .transform(&store, spec)
            .unwrap();
        store.collect().unwrap();
        let mut dst = vec![0; raw.len() / 4 * 2];
        store
            .snapshot(&short.pin)
            .unwrap()
            .restore_into(0, &mut dst)
            .unwrap();
        assert_eq!(dst, y[..dst.len()]);
        return;
    }
    let mut payload = vec![mode % 10];
    payload.extend_from_slice(data);
    let id = pin(&payload);
    let rows = (data.len() / 2).max(1);
    let raw = pin(data);
    let tile = format!(r#"{{"rows":{rows},"object":"{id}","raw":"{raw}"}}"#);
    let mut meta=format!(r#"{{"format":"QATQLG01","geometry":{{"identity":"{id}","layers":[0],"heads":[0],"width":1,"dtype":"F16"}},"pages":[[],[]],"tokens":{rows},"streams":[[{tile}],[{tile}]]}}"#).into_bytes();
    if mode & 128 != 0 && data.len() <= 2048 {
        let page = format!("[{}]", vec![tile.as_str(); 32].join(","));
        let page_id = pin(page.as_bytes());
        fs::write(dir.join(format!("b-{page_id}")), page).unwrap();
        meta=format!(r#"{{"format":"QATQLG01","geometry":{{"identity":"{id}","layers":[0],"heads":[0],"width":1,"dtype":"Bf16"}},"pages":[["{page_id}"],["{page_id}"]],"tokens":{},"streams":[[],[]]}}"#,rows*32).into_bytes();
    }
    if mode & 32 != 0 {
        meta = data.to_vec()
    } else if mode & 64 != 0 && data.len() >= 3 {
        let at = u16::from_le_bytes([data[0], data[1]]) as usize % meta.len();
        meta[at] ^= data[2];
    }
    fs::write(dir.join(format!("b-{id}")), payload).unwrap();
    let generation = pin(&meta);
    fs::write(dir.join(format!("g-{generation}")), meta).unwrap();
    if let Ok(s) = store.snapshot(&generation) {
        let mut out = vec![
            23u8;
            rows * 2
                * if mode & 128 != 0 && data.len() <= 2048 {
                    32
                } else {
                    1
                }
        ];
        if s.restore_into(0, &mut out).is_err() {
            assert!(out.iter().all(|b| *b == 23))
        } else if mode & 224 == 0 {
            assert_eq!(out, data)
        }
    }
});
