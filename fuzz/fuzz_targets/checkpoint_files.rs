#![no_main]
//! Use only harness-owned paths. No input bytes become filesystem names.
use libfuzzer_sys::fuzz_target;
use qatq::checkpoint::{archive::Archive, run_cli};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap()
    }
}
fn pin(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fuzz_target!(|bytes: &[u8]| {
    let Some((&mode, data)) = bytes.split_first() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("qatq-file-fuzz-{}", std::process::id()));
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&dir).unwrap();
    let _guard = Scratch(dir.clone());
    let path = |name: &str| dir.join(name).to_str().unwrap().to_owned();
    let input = path("input");
    let output = path("output");
    let store = path("store");
    let id = format!(
        r#"{{"model_sha256":"{}","runtime":"test","position_semantics":"absolute","kv_layout":"flat"}}"#,
        "0".repeat(64)
    );
    let mut raw = data[..data.len().min(65536) & !1].to_vec();
    if raw.is_empty() {
        raw.extend([0, 0])
    }
    let span = format!(
        r#"{{"name":"k","len":{},"first_token":0,"token_count":1,"dtype":"bf16"}}"#,
        raw.len()
    );
    let layout = format!(r#"{{"version":1,"identity":{id},"spans":[{span}]}}"#);
    let meta = path("meta");
    let result = match mode % 4 {
        0 => {
            let mut archive = b"QATQARC1".to_vec();
            archive.push(0);
            archive.extend(&raw);
            let mut index = if mode & 4 != 0 {
                data.to_vec()
            } else {
                let mut key = b"QATQ checkpoint block v1\0".to_vec();
                key.push(2);
                key.extend(&raw);
                format!(r#"{{"identity":{id},"objects":[{{"digest":"{}","dtype":"bf16","len":{},"offset":8,"encoded_len":{}}}],"snapshots":[{{"name":"s","blocks":[{{"span":{span},"object":0}}]}}]}}"#,pin(&key),raw.len(),raw.len()+1).into_bytes()
            };
            if mode & 8 != 0 && !index.is_empty() {
                let i = usize::from(raw[0]) % index.len();
                index[i] ^= raw[1]
            }
            if mode & 16 != 0 {
                archive[9] ^= 1
            }
            archive.extend(&index);
            archive.extend((index.len() as u64).to_le_bytes());
            archive.extend(Sha256::digest(&index));
            fs::write(&input, archive).unwrap();
            let result = run_cli(&[
                "archive".into(),
                "compact".into(),
                input,
                pin(&index),
                output.clone(),
                "s".into(),
            ]);
            if result.is_ok() {
                let file = fs::read(&output).unwrap();
                let sha = file[file.len() - 32..]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                Archive::open(output.as_ref(), &sha)
                    .unwrap()
                    .verify()
                    .unwrap();
            }
            result
        }
        1 => {
            fs::write(&input, &raw).unwrap();
            fs::write(
                &meta,
                if mode & 4 != 0 {
                    data
                } else {
                    layout.as_bytes()
                },
            )
            .unwrap();
            let mut args = vec![
                "portable".into(),
                "select".into(),
                meta.clone(),
                input.clone(),
                store.clone(),
                output.clone(),
            ];
            let mut base = Vec::new();
            if mode & 12 == 8 {
                let first = path("first");
                run_cli(&[
                    "pack".into(),
                    meta.clone(),
                    input.clone(),
                    store.clone(),
                    first.clone(),
                ])
                .unwrap();
                let sha = pin(&fs::read(&first).unwrap());
                base = vec!["--base".to_string(), first, sha];
                raw.rotate_left(2);
                fs::write(&input, &raw).unwrap();
                args.extend_from_slice(&base);
            }
            let result = run_cli(&args);
            if result.is_ok() {
                let file = fs::read(&output).unwrap();
                fs::write(&meta, id).unwrap();
                let restored = path("restored");
                let mut verify = vec![
                    "portable".into(),
                    "resolve".into(),
                    output.clone(),
                    pin(&file),
                    meta,
                    store,
                    restored.clone(),
                ];
                verify.extend(base);
                if mode & 4 == 0 {
                    run_cli(&verify).unwrap();
                    assert_eq!(fs::read(restored).unwrap(), raw);
                }
            }
            result
        }
        2 => {
            fs::write(&input, data).unwrap();
            fs::write(&meta, id).unwrap();
            fs::create_dir(&store).unwrap();
            run_cli(&[
                "portable".into(),
                "resolve".into(),
                input,
                pin(data),
                meta,
                store,
                output.clone(),
            ])
        }
        _ => {
            let file = qatq::checkpoint::portable::pack(layout.as_bytes(), &raw, None).unwrap();
            fs::write(&input, &file).unwrap();
            fs::write(&meta, layout).unwrap();
            let recipe = path("recipe");
            fs::write(&recipe, data).unwrap();
            run_cli(&[
                "portable".into(),
                "edit".into(),
                meta,
                recipe,
                output.clone(),
                input,
                pin(&file),
            ])
        }
    };
    assert_eq!(result.is_ok(), std::path::Path::new(&output).exists());
});
