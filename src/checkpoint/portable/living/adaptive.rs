use super::*;
use std::io::Seek;
/// Both sizes include framing. Each format requires one trusted SHA-256 pin.
#[derive(Debug)]
pub struct Selection {
    pub pin: String,
    pub sealed_bytes: u64,
    pub portable_bytes: u64,
}
impl Selection {
    pub fn is_portable(&self) -> bool {
        self.portable_bytes <= self.sealed_bytes
    }
}
impl Snapshot<'_> {
    /// Compare a sealed generation against an actual standalone PB01 and
    /// atomically publish the smaller file. Ties use PB01. Only for dense,
    /// zero-based llama row caches with absolute positions and model hash
    /// identity. Retain the expected geometry separately with the pin.
    pub fn seal_adaptive_llama(&self, path: &Path) -> Fallible<Selection> {
        let g = self.geometry();
        let n = self
            .tokens()
            .checked_mul(self.stride)
            .ok_or("stream overflow")?;
        let count = self.m.streams.len();
        if !is_digest(&g.identity)
            || count == 0
            || n > super::super::MAX_RAW / count
            || !g.layers.iter().copied().eq(0..g.layers.len() as u32)
            || !g.heads.iter().copied().eq(0..g.heads.len() as u32)
        {
            return Err("expected dense llama layout up to 64 MiB".into());
        }
        let dtype = match g.dtype {
            Precision::F16 => "f16",
            Precision::Bf16 => "bf16",
        };
        let tokens = self.tokens();
        let spans=(0..count).map(|j|format!(r#"{{"name":"kv{j}","first_token":0,"token_count":{tokens},"len":{n},"dtype":"{dtype}"}}"#)).collect::<Vec<_>>().join(",");
        let layout = format!(
            r#"{{"version":1,"identity":{{"runtime":"llama","kv_layout":"row","position_semantics":"absolute","model_sha256":"{}"}},"spans":[{spans}]}}"#,
            g.identity
        );
        let mut result = Selection {
            pin: String::new(),
            sealed_bytes: 0,
            portable_bytes: 0,
        };
        write_staged(path, false, |f| {
            let mut raw = Vec::with_capacity(count * n);
            result.pin = self.freeze(f, Some(&mut raw))?;
            let pb = super::super::pack(layout.as_bytes(), &raw, None)?;
            result.sealed_bytes = f.metadata().map_err(err)?.len();
            result.portable_bytes = pb.len() as u64;
            if result.is_portable() {
                result.pin = digest(&pb);
                f.set_len(0).map_err(err)?;
                f.rewind().map_err(err)?;
                f.write_all(&pb).map_err(err)?;
            }
            Ok(())
        })?;
        Ok(result)
    }
}
