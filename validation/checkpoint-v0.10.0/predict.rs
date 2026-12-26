//! Feasibility only. Compare exact residuals with independently coded tiles.
use std::path::Path;
fn size(raw: &[u8]) -> usize {
    let mut split = Vec::with_capacity(raw.len());
    split.extend(raw.iter().step_by(2));
    split.extend(raw.iter().skip(1).step_by(2));
    let high = zstd::bulk::compress(&split[raw.len() / 2..], 1).unwrap();
    let joined = zstd::bulk::compress(&split, 1).unwrap();
    73 + raw.len().min(high.len() + raw.len() / 2).min(joined.len())
}
fn main() {
    for dir in std::env::args().skip(1) {
        let path = Path::new(&dir);
        let raw = std::fs::read(path.join("raw")).unwrap();
        let geometry: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("geometry")).unwrap()).unwrap();
        let stride = geometry["heads"].as_array().unwrap().len()
            * geometry["width"].as_u64().unwrap() as usize
            * 2;
        let streams = geometry["layers"].as_array().unwrap().len() * 2;
        let len = raw.len() / streams;
        let anchor_dir = dir.replace("README.md", "CHANGELOG.md");
        let anchor = Path::new(&anchor_dir);
        assert_eq!(
            std::fs::read(path.join("geometry")).unwrap(),
            std::fs::read(anchor.join("geometry")).unwrap()
        );
        let prior = std::fs::read(anchor.join("raw")).unwrap();
        let base_len = prior.len() / streams;
        let mut cross = 0;
        let mut direct = 0;
        let mut geometry_bytes = 0;
        let mut collective = 0;
        for (i, s) in raw.chunks_exact(len).enumerate() {
            for (j, tile) in s.chunks(256 * 1024).enumerate() {
                let baseline = size(tile);
                direct += baseline;
                let start = j * 256 * 1024;
                let available = base_len.saturating_sub(start).min(tile.len());
                let mut residual = tile.to_vec();
                for k in 0..available {
                    residual[k] ^= prior[i * base_len + start + k]
                }
                cross += baseline.min(4 + size(&residual));
                for k in 0..available {
                    residual[k] ^= prior[i * base_len + start + k]
                }
                assert_eq!(residual, tile);
                let mut best = baseline;
                for lag in [2, stride, 2 * geometry["width"].as_u64().unwrap() as usize] {
                    let mut diff = tile.to_vec();
                    for pos in lag..tile.len() {
                        diff[pos] ^= tile[pos - lag]
                    }
                    best = best.min(size(&diff));
                    for pos in lag..tile.len() {
                        diff[pos] ^= diff[pos - lag]
                    }
                    assert_eq!(diff, tile)
                }
                geometry_bytes += best;
                // Bounded same-kind lookback within a single capture. This probes
                // correlated streams, not a population of independent chat histories.
                let mut best = baseline;
                for back in [2, 4, 8] {
                    if i < back {
                        continue;
                    }
                    let offset = (i - back) * len + j * 256 * 1024;
                    let base = &raw[offset..offset + tile.len()];
                    let residual: Vec<u8> = tile.iter().zip(base).map(|(x, y)| x ^ y).collect();
                    best = best.min(4 + size(&residual));
                    assert!(
                        base.iter()
                            .zip(residual)
                            .map(|(x, y)| x ^ y)
                            .eq(tile.iter().copied())
                    )
                }
                collective += best;
            }
        }
        println!("{dir} {direct} {geometry_bytes} {collective} {cross}");
    }
}
