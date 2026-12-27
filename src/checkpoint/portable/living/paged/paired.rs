//! Two independent FIPS 180-4 SHA-256 streams on the same core.
//! Interleave as many full blocks as both inputs have available. The
//! unequal suffix and padding use RustCrypto's ordinary compression function.
use std::arch::aarch64::*;

pub(super) fn digests(a: &[u8], b: &[u8]) -> Option<[[u8; 32]; 2]> {
    // A tile has at most BLOCK decoded bytes plus its codec tag on disk.
    // The local cap also bounds conversion to a bit count for padding.
    if a.len().min(b.len()) < 1024
        || a.len().max(b.len()) > super::BLOCK + 1
        || !std::arch::is_aarch64_feature_detected!("sha2")
    {
        return None;
    }
    // SAFETY: Runtime SHA2 detection on little-endian Linux AArch64.
    Some(unsafe { dual(a, b) })
}

// SHA-256 initial state and round constants, FIPS 180-4 sections 5.3.3 and 4.2.2.
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const K: [[u32; 4]; 16] = [
    [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5],
    [0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5],
    [0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3],
    [0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174],
    [0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc],
    [0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da],
    [0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7],
    [0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967],
    [0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13],
    [0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85],
    [0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3],
    [0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070],
    [0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5],
    [0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3],
    [0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208],
    [0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2],
];
type V = uint32x4_t;
#[target_feature(enable = "sha2")]
unsafe fn dual(a: &[u8], b: &[u8]) -> [[u8; 32]; 2] {
    let count = a.len().min(b.len()) / 64;
    // SAFETY: Each load accesses exactly four initialized words within IV.
    let mut x = unsafe { [vld1q_u32(IV.as_ptr()), vld1q_u32(IV[4..].as_ptr())] };
    let mut y = x;
    for (p, q) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0) {
        let save_x = x;
        let save_y = y;
        macro_rules! load {
            ($block:expr) => {{
                let parts = $block.as_chunks::<16>().0;
                let words: [V; 4] = std::array::from_fn(|i| {
                    // SAFETY: Each part contains exactly 16 readable bytes.
                    let v = unsafe { vld1q_u8(parts[i].as_ptr()) };
                    vreinterpretq_u32_u8(vrev32q_u8(v))
                });
                words
            }};
        }
        let mut u = load!(p);
        let mut v = load!(q);
        // Each instruction group advances four standard SHA-256 rounds.
        // The two states share only constants. Expand each schedule in a
        // four-vector ring until the final four groups no longer need it.
        macro_rules! step {
            ($r:literal, $i:literal $(, $j:literal, $k:literal, $l:literal)?) => {{
                // SAFETY: Each constant group is four initialized words.
                let constant = unsafe { vld1q_u32(K[$r].as_ptr()) };
                let t = vaddq_u32(u[$i], constant);
                let w = vaddq_u32(v[$i], constant);
                x = [vsha256hq_u32(x[0], x[1], t), vsha256h2q_u32(x[1], x[0], t)];
                y = [vsha256hq_u32(y[0], y[1], w), vsha256h2q_u32(y[1], y[0], w)];
                $(
                    u[$i] = vsha256su1q_u32(vsha256su0q_u32(u[$i], u[$j]), u[$k], u[$l]);
                    v[$i] = vsha256su1q_u32(vsha256su0q_u32(v[$i], v[$j]), v[$k], v[$l]);
                )?
            }};
        }
        step!(0, 0, 1, 2, 3);
        step!(1, 1, 2, 3, 0);
        step!(2, 2, 3, 0, 1);
        step!(3, 3, 0, 1, 2);
        step!(4, 0, 1, 2, 3);
        step!(5, 1, 2, 3, 0);
        step!(6, 2, 3, 0, 1);
        step!(7, 3, 0, 1, 2);
        step!(8, 0, 1, 2, 3);
        step!(9, 1, 2, 3, 0);
        step!(10, 2, 3, 0, 1);
        step!(11, 3, 0, 1, 2);
        step!(12, 0);
        step!(13, 1);
        step!(14, 2);
        step!(15, 3);
        for i in 0..2 {
            x[i] = vaddq_u32(x[i], save_x[i]);
            y[i] = vaddq_u32(y[i], save_y[i]);
        }
    }
    let mut result = [[0; 32]; 2];
    for ((state, msg), out) in [(x, a), (y, b)].into_iter().zip(&mut result) {
        let mut words = [0u32; 8];
        // SAFETY: Non-overlapping destinations of four words each.
        unsafe {
            vst1q_u32(words.as_mut_ptr(), state[0]);
            vst1q_u32(words[4..].as_mut_ptr(), state[1]);
        }
        let (blocks, tail) = msg[count * 64..].as_chunks::<64>();
        sha2::block_api::compress256(&mut words, blocks);
        let mut pad = [[0u8; 64]; 2];
        pad[0][..tail.len()].copy_from_slice(tail);
        pad[0][tail.len()] = 0x80;
        let last = usize::from(tail.len() >= 56);
        pad[last][56..].copy_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
        sha2::block_api::compress256(&mut words, &pad[..=last]);
        for (dst, word) in out.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn compare(a: &[u8], b: &[u8]) {
        let expected: [[u8; 32]; 2] = [Sha256::digest(a).into(), Sha256::digest(b).into()];
        assert_eq!(digests(a, b), Some(expected));
        assert_eq!(digests(b, a), Some([expected[1], expected[0]]));
    }

    #[test]
    fn short_and_unsupported_pairs_fall_back() {
        let large = [0; 4096];
        let oversized = vec![0; super::super::BLOCK + 2];
        assert_eq!(digests(&large, &oversized), None);
        assert_eq!(digests(&oversized, &large), None);
        for n in [0, 1, 55, 56, 63, 64, 1023] {
            assert_eq!(digests(&large[..n], &large), None);
            assert_eq!(digests(&large, &large[..n]), None);
        }
        if !std::arch::is_aarch64_feature_detected!("sha2") {
            assert!(digests(&large, &large).is_none());
        }
    }

    #[test]
    fn compare_every_tail_alignment_and_unequal_suffix() {
        if !std::arch::is_aarch64_feature_detected!("sha2") {
            assert!(
                std::env::var_os("QATQ_TEST_REQUIRE_ARM_SHA2").is_none(),
                "native ARM CI requires SHA2 to exercise paired verification"
            );
            return;
        }
        let mut data = vec![0; super::super::BLOCK + 32];
        getrandom::fill(&mut data).unwrap();
        for tail in 0..64 {
            for offset in 0..16 {
                compare(
                    &data[offset..offset + 1024 + tail],
                    &data[17..17 + 2048 + 63 - tail],
                );
            }
        }
        let max = super::super::BLOCK + 1;
        compare(&data[3..max + 3], &data[1..max + 1]);
        compare(&data[1..1025], &data[..max]);
        compare(&[0; 1024], &[255; 1024]);
    }

    #[test]
    fn both_payloads_and_frames_are_authenticated_before_decode() {
        use super::super::{Tile, commitment};
        let make = |value| {
            let raw = vec![value; 4096];
            let mut bytes = vec![0];
            bytes.extend_from_slice(&raw);
            Tile {
                len: raw.len(),
                raw: commitment(b'D', &raw),
                encoded: commitment(b'E', &bytes),
                bytes,
            }
        };
        let mut small = make(5);
        small.bytes.truncate(1023);
        small.len = 1022;
        small.encoded = commitment(b'E', &small.bytes);
        small.raw = commitment(b'D', &small.bytes[1..]);
        assert!(small.validate_pair(make(7)).is_ok());
        for bad in 0..2 {
            for pos in [0, 63, 64, 4095, 4096] {
                let mut pair = [make(5), make(7)];
                pair[bad].bytes[pos] ^= 1;
                let [a, b] = pair;
                assert!(a.validate_pair(b).is_err());
            }
            let mut pair = [make(5), make(7)];
            pair[bad].bytes[0] = 1;
            pair[bad].encoded = commitment(b'E', &pair[bad].bytes);
            let [a, b] = pair;
            assert!(a.validate_pair(b).is_err());
        }
    }
}
