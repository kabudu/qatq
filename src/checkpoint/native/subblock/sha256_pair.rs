//! Interleave two independent SHA-256 chains on AArch64.
//! Initial state and round constants are from FIPS 180-4.

use sha2::{Digest, Sha256, block_api::compress256};
use std::arch::aarch64::*;
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[target_feature(enable = "sha2")]
unsafe fn compress_pair(left: &[[u8; 64]], right: &[[u8; 64]]) -> [[u32; 8]; 2] {
    let mut states = [IV; 2];
    // SAFETY: the state arrays contain eight words, each message block has 64
    // bytes, and each round reads four words within the 64-entry table.
    unsafe {
        let mut la = vld1q_u32(states[0].as_ptr());
        let mut lb = vld1q_u32(states[0].as_ptr().add(4));
        let mut ra = la;
        let mut rb = lb;
        macro_rules! rounds {
            ($ls:expr, $rs:expr, $i:expr) => {{
                let k = vld1q_u32(K.as_ptr().add($i));
                let lw = vaddq_u32($ls, k);
                let rw = vaddq_u32($rs, k);
                let lp = la;
                let rp = ra;
                la = vsha256hq_u32(lp, lb, lw);
                ra = vsha256hq_u32(rp, rb, rw);
                lb = vsha256h2q_u32(lb, lp, lw);
                rb = vsha256h2q_u32(rb, rp, rw);
            }};
        }
        macro_rules! schedule {
            ($s0:ident, $s1:ident, $s2:ident, $s3:ident) => {
                $s0 = vsha256su1q_u32(vsha256su0q_u32($s0, $s1), $s2, $s3)
            };
        }
        for (left, right) in left.iter().zip(right) {
            let mut l0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(left.as_ptr())));
            let mut l1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(left.as_ptr().add(16))));
            let mut l2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(left.as_ptr().add(32))));
            let mut l3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(left.as_ptr().add(48))));
            let mut r0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(right.as_ptr())));
            let mut r1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(right.as_ptr().add(16))));
            let mut r2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(right.as_ptr().add(32))));
            let mut r3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(right.as_ptr().add(48))));
            let (old_la, old_lb, old_ra, old_rb) = (la, lb, ra, rb);
            rounds!(l0, r0, 0);
            rounds!(l1, r1, 4);
            rounds!(l2, r2, 8);
            rounds!(l3, r3, 12);
            for base in [16, 32, 48] {
                schedule!(l0, l1, l2, l3);
                schedule!(r0, r1, r2, r3);
                rounds!(l0, r0, base);
                schedule!(l1, l2, l3, l0);
                schedule!(r1, r2, r3, r0);
                rounds!(l1, r1, base + 4);
                schedule!(l2, l3, l0, l1);
                schedule!(r2, r3, r0, r1);
                rounds!(l2, r2, base + 8);
                schedule!(l3, l0, l1, l2);
                schedule!(r3, r0, r1, r2);
                rounds!(l3, r3, base + 12);
            }
            la = vaddq_u32(la, old_la);
            lb = vaddq_u32(lb, old_lb);
            ra = vaddq_u32(ra, old_ra);
            rb = vaddq_u32(rb, old_rb);
        }
        vst1q_u32(states[0].as_mut_ptr(), la);
        vst1q_u32(states[0].as_mut_ptr().add(4), lb);
        vst1q_u32(states[1].as_mut_ptr(), ra);
        vst1q_u32(states[1].as_mut_ptr().add(4), rb);
    }
    states
}

pub(super) fn hash_pair(left: &[u8], right: &[u8]) -> [[u8; 32]; 2] {
    if left.len().min(right.len()) < 1024 || !std::arch::is_aarch64_feature_detected!("sha2") {
        return [Sha256::digest(left).into(), Sha256::digest(right).into()];
    }
    let (lb, lt) = left.as_chunks::<64>();
    let (rb, rt) = right.as_chunks::<64>();
    let common = lb.len().min(rb.len());
    // SAFETY: the CPU feature was detected above. Both inputs are full blocks.
    let [left_h, right_h] = unsafe { compress_pair(&lb[..common], &rb[..common]) };
    fn finish(mut state: [u32; 8], blocks: &[[u8; 64]], tail: &[u8], length: usize) -> [u8; 32] {
        if !blocks.is_empty() {
            compress256(&mut state, blocks);
        }
        let mut pad = [[0; 64]; 2];
        pad[0][..tail.len()].copy_from_slice(tail);
        pad[0][tail.len()] = 0x80;
        let last = usize::from(tail.len() >= 56);
        pad[last][56..].copy_from_slice(&((length as u64).wrapping_mul(8)).to_be_bytes());
        compress256(&mut state, &pad[..=last]);
        let mut bytes = [0; 32];
        for (out, word) in bytes.chunks_exact_mut(4).zip(state) {
            out.copy_from_slice(&word.to_be_bytes());
        }
        bytes
    }
    [
        finish(left_h, &lb[common..], lt, left.len()),
        finish(right_h, &rb[common..], rt, right.len()),
    ]
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_digests_match_sha2_at_block_and_padding_boundaries() {
        let left: Vec<_> = (0..17000).map(|i| (i * 3) as u8).collect();
        let right: Vec<_> = (0..17000).map(|i| (i * 13) as u8).collect();
        let sizes = [
            0, 1, 56, 63, 64, 1023, 1024, 1025, 1079, 1080, 1087, 1088, 3120, 7024, 16000, 16383,
            16384,
        ];
        for a in sizes {
            for b in sizes {
                let expected: [[u8; 32]; 2] = [
                    Sha256::digest(&left[..a]).into(),
                    Sha256::digest(&right[..b]).into(),
                ];
                assert_eq!(hash_pair(&left[..a], &right[..b]), expected);
            }
        }
    }
}
