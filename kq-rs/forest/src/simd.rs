//! AVX-512 lockstep traversal of [`Quant4`]: 16 rows per vector. A Node4 is
//! exactly one 32-bit gather lane, so each step is two gathers (nodes, bins),
//! a compare and a blend; rows that reached a leaf are masked off, and the
//! group exits as soon as all 16 have. Bit-exact: leaf values are added to
//! each row's f64 accumulator in tree order, as in the scalar engines.

use crate::engines::Quant4;
#[cfg(target_arch = "x86_64")]
use crate::engines::LEAF;

#[cfg(target_arch = "x86_64")]
/// Bins row stride: a dword gather at `feat` reads 4 bytes, so pad past nf.
fn stride(nf: usize) -> usize {
    (nf + 4).next_multiple_of(4)
}

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Quant4 {
    /// Tree-major over blocks of `B` rows (`B % 16 == 0`), AVX-512 lockstep.
    /// Falls back to the scalar lockstep engine without AVX-512F.
    pub fn predict_raw_avx512<const B: usize>(&self, x: &[f32], out: &mut [f64]) {
        assert!(B % 16 == 0);
        #[cfg(target_arch = "x86_64")]
        if available() {
            return unsafe { self.avx512_impl::<B>(x, out) };
        }
        self.predict_raw_lockstep::<B, 8>(x, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx512_impl<const B: usize>(&self, x: &[f32], out: &mut [f64]) {
        use std::arch::x86_64::*;
        let nf = self.nf;
        let st = stride(nf);
        let mut bins = vec![0u8; B * st + 4];
        let nt = self.roots.len();
        let lane = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let ff = _mm512_set1_epi32(0xff);
        let leafbit = _mm512_set1_epi32(LEAF as i32);
        let low7 = _mm512_set1_epi32(0x7f);
        let mut acc = [0f64; B];
        for (xb, ob) in x.chunks(B * nf).zip(out.chunks_mut(B)) {
            let n = ob.len();
            for (r, row) in xb.chunks_exact(nf).enumerate() {
                self.q.quantize_row(row, &mut bins[r * st..r * st + nf]);
            }
            acc[..n].fill(0.0);
            let groups = n.div_ceil(16);
            for t in 0..nt {
                let nodes = self.nodes.as_ptr().add(self.node_off[t] as usize) as *const i32;
                let leaves = self.leaves.as_ptr().add(self.leaf_off[t] as usize);
                let root = _mm512_set1_epi32(self.roots[t] as i32);
                let depth = self.depth[t];
                for g in 0..groups {
                    let valid: __mmask16 = if (g + 1) * 16 <= n { 0xffff } else { ((1u32 << (n - g * 16)) - 1) as __mmask16 };
                    let row_base = _mm512_mullo_epi32(_mm512_add_epi32(lane, _mm512_set1_epi32((g * 16) as i32)), _mm512_set1_epi32(st as i32));
                    let mut c = root;
                    let mut active = _mm512_mask_cmpeq_epi32_mask(valid, _mm512_and_si512(c, leafbit), _mm512_setzero_si512());
                    let mut d = 0;
                    while active != 0 && d < depth {
                        let idx = _mm512_and_si512(c, low7);
                        let node = _mm512_mask_i32gather_epi32::<4>(_mm512_setzero_si512(), active, idx, nodes);
                        let feat = _mm512_and_si512(node, ff);
                        let thr = _mm512_and_si512(_mm512_srli_epi32::<8>(node), ff);
                        let left = _mm512_and_si512(_mm512_srli_epi32::<16>(node), ff);
                        let right = _mm512_srli_epi32::<24>(node);
                        let addr = _mm512_add_epi32(row_base, feat);
                        let bin = _mm512_and_si512(
                            _mm512_mask_i32gather_epi32::<1>(_mm512_setzero_si512(), active, addr, bins.as_ptr() as *const i32),
                            ff,
                        );
                        let gt = _mm512_cmpgt_epi32_mask(bin, thr);
                        let next = _mm512_mask_blend_epi32(gt, left, right);
                        c = _mm512_mask_mov_epi32(c, active, next);
                        active = _mm512_mask_cmpeq_epi32_mask(active, _mm512_and_si512(c, leafbit), _mm512_setzero_si512());
                        d += 1;
                    }
                    let li = _mm512_and_si512(c, low7);
                    let a = acc.as_mut_ptr().add(g * 16);
                    let lo = _mm512_i32gather_pd::<8>(_mm512_castsi512_si256(li), leaves);
                    let hi = _mm512_i32gather_pd::<8>(_mm512_extracti64x4_epi64::<1>(li), leaves);
                    // rows past n accumulate garbage into acc slots that are never read
                    _mm512_storeu_pd(a, _mm512_add_pd(_mm512_loadu_pd(a), lo));
                    _mm512_storeu_pd(a.add(8), _mm512_add_pd(_mm512_loadu_pd(a.add(8)), hi));
                }
            }
            ob.copy_from_slice(&acc[..n]);
        }
    }
}
