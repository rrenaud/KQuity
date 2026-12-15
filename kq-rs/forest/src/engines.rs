//! Runtime inference engines over a parsed [`Forest`]. All of them are
//! bit-exact with LightGBM: same split semantics, f64 leaf sums in tree order.

use crate::model::{f32_floor, normalize, Forest, MissingType, Result, Error, K_ZERO_THRESHOLD};

/// Node order within a tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// LightGBM's order (split order: node i is the i-th split made).
    Native,
    /// Depth-first, hotter child (more training rows) first: the likely path
    /// through a tree is a run of consecutive nodes, like profile-guided code layout.
    HotDfs,
    /// Breadth-first (top levels of every tree share the first cache lines).
    Bfs,
}

/// Internal-node permutation for a tree: `perm[new] = old`.
pub fn node_order(t: &crate::model::Tree, order: Order) -> Vec<usize> {
    let n = t.num_internal();
    match order {
        Order::Native => (0..n).collect(),
        Order::HotDfs => {
            let mut out = Vec::with_capacity(n);
            let mut stack = vec![0i32];
            while let Some(c) = stack.pop() {
                if c < 0 {
                    continue;
                }
                let i = c as usize;
                out.push(i);
                let (l, r) = (t.left[i], t.right[i]);
                let (hot, cold) = if t.count(l) >= t.count(r) { (l, r) } else { (r, l) };
                stack.push(cold);
                stack.push(hot);
            }
            out
        }
        Order::Bfs => {
            let mut out = Vec::with_capacity(n);
            let mut q = std::collections::VecDeque::from([0i32]);
            while let Some(c) = q.pop_front() {
                if c < 0 {
                    continue;
                }
                let i = c as usize;
                out.push(i);
                q.push_back(t.left[i]);
                q.push_back(t.right[i]);
            }
            out
        }
    }
}

// ---------------------------------------------------------------- reference

/// Straight port of LightGBM's `Tree::Predict` / `NumericalDecision` on the
/// parsed arrays (f64 compare, all missing types). The correctness baseline.
pub struct Reference<'a> {
    pub f: &'a Forest,
}

impl Reference<'_> {
    pub fn predict_raw_row(&self, x: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for t in &self.f.trees {
            if t.num_internal() == 0 {
                s += t.leaf_value[0];
                continue;
            }
            let mut n = 0i32;
            while n >= 0 {
                let i = n as usize;
                let raw = x[t.split_feature[i] as usize] as f64;
                // dense row -> sparse pairs drops |x| <= kZeroThreshold (NaN kept)
                let mut v = if raw.abs() > K_ZERO_THRESHOLD || raw.is_nan() { raw } else { 0.0 };
                let mt = t.missing_type(i);
                if v.is_nan() && mt != MissingType::NaN {
                    v = 0.0;
                }
                let is_missing = (mt == MissingType::Zero && v.abs() <= K_ZERO_THRESHOLD) || (mt == MissingType::NaN && v.is_nan());
                let go_left = if is_missing { t.default_left(i) } else { v <= t.threshold[i] };
                n = if go_left { t.left[i] } else { t.right[i] };
            }
            s += t.leaf_value[!n as usize];
        }
        s
    }
}

// ---------------------------------------------------------------- wide (f32 thresholds)

/// 16-byte node, f32 threshold pre-rounded with [`f32_floor`]; children index a
/// single array spanning all trees (>= 0), or a leaf in the global leaf array (< 0).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct WideNode {
    pub thr: f32,
    pub feat: u32,
    /// `[le, gt]`: child taken when `x <= thr`, and when `x > thr`.
    pub child: [i32; 2],
}

/// Any-size models; f32 compares straight on the (normalized) input row.
pub struct Wide {
    pub nodes: Vec<WideNode>,
    pub leaves: Vec<f64>,
    /// Root ref per tree (an internal index, or a leaf for single-leaf trees).
    pub roots: Vec<i32>,
    pub nf: usize,
}

impl Wide {
    pub fn new(f: &Forest, order: Order) -> Result<Self> {
        if !f.all_missing_none() {
            return Err(Error("fast engines need missing_type=None on every split".into()));
        }
        let mut nodes = Vec::with_capacity(f.num_nodes());
        let mut leaves = Vec::new();
        let mut roots = Vec::new();
        for t in &f.trees {
            let lbase = leaves.len() as i32;
            leaves.extend_from_slice(&t.leaf_value);
            if t.num_internal() == 0 {
                roots.push(!lbase);
                continue;
            }
            let perm = node_order(t, order);
            let mut inv = vec![0usize; perm.len()];
            for (new, &old) in perm.iter().enumerate() {
                inv[old] = new;
            }
            let base = nodes.len() as i32;
            let map = |c: i32| if c >= 0 { base + inv[c as usize] as i32 } else { !(lbase + !c) };
            roots.push(base);
            for &old in &perm {
                nodes.push(WideNode {
                    thr: f32_floor(t.threshold[old]),
                    feat: t.split_feature[old],
                    child: [map(t.left[old]), map(t.right[old])],
                });
            }
        }
        Ok(Wide { nodes, leaves, roots, nf: f.num_features })
    }

    #[inline]
    pub fn predict_raw_row(&self, x: &[f32], buf: &mut [f32]) -> f64 {
        for (b, &v) in buf.iter_mut().zip(x) {
            *b = normalize(v);
        }
        let mut s = 0.0f64;
        for &root in &self.roots {
            let mut c = root;
            while c >= 0 {
                let n = unsafe { self.nodes.get_unchecked(c as usize) };
                let v = unsafe { *buf.get_unchecked(n.feat as usize) };
                c = n.child[(v > n.thr) as usize];
            }
            s += unsafe { *self.leaves.get_unchecked(!c as usize) };
        }
        s
    }

    pub fn predict_raw(&self, x: &[f32], out: &mut [f64]) {
        let mut buf = vec![0f32; self.nf];
        for (row, o) in x.chunks_exact(self.nf).zip(out.iter_mut()) {
            *o = self.predict_raw_row(row, &mut buf);
        }
    }
}

// ---------------------------------------------------------------- quantized 4-byte nodes

/// Per-feature quantizer: `bin(x) = #{u in U_f : u < x}` over the sorted,
/// deduplicated f32-floored thresholds `U_f` of feature `f`, so that
/// `x <= t_k` iff `bin(x) <= k` exactly. Bins fit a u8 when every feature has
/// at most 255 distinct thresholds.
pub struct Quantizer {
    pub cuts: Vec<Vec<f32>>,
}

impl Quantizer {
    pub fn new(f: &Forest) -> Self {
        let mut cuts = vec![Vec::new(); f.num_features];
        for t in &f.trees {
            for i in 0..t.num_internal() {
                cuts[t.split_feature[i] as usize].push(f32_floor(t.threshold[i]));
            }
        }
        for c in &mut cuts {
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            c.dedup();
        }
        Quantizer { cuts }
    }

    pub fn max_cuts(&self) -> usize {
        self.cuts.iter().map(|c| c.len()).max().unwrap_or(0)
    }

    /// Index of a split's threshold within its feature's cut list.
    pub fn thr_index(&self, feat: usize, thr: f64) -> usize {
        let v = f32_floor(thr);
        self.cuts[feat].binary_search_by(|u| u.partial_cmp(&v).unwrap()).unwrap()
    }

    #[inline]
    pub fn quantize_row(&self, x: &[f32], out: &mut [u8]) {
        for ((o, &raw), c) in out.iter_mut().zip(x).zip(&self.cuts) {
            let v = normalize(raw);
            *o = if c.len() <= 16 {
                // branch-free count for short cut lists
                c.iter().map(|&u| (u < v) as u8).sum()
            } else {
                c.partition_point(|&u| u < v) as u8
            };
        }
    }
}

/// 4 bytes: feature, threshold bin, and two 8-bit child refs (`< 128`: internal
/// node within the tree, `>= 128`: leaf `ref - 128`). 99 internal nodes per
/// 100-leaf tree is 396 bytes; the whole 100-tree forest is ~40 KB, inside L1d.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(4))]
pub struct Node4 {
    pub feat: u8,
    pub thr: u8,
    pub child: [u8; 2],
}

pub const LEAF: u8 = 0x80;

pub struct Quant4 {
    pub q: Quantizer,
    /// All trees' nodes; tree `t` starts at `node_off[t]`. One padding node at the end.
    pub nodes: Vec<Node4>,
    pub node_off: Vec<u32>,
    pub leaves: Vec<f64>,
    pub leaf_off: Vec<u32>,
    /// Root ref per tree (0, or LEAF for single-leaf trees).
    pub roots: Vec<u8>,
    pub depth: Vec<u8>,
    pub nf: usize,
}

impl Quant4 {
    /// Fails if a tree has > 128 internal nodes or leaves, or a feature > 255 cuts.
    pub fn new(f: &Forest, order: Order) -> Result<Self> {
        if !f.all_missing_none() {
            return Err(Error("fast engines need missing_type=None on every split".into()));
        }
        let q = Quantizer::new(f);
        if q.max_cuts() > 255 {
            return Err(Error(format!("a feature has {} thresholds (> 255)", q.max_cuts())));
        }
        if f.num_features > 256 {
            return Err(Error("more than 256 features".into()));
        }
        let mut e = Quant4 {
            q, nodes: Vec::new(), node_off: Vec::new(), leaves: Vec::new(), leaf_off: Vec::new(),
            roots: Vec::new(), depth: Vec::new(), nf: f.num_features,
        };
        for t in &f.trees {
            if t.num_internal() > 128 || t.num_leaves() > 128 {
                return Err(Error("tree too large for 8-bit node refs".into()));
            }
            e.node_off.push(e.nodes.len() as u32);
            e.leaf_off.push(e.leaves.len() as u32);
            e.leaves.extend_from_slice(&t.leaf_value);
            e.depth.push(t.max_depth() as u8);
            if t.num_internal() == 0 {
                e.roots.push(LEAF);
                continue;
            }
            e.roots.push(0);
            let perm = node_order(t, order);
            let mut inv = vec![0u8; perm.len()];
            for (new, &old) in perm.iter().enumerate() {
                inv[old] = new as u8;
            }
            let map = |c: i32| if c >= 0 { inv[c as usize] } else { LEAF | (!c as u8) };
            for &old in &perm {
                let feat = t.split_feature[old] as usize;
                e.nodes.push(Node4 {
                    feat: feat as u8,
                    thr: e.q.thr_index(feat, t.threshold[old]) as u8,
                    child: [map(t.left[old]), map(t.right[old])],
                });
            }
        }
        e.nodes.push(Node4::default()); // so masked lockstep reads stay in bounds
        e.nodes.extend(std::iter::repeat(Node4::default()).take(128));
        Ok(e)
    }

    pub fn bytes(&self) -> (usize, usize) {
        (self.nodes.len() * 4, self.leaves.len() * 8)
    }

    #[inline(always)]
    fn walk(&self, t: usize, bins: &[u8]) -> f64 {
        let nodes = unsafe { self.nodes.as_ptr().add(*self.node_off.get_unchecked(t) as usize) };
        let mut c = unsafe { *self.roots.get_unchecked(t) };
        while c & LEAF == 0 {
            let n = unsafe { *nodes.add(c as usize) };
            let b = unsafe { *bins.get_unchecked(n.feat as usize) };
            c = n.child[(b > n.thr) as usize];
        }
        unsafe { *self.leaves.get_unchecked(*self.leaf_off.get_unchecked(t) as usize + (c & !LEAF) as usize) }
    }

    /// Row-major: quantize a row, walk every tree.
    pub fn predict_raw(&self, x: &[f32], out: &mut [f64]) {
        let mut bins = vec![0u8; self.nf];
        let nt = self.roots.len();
        for (row, o) in x.chunks_exact(self.nf).zip(out.iter_mut()) {
            self.q.quantize_row(row, &mut bins);
            let mut s = 0.0;
            for t in 0..nt {
                s += self.walk(t, &bins);
            }
            *o = s;
        }
    }

    /// Tree-major over blocks of `B` rows: quantize the block, then for each tree
    /// walk all rows of the block. One tree's 400 bytes and its branch history
    /// stay hot while it is applied to many rows. Sums stay in tree order per row.
    pub fn predict_raw_blocked<const B: usize>(&self, x: &[f32], out: &mut [f64]) {
        let nf = self.nf;
        let mut bins = vec![0u8; B * nf];
        let nt = self.roots.len();
        for (xb, ob) in x.chunks(B * nf).zip(out.chunks_mut(B)) {
            let n = ob.len();
            for (r, row) in xb.chunks_exact(nf).enumerate() {
                self.q.quantize_row(row, &mut bins[r * nf..(r + 1) * nf]);
            }
            ob.fill(0.0);
            for t in 0..nt {
                for r in 0..n {
                    ob[r] += self.walk(t, &bins[r * nf..(r + 1) * nf]);
                }
            }
        }
    }

    /// Tree-major, `K` rows walked in lockstep for the tree's max depth with no
    /// data-dependent branches (a finished row keeps its leaf ref via a select).
    /// Trades ~50% extra node visits (max depth vs. mean depth) for zero
    /// mispredictions and K independent load chains in flight.
    pub fn predict_raw_lockstep<const B: usize, const K: usize>(&self, x: &[f32], out: &mut [f64]) {
        self.lockstep::<B, K, false>(x, out)
    }

    /// Lockstep that leaves a group early once all its rows reached leaves.
    pub fn predict_raw_lockstep_early<const B: usize, const K: usize>(&self, x: &[f32], out: &mut [f64]) {
        self.lockstep::<B, K, true>(x, out)
    }

    fn lockstep<const B: usize, const K: usize, const EARLY: bool>(&self, x: &[f32], out: &mut [f64]) {
        assert!(B % K == 0);
        let nf = self.nf;
        let mut bins = vec![0u8; B * nf];
        let nt = self.roots.len();
        for (xb, ob) in x.chunks(B * nf).zip(out.chunks_mut(B)) {
            let n = ob.len();
            for (r, row) in xb.chunks_exact(nf).enumerate() {
                self.q.quantize_row(row, &mut bins[r * nf..(r + 1) * nf]);
            }
            // rows past n read zero bins and are never stored
            for b in bins[n * nf..].iter_mut() {
                *b = 0;
            }
            let mut acc = [0f64; B];
            for t in 0..nt {
                let nodes = unsafe { self.nodes.as_ptr().add(self.node_off[t] as usize) };
                let leaves = unsafe { self.leaves.as_ptr().add(self.leaf_off[t] as usize) };
                let root = self.roots[t];
                let depth = self.depth[t] as usize;
                let mut g = 0;
                while g < n {
                    let mut c = [root; K];
                    for d in 0..depth {
                        // EARLY: stop once all K rows sit on leaves (one well-predicted branch per level)
                        if EARLY && d >= 4 && c.iter().fold(LEAF, |a, &ck| a & ck) != 0 {
                            break;
                        }
                        for k in 0..K {
                            let ck = c[k];
                            let nd = unsafe { *nodes.add((ck & !LEAF) as usize) };
                            let b = unsafe { *bins.get_unchecked((g + k) * nf + nd.feat as usize) };
                            let next = nd.child[(b > nd.thr) as usize];
                            c[k] = if ck & LEAF != 0 { ck } else { next };
                        }
                    }
                    for k in 0..K {
                        acc[g + k] += unsafe { *leaves.add((c[k] & !LEAF) as usize) };
                    }
                    g += K;
                }
            }
            ob.copy_from_slice(&acc[..n]);
        }
    }
}
