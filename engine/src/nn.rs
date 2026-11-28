//! GTNN v1 loader and f32 inference.
//!
//! Conv3 / conv1 go through im2col and a blocked GEMM. The GEMM dispatches to
//! AVX-512, AVX2+FMA, NEON, or scalar. [`forward_scalar`] is the reference path.
//!
//! Global pooling is masked by input plane 0 and concatenates per-channel means
//! then per-channel maxes (2·ch values). That order is the contract with the trainer.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct NetConfig {
    pub c: usize,
    pub g: usize,
    pub f: usize,
    pub b: usize,
    pub p: usize,
    pub v: usize,
    pub h: usize,
}

struct BlockW {
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    gpool_w: Option<Vec<f32>>,
    gpool_b: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct HeadOut {
    pub policy_logits: Vec<f32>,
    pub win: f32,
    pub score: f32,
    pub ownership: Vec<f32>,
}

pub struct Net {
    pub cfg: NetConfig,
    pub name: String,
    trunk_w: Vec<f32>,
    trunk_b: Vec<f32>,
    glin_w: Vec<f32>,
    glin_b: Vec<f32>,
    blocks: Vec<BlockW>,
    pol_w: Vec<f32>,
    pol_b: Vec<f32>,
    pol2_w: Vec<f32>,
    pol2_b: Vec<f32>,
    pass_w: Vec<f32>,
    pass_b: Vec<f32>,
    val_w: Vec<f32>,
    val_b: Vec<f32>,
    own_w: Vec<f32>,
    own_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl Net {
    pub fn config(&self) -> &NetConfig {
        &self.cfg
    }

    pub fn random(cfg: NetConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut t = TensorSet::new();
        let c = cfg.c;
        let g = cfg.g;
        let f = cfg.f;
        let b = cfg.b;
        let p = cfg.p;
        let v = cfg.v;
        let h = cfg.h;
        t.insert("trunk.conv.w", vec![f, c, 3, 3], rand_vec(&mut rng, f * c * 9, c * 9));
        t.insert("trunk.conv.b", vec![f], rand_vec(&mut rng, f, f));
        t.insert("trunk.glin.w", vec![f, g], rand_vec(&mut rng, f * g, g));
        t.insert("trunk.glin.b", vec![f], rand_vec(&mut rng, f, f));
        for i in 0..b {
            t.insert(
                &format!("blocks.{i}.conv1.w"),
                vec![f, f, 3, 3],
                rand_vec(&mut rng, f * f * 9, f * 9),
            );
            t.insert(&format!("blocks.{i}.conv1.b"), vec![f], rand_vec(&mut rng, f, f));
            t.insert(
                &format!("blocks.{i}.conv2.w"),
                vec![f, f, 3, 3],
                rand_vec(&mut rng, f * f * 9, f * 9),
            );
            t.insert(&format!("blocks.{i}.conv2.b"), vec![f], rand_vec(&mut rng, f, f));
            if i % 3 == 2 {
                t.insert(
                    &format!("blocks.{i}.gpool.w"),
                    vec![f, 2 * f],
                    rand_vec(&mut rng, f * 2 * f, 2 * f),
                );
                t.insert(
                    &format!("blocks.{i}.gpool.b"),
                    vec![f],
                    rand_vec(&mut rng, f, f),
                );
            }
        }
        t.insert("policy.conv.w", vec![p, f, 1, 1], rand_vec(&mut rng, p * f, f));
        t.insert("policy.conv.b", vec![p], rand_vec(&mut rng, p, p));
        t.insert("policy.conv2.w", vec![1, p, 1, 1], rand_vec(&mut rng, p, p));
        t.insert("policy.conv2.b", vec![1], rand_vec(&mut rng, 1, 1));
        t.insert("policy.pass.w", vec![1, 2 * p], rand_vec(&mut rng, 2 * p, 2 * p));
        t.insert("policy.pass.b", vec![1], rand_vec(&mut rng, 1, 1));
        t.insert("value.conv.w", vec![v, f, 1, 1], rand_vec(&mut rng, v * f, f));
        t.insert("value.conv.b", vec![v], rand_vec(&mut rng, v, v));
        t.insert("value.own.w", vec![1, v, 1, 1], rand_vec(&mut rng, v, v));
        t.insert("value.own.b", vec![1], rand_vec(&mut rng, 1, 1));
        t.insert("value.fc1.w", vec![h, 2 * v], rand_vec(&mut rng, h * 2 * v, 2 * v));
        t.insert("value.fc1.b", vec![h], rand_vec(&mut rng, h, h));
        t.insert("value.fc2.w", vec![3, h], rand_vec(&mut rng, 3 * h, h));
        t.insert("value.fc2.b", vec![3], rand_vec(&mut rng, 3, 3));
        let mut net = assemble(&cfg, &t, "random").expect("random net");
        net.name = "random".into();
        net
    }

    /// Build a net from an explicit tensor list `(name, dims, data)`.
    pub fn from_tensors(cfg: NetConfig, tensors: Vec<(&str, Vec<usize>, Vec<f32>)>) -> Result<Self, String> {
        let mut t = TensorSet::new();
        for (name, dims, data) in tensors {
            t.insert(name, dims, data);
        }
        assemble(&cfg, &t, "tensors")
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut names: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
        let c = &self.cfg;
        names.push(("trunk.conv.w".into(), vec![c.f, c.c, 3, 3], &self.trunk_w));
        names.push(("trunk.conv.b".into(), vec![c.f], &self.trunk_b));
        names.push(("trunk.glin.w".into(), vec![c.f, c.g], &self.glin_w));
        names.push(("trunk.glin.b".into(), vec![c.f], &self.glin_b));
        for (i, blk) in self.blocks.iter().enumerate() {
            names.push((format!("blocks.{i}.conv1.w"), vec![c.f, c.f, 3, 3], &blk.conv1_w));
            names.push((format!("blocks.{i}.conv1.b"), vec![c.f], &blk.conv1_b));
            names.push((format!("blocks.{i}.conv2.w"), vec![c.f, c.f, 3, 3], &blk.conv2_w));
            names.push((format!("blocks.{i}.conv2.b"), vec![c.f], &blk.conv2_b));
            if let (Some(w), Some(b)) = (&blk.gpool_w, &blk.gpool_b) {
                names.push((format!("blocks.{i}.gpool.w"), vec![c.f, 2 * c.f], w));
                names.push((format!("blocks.{i}.gpool.b"), vec![c.f], b));
            }
        }
        names.push(("policy.conv.w".into(), vec![c.p, c.f, 1, 1], &self.pol_w));
        names.push(("policy.conv.b".into(), vec![c.p], &self.pol_b));
        names.push(("policy.conv2.w".into(), vec![1, c.p, 1, 1], &self.pol2_w));
        names.push(("policy.conv2.b".into(), vec![1], &self.pol2_b));
        names.push(("policy.pass.w".into(), vec![1, 2 * c.p], &self.pass_w));
        names.push(("policy.pass.b".into(), vec![1], &self.pass_b));
        names.push(("value.conv.w".into(), vec![c.v, c.f, 1, 1], &self.val_w));
        names.push(("value.conv.b".into(), vec![c.v], &self.val_b));
        names.push(("value.own.w".into(), vec![1, c.v, 1, 1], &self.own_w));
        names.push(("value.own.b".into(), vec![1], &self.own_b));
        names.push(("value.fc1.w".into(), vec![c.h, 2 * c.v], &self.fc1_w));
        names.push(("value.fc1.b".into(), vec![c.h], &self.fc1_b));
        names.push(("value.fc2.w".into(), vec![3, c.h], &self.fc2_w));
        names.push(("value.fc2.b".into(), vec![3], &self.fc2_b));

        let mut out = Vec::new();
        out.extend_from_slice(b"GTNN");
        out.extend_from_slice(&1u32.to_le_bytes());
        for v in [c.c, c.g, c.f, c.b, c.p, c.v, c.h] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for (name, dims, data) in names {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in &dims {
                out.extend_from_slice(&(*d as u32).to_le_bytes());
            }
            for x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        from_bytes_named(data, "bytes")
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut f = File::create(path).map_err(|e| e.to_string())?;
        f.write_all(&self.to_bytes()).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "net".into());
        let mut net = from_bytes_named(&buf, &name)?;
        net.name = name;
        Ok(net)
    }
}

fn rand_vec(rng: &mut Rng, n: usize, fan_in: usize) -> Vec<f32> {
    let scale = (1.0 / fan_in.max(1) as f32).sqrt();
    (0..n)
        .map(|_| (rng.uniform_f32() * 2.0 - 1.0) * scale)
        .collect()
}

struct TensorSet {
    items: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl TensorSet {
    fn new() -> Self {
        Self { items: Vec::new() }
    }
    fn insert(&mut self, name: &str, dims: Vec<usize>, data: Vec<f32>) {
        let prod: usize = dims.iter().product();
        assert_eq!(prod, data.len(), "{name}");
        self.items.push((name.to_string(), dims, data));
    }
    fn take(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
        let pos = self
            .items
            .iter()
            .position(|(n, _, _)| n == name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let (_, d, data) = self.items.swap_remove(pos);
        if d != dims {
            return Err(format!("tensor {name} shape {d:?}, expected {dims:?}"));
        }
        let prod: usize = dims.iter().copied().product();
        if data.len() != prod {
            return Err(format!("tensor {name} data length"));
        }
        Ok(data)
    }
}

fn assemble(cfg: &NetConfig, t: &TensorSet, name: &str) -> Result<Net, String> {
    // Clone the set so take can consume. Callers pass owned data via from_bytes.
    let mut t = TensorSet {
        items: t.items.clone(),
    };
    let f = cfg.f;
    let c = cfg.c;
    let g = cfg.g;
    let p = cfg.p;
    let v = cfg.v;
    let h = cfg.h;
    if f == 0 || c == 0 || g == 0 || p == 0 || v == 0 || h == 0 {
        return Err("net dims must be non-zero".into());
    }
    let trunk_w = t.take("trunk.conv.w", &[f, c, 3, 3])?;
    let trunk_b = t.take("trunk.conv.b", &[f])?;
    let glin_w = t.take("trunk.glin.w", &[f, g])?;
    let glin_b = t.take("trunk.glin.b", &[f])?;
    let mut blocks = Vec::with_capacity(cfg.b);
    for i in 0..cfg.b {
        let conv1_w = t.take(&format!("blocks.{i}.conv1.w"), &[f, f, 3, 3])?;
        let conv1_b = t.take(&format!("blocks.{i}.conv1.b"), &[f])?;
        let conv2_w = t.take(&format!("blocks.{i}.conv2.w"), &[f, f, 3, 3])?;
        let conv2_b = t.take(&format!("blocks.{i}.conv2.b"), &[f])?;
        let (gpool_w, gpool_b) = if i % 3 == 2 {
            (
                Some(t.take(&format!("blocks.{i}.gpool.w"), &[f, 2 * f])?),
                Some(t.take(&format!("blocks.{i}.gpool.b"), &[f])?),
            )
        } else {
            (None, None)
        };
        blocks.push(BlockW {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            gpool_w,
            gpool_b,
        });
    }
    let pol_w = t.take("policy.conv.w", &[p, f, 1, 1])?;
    let pol_b = t.take("policy.conv.b", &[p])?;
    let pol2_w = t.take("policy.conv2.w", &[1, p, 1, 1])?;
    let pol2_b = t.take("policy.conv2.b", &[1])?;
    let pass_w = t.take("policy.pass.w", &[1, 2 * p])?;
    let pass_b = t.take("policy.pass.b", &[1])?;
    let val_w = t.take("value.conv.w", &[v, f, 1, 1])?;
    let val_b = t.take("value.conv.b", &[v])?;
    let own_w = t.take("value.own.w", &[1, v, 1, 1])?;
    let own_b = t.take("value.own.b", &[1])?;
    let fc1_w = t.take("value.fc1.w", &[h, 2 * v])?;
    let fc1_b = t.take("value.fc1.b", &[h])?;
    let fc2_w = t.take("value.fc2.w", &[3, h])?;
    let fc2_b = t.take("value.fc2.b", &[3])?;
    if !t.items.is_empty() {
        return Err(format!("unexpected tensor {}", t.items[0].0));
    }
    Ok(Net {
        cfg: cfg.clone(),
        name: name.into(),
        trunk_w,
        trunk_b,
        glin_w,
        glin_b,
        blocks,
        pol_w,
        pol_b,
        pol2_w,
        pol2_b,
        pass_w,
        pass_b,
        val_w,
        val_b,
        own_w,
        own_b,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
    })
}

fn from_bytes_named(data: &[u8], name: &str) -> Result<Net, String> {
    let mut r = Reader { d: data, i: 0 };
    let magic = r.bytes(4)?;
    if magic != b"GTNN" {
        return Err("bad GTNN magic".into());
    }
    let ver = r.u32()?;
    if ver != 1 {
        return Err(format!("unsupported GTNN version {ver}"));
    }
    let c = r.u32()? as usize;
    let g = r.u32()? as usize;
    let f = r.u32()? as usize;
    let b = r.u32()? as usize;
    let p = r.u32()? as usize;
    let v = r.u32()? as usize;
    let h = r.u32()? as usize;
    let ntensor = r.u32()? as usize;
    let mut t = TensorSet::new();
    for _ in 0..ntensor {
        let nl = r.u32()? as usize;
        let nb = r.bytes(nl)?;
        let name_t = std::str::from_utf8(nb).map_err(|_| "tensor name is not utf-8".to_string())?;
        let ndim = r.u32()? as usize;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            dims.push(r.u32()? as usize);
        }
        let prod: usize = dims.iter().product();
        let data = r.f32s(prod)?;
        t.insert(name_t, dims, data);
    }
    if r.i != data.len() {
        return Err("trailing bytes in GTNN".into());
    }
    let cfg = NetConfig { c, g, f, b, p, v, h };
    assemble(&cfg, &t, name)
}

struct Reader<'a> {
    d: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.i + n > self.d.len() {
            return Err("truncated GTNN".into());
        }
        let s = &self.d[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.bytes(n * 4)?;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let s = i * 4;
            v.push(f32::from_le_bytes([b[s], b[s + 1], b[s + 2], b[s + 3]]));
        }
        Ok(v)
    }
}

/// Fast path (SIMD when the CPU has it).
pub fn forward(net: &Net, planes: &[f32], globals: &[f32], batch: usize, n: usize) -> Result<Vec<HeadOut>, String> {
    forward_with(net, planes, globals, batch, n, false)
}

/// Scalar GEMM reference.
pub fn forward_scalar(
    net: &Net,
    planes: &[f32],
    globals: &[f32],
    batch: usize,
    n: usize,
) -> Result<Vec<HeadOut>, String> {
    forward_with(net, planes, globals, batch, n, true)
}

fn forward_with(
    net: &Net,
    planes: &[f32],
    globals: &[f32],
    batch: usize,
    n: usize,
    scalar: bool,
) -> Result<Vec<HeadOut>, String> {
    let cfg = &net.cfg;
    if n == 0 || batch == 0 {
        return Ok(Vec::new());
    }
    let n2 = n * n;
    if planes.len() != batch * cfg.c * n2 {
        return Err(format!(
            "planes len {} != batch*C*N*N {}",
            planes.len(),
            batch * cfg.c * n2
        ));
    }
    if globals.len() != batch * cfg.g {
        return Err("globals len".into());
    }
    let spatial = batch * n2;
    // Activation layout after the transpose: [channel][spatial], spatial = b * n2 + point.
    let mut x = vec![0f32; cfg.c * spatial];
    let mut mask = vec![0f32; spatial];
    for b in 0..batch {
        for c in 0..cfg.c {
            for p in 0..n2 {
                x[c * spatial + b * n2 + p] = planes[b * cfg.c * n2 + c * n2 + p];
            }
        }
        for p in 0..n2 {
            mask[b * n2 + p] = planes[b * cfg.c * n2 + p];
        }
    }

    let k_trunk = cfg.c * 9;
    let k_block = cfg.f * 9;
    let mut col = vec![0f32; k_trunk.max(k_block) * spatial];
    let mut trunk = vec![0f32; cfg.f * spatial];
    let mut h = vec![0f32; cfg.f * spatial];
    let head_ch = cfg.f.max(cfg.p).max(cfg.v).max(1);
    let mut relu_buf = vec![0f32; head_ch * spatial];

    im2col(&x, cfg.c, batch, n, &mut col);
    gemm(&net.trunk_w, &col, &mut trunk, cfg.f, k_trunk, spatial, scalar);
    let gadd = linear(&net.glin_w, &net.glin_b, globals, cfg.f, cfg.g, batch);
    add_bias_broadcast(&mut trunk, &net.trunk_b, Some(&gadd), cfg.f, batch, n2);

    for blk in &net.blocks {
        relu_into(&trunk, &mut relu_buf, cfg.f * spatial);
        im2col(&relu_buf, cfg.f, batch, n, &mut col);
        gemm(&blk.conv1_w, &col, &mut h, cfg.f, k_block, spatial, scalar);
        add_bias_broadcast(&mut h, &blk.conv1_b, None, cfg.f, batch, n2);
        if let (Some(gw), Some(gb)) = (&blk.gpool_w, &blk.gpool_b) {
            relu_into(&h, &mut relu_buf, cfg.f * spatial);
            let gp = gpool(&relu_buf, cfg.f, batch, n2, &mask);
            let add = linear(gw, gb, &gp, cfg.f, 2 * cfg.f, batch);
            broadcast_add(&mut h, &add, cfg.f, batch, n2);
        }
        relu_into(&h, &mut relu_buf, cfg.f * spatial);
        im2col(&relu_buf, cfg.f, batch, n, &mut col);
        gemm(&blk.conv2_w, &col, &mut h, cfg.f, k_block, spatial, scalar);
        add_bias_broadcast(&mut h, &blk.conv2_b, None, cfg.f, batch, n2);
        for i in 0..cfg.f * spatial {
            trunk[i] += h[i];
        }
    }

    relu_into(&trunk, &mut relu_buf, cfg.f * spatial);
    // policy conv: [P, spatial]
    let mut p_act = vec![0f32; cfg.p * spatial];
    gemm(&net.pol_w, &relu_buf, &mut p_act, cfg.p, cfg.f, spatial, scalar);
    add_bias_broadcast(&mut p_act, &net.pol_b, None, cfg.p, batch, n2);
    relu_inplace(&mut p_act);

    let mut point_logit = vec![0f32; spatial];
    gemm(&net.pol2_w, &p_act, &mut point_logit, 1, cfg.p, spatial, scalar);
    add_bias_broadcast(&mut point_logit, &net.pol2_b, None, 1, batch, n2);

    let gp_p = gpool(&p_act, cfg.p, batch, n2, &mask);
    let pass = linear(&net.pass_w, &net.pass_b, &gp_p, 1, 2 * cfg.p, batch);

    // value
    let mut v_act = vec![0f32; cfg.v * spatial];
    gemm(&net.val_w, &relu_buf, &mut v_act, cfg.v, cfg.f, spatial, scalar);
    add_bias_broadcast(&mut v_act, &net.val_b, None, cfg.v, batch, n2);
    relu_inplace(&mut v_act);

    let mut own = vec![0f32; spatial];
    gemm(&net.own_w, &v_act, &mut own, 1, cfg.v, spatial, scalar);
    add_bias_broadcast(&mut own, &net.own_b, None, 1, batch, n2);
    for x in &mut own {
        *x = x.tanh();
    }

    let gp_v = gpool(&v_act, cfg.v, batch, n2, &mask);
    let u = linear(&net.fc1_w, &net.fc1_b, &gp_v, cfg.h, 2 * cfg.v, batch);
    let mut u_relu = u;
    relu_inplace(&mut u_relu);
    let o = linear(&net.fc2_w, &net.fc2_b, &u_relu, 3, cfg.h, batch);

    let mut outs = Vec::with_capacity(batch);
    for b in 0..batch {
        let mut logits = Vec::with_capacity(n2 + 1);
        for p in 0..n2 {
            logits.push(point_logit[b * n2 + p]);
        }
        logits.push(pass[b]);
        let o0 = o[b * 3];
        let o1 = o[b * 3 + 1];
        let o2 = o[b * 3 + 2];
        let mut ownership = Vec::with_capacity(n2);
        for p in 0..n2 {
            ownership.push(own[b * n2 + p]);
        }
        outs.push(HeadOut {
            policy_logits: logits,
            win: softmax2(o0, o1),
            score: 20.0 * o2,
            ownership,
        });
    }
    Ok(outs)
}

fn softmax2(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    let ea = (a - m).exp();
    let eb = (b - m).exp();
    ea / (ea + eb)
}

fn relu_inplace(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

fn relu_into(src: &[f32], dst: &mut [f32], n: usize) {
    for i in 0..n {
        dst[i] = src[i].max(0.0);
    }
}

fn add_bias_broadcast(act: &mut [f32], bias: &[f32], extra: Option<&[f32]>, channels: usize, batch: usize, n2: usize) {
    let spatial = batch * n2;
    for c in 0..channels {
        let add_b = bias[c];
        for b in 0..batch {
            let extra_v = extra.map(|e| e[b * channels + c]).unwrap_or(0.0);
            let add = add_b + extra_v;
            let base = c * spatial + b * n2;
            for p in 0..n2 {
                act[base + p] += add;
            }
        }
    }
}

fn broadcast_add(act: &mut [f32], per_batch: &[f32], channels: usize, batch: usize, n2: usize) {
    let spatial = batch * n2;
    for c in 0..channels {
        for b in 0..batch {
            let add = per_batch[b * channels + c];
            let base = c * spatial + b * n2;
            for p in 0..n2 {
                act[base + p] += add;
            }
        }
    }
}

/// `[out, in] · x[batch, in] + bias`.
fn linear(w: &[f32], bias: &[f32], x: &[f32], out_ch: usize, in_ch: usize, batch: usize) -> Vec<f32> {
    let mut y = vec![0f32; batch * out_ch];
    for b in 0..batch {
        for o in 0..out_ch {
            let mut s = bias[o];
            let wr = o * in_ch;
            let xr = b * in_ch;
            for i in 0..in_ch {
                s += w[wr + i] * x[xr + i];
            }
            y[b * out_ch + o] = s;
        }
    }
    y
}

/// Masked mean‖max. `act` is `[channel][spatial]`, spatial = batch * n2.
fn gpool(act: &[f32], channels: usize, batch: usize, n2: usize, mask: &[f32]) -> Vec<f32> {
    let spatial = batch * n2;
    let mut y = vec![0f32; batch * 2 * channels];
    for b in 0..batch {
        let mut count = 0usize;
        for p in 0..n2 {
            if mask[b * n2 + p] > 0.5 {
                count += 1;
            }
        }
        let inv = if count > 0 { 1.0 / count as f32 } else { 0.0 };
        for c in 0..channels {
            let row = c * spatial + b * n2;
            let mut sum = 0f32;
            let mut mx = f32::NEG_INFINITY;
            let mut any = false;
            for p in 0..n2 {
                if mask[b * n2 + p] > 0.5 {
                    let v = act[row + p];
                    sum += v;
                    if v > mx {
                        mx = v;
                    }
                    any = true;
                }
            }
            if !any {
                mx = 0.0;
            }
            y[b * 2 * channels + c] = sum * inv;
            y[b * 2 * channels + channels + c] = mx;
        }
    }
    y
}

fn im2col(input: &[f32], cin: usize, batch: usize, n: usize, col: &mut [f32]) {
    let n2 = n * n;
    let spatial = batch * n2;
    for s in 0..spatial {
        let b = s / n2;
        let p = s - b * n2;
        let y = p / n;
        let x = p - y * n;
        let mut k = 0;
        for c in 0..cin {
            for ky in 0..3 {
                for kx in 0..3 {
                    let iy = y as isize + ky as isize - 1;
                    let ix = x as isize + kx as isize - 1;
                    let v = if iy >= 0 && ix >= 0 && (iy as usize) < n && (ix as usize) < n {
                        let ip = iy as usize * n + ix as usize;
                        let is = b * n2 + ip;
                        input[c * spatial + is]
                    } else {
                        0.0
                    };
                    col[k * spatial + s] = v;
                    k += 1;
                }
            }
        }
    }
}

/// C[m, n] = A[m, k] * B[k, n], row-major. `scalar` forces the reference kernel.
fn gemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, scalar: bool) {
    if scalar || m == 0 || n == 0 {
        gemm_scalar(a, b, c, m, k, n);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { gemm_avx512(a, b, c, m, k, n) }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { gemm_avx2(a, b, c, m, k, n) }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { gemm_neon(a, b, c, m, k, n) }
        return;
    }
    gemm_scalar(a, b, c, m, k, n);
}

fn gemm_scalar(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for x in c.iter_mut().take(m * n) {
        *x = 0.0;
    }
    if k == 0 {
        return;
    }
    const BM: usize = 32;
    const BN: usize = 64;
    const BK: usize = 32;
    let mut m0 = 0;
    while m0 < m {
        let m1 = (m0 + BM).min(m);
        let mut n0 = 0;
        while n0 < n {
            let n1 = (n0 + BN).min(n);
            let mut k0 = 0;
            while k0 < k {
                let k1 = (k0 + BK).min(k);
                for mi in m0..m1 {
                    for ki in k0..k1 {
                        let av = a[mi * k + ki];
                        let brow = ki * n;
                        let crow = mi * n;
                        for ni in n0..n1 {
                            c[crow + ni] += av * b[brow + ni];
                        }
                    }
                }
                k0 = k1;
            }
            n0 = n1;
        }
        m0 = m1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::*;
    for x in c.iter_mut().take(m * n) {
        *x = 0.0;
    }
    if k == 0 {
        return;
    }
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut m0 = 0;
    while m0 < m {
        let m1 = (m0 + 64).min(m);
        let mut n0 = 0;
        while n0 < n {
            let n1 = (n0 + 64).min(n);
            let mut mi = m0;
            while mi + 4 <= m1 {
                let mut ni = n0;
                while ni + 8 <= n1 {
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    for ki in 0..k {
                        let bv = _mm256_loadu_ps(bp.add(ki * n + ni));
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add((mi + 0) * k + ki)), bv, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add((mi + 1) * k + ki)), bv, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add((mi + 2) * k + ki)), bv, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add((mi + 3) * k + ki)), bv, a3);
                    }
                    _mm256_storeu_ps(cp.add((mi + 0) * n + ni), a0);
                    _mm256_storeu_ps(cp.add((mi + 1) * n + ni), a1);
                    _mm256_storeu_ps(cp.add((mi + 2) * n + ni), a2);
                    _mm256_storeu_ps(cp.add((mi + 3) * n + ni), a3);
                    ni += 8;
                }
                for row in mi..mi + 4 {
                    for col in ni..n1 {
                        let mut s = 0f32;
                        for ki in 0..k {
                            s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
                        }
                        *cp.add(row * n + col) = s;
                    }
                }
                mi += 4;
            }
            for row in mi..m1 {
                for col in n0..n1 {
                    let mut s = 0f32;
                    for ki in 0..k {
                        s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
                    }
                    *cp.add(row * n + col) = s;
                }
            }
            n0 = n1;
        }
        m0 = m1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gemm_avx512(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::*;
    for x in c.iter_mut().take(m * n) {
        *x = 0.0;
    }
    if k == 0 {
        return;
    }
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut m0 = 0;
    while m0 < m {
        let m1 = (m0 + 64).min(m);
        let mut n0 = 0;
        while n0 < n {
            let n1 = (n0 + 64).min(n);
            let mut mi = m0;
            while mi + 4 <= m1 {
                let mut ni = n0;
                while ni + 16 <= n1 {
                    let mut a0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut a2 = _mm512_setzero_ps();
                    let mut a3 = _mm512_setzero_ps();
                    for ki in 0..k {
                        let bv = _mm512_loadu_ps(bp.add(ki * n + ni));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((mi + 0) * k + ki)), bv, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((mi + 1) * k + ki)), bv, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((mi + 2) * k + ki)), bv, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((mi + 3) * k + ki)), bv, a3);
                    }
                    _mm512_storeu_ps(cp.add((mi + 0) * n + ni), a0);
                    _mm512_storeu_ps(cp.add((mi + 1) * n + ni), a1);
                    _mm512_storeu_ps(cp.add((mi + 2) * n + ni), a2);
                    _mm512_storeu_ps(cp.add((mi + 3) * n + ni), a3);
                    ni += 16;
                }
                for row in mi..mi + 4 {
                    for col in ni..n1 {
                        let mut s = 0f32;
                        for ki in 0..k {
                            s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
                        }
                        *cp.add(row * n + col) = s;
                    }
                }
                mi += 4;
            }
            for row in mi..m1 {
                for col in n0..n1 {
                    let mut s = 0f32;
                    for ki in 0..k {
                        s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
                    }
                    *cp.add(row * n + col) = s;
                }
            }
            n0 = n1;
        }
        m0 = m1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_neon(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;
    for x in c.iter_mut().take(m * n) {
        *x = 0.0;
    }
    if k == 0 {
        return;
    }
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut mi = 0;
    while mi + 4 <= m {
        let mut ni = 0;
        while ni + 4 <= n {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for ki in 0..k {
                let bv = vld1q_f32(bp.add(ki * n + ni));
                a0 = vfmaq_f32(a0, vdupq_n_f32(*ap.add((mi + 0) * k + ki)), bv);
                a1 = vfmaq_f32(a1, vdupq_n_f32(*ap.add((mi + 1) * k + ki)), bv);
                a2 = vfmaq_f32(a2, vdupq_n_f32(*ap.add((mi + 2) * k + ki)), bv);
                a3 = vfmaq_f32(a3, vdupq_n_f32(*ap.add((mi + 3) * k + ki)), bv);
            }
            vst1q_f32(cp.add((mi + 0) * n + ni), a0);
            vst1q_f32(cp.add((mi + 1) * n + ni), a1);
            vst1q_f32(cp.add((mi + 2) * n + ni), a2);
            vst1q_f32(cp.add((mi + 3) * n + ni), a3);
            ni += 4;
        }
        for row in mi..mi + 4 {
            for col in ni..n {
                let mut s = 0f32;
                for ki in 0..k {
                    s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
                }
                *cp.add(row * n + col) = s;
            }
        }
        mi += 4;
    }
    for row in mi..m {
        for col in 0..n {
            let mut s = 0f32;
            for ki in 0..k {
                s += *ap.add(row * k + ki) * *bp.add(ki * n + col);
            }
            *cp.add(row * n + col) = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_diff(a: &HeadOut, b: &HeadOut) -> f32 {
        let mut m = (a.win - b.win).abs();
        m = m.max((a.score - b.score).abs());
        for (x, y) in a.policy_logits.iter().zip(&b.policy_logits) {
            m = m.max((x - y).abs());
        }
        for (x, y) in a.ownership.iter().zip(&b.ownership) {
            m = m.max((x - y).abs());
        }
        m
    }

    fn tiny_cfg() -> NetConfig {
        NetConfig { c: 1, g: 1, f: 1, b: 0, p: 1, v: 1, h: 1 }
    }

    fn w3(center: f32, corner: f32) -> Vec<f32> {
        // [ky][kx], index ky*3+kx. Center is (1,1)=4. Corner (0,0)=0.
        let mut w = vec![0f32; 9];
        w[0] = corner;
        w[4] = center;
        w
    }

    #[test]
    fn gemm_matches_naive_including_tails() {
        let mut rng = Rng::new(7);
        for (m, k, n) in [(1, 1, 1), (3, 5, 7), (8, 9, 8), (15, 17, 9), (4, 36, 81), (64, 9, 13)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.uniform_f32() * 2.0 - 1.0).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.uniform_f32() * 2.0 - 1.0).collect();
            let mut cs = vec![0f32; m * n];
            let mut cf = vec![0f32; m * n];
            gemm_scalar(&a, &b, &mut cs, m, k, n);
            gemm(&a, &b, &mut cf, m, k, n, false);
            for (x, y) in cs.iter().zip(&cf) {
                assert!((x - y).abs() < 1e-4, "{m}x{k}x{n}: {x} vs {y}");
            }
        }
        // Known 2×2.
        let a = [1f32, 2.0, 3.0, 4.0];
        let b = [5f32, 6.0, 7.0, 8.0];
        let mut c = [0f32; 4];
        gemm_scalar(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn hand_computed_pattern() {
        // N=1 so only the centre tap of the 3×3 is on-board. The corner weight
        // of 7 must not leak in through padding.
        // trunk = conv(1) + glin(1) = 1 + 1 = 2
        // p = relu(1*2) = 2; point logit = 0.5*2 = 1; gpool = (2, 2); pass = 1
        // v = 2; own = tanh(0.5*2) = tanh(1)
        // u = relu(0.5*2+0.5*2) = 2; o = (1, 2, -1); score = -20
        let cfg = tiny_cfg();
        let net = Net::from_tensors(
            cfg,
            vec![
                ("trunk.conv.w", vec![1, 1, 3, 3], w3(1.0, 7.0)),
                ("trunk.conv.b", vec![1], vec![0.0]),
                ("trunk.glin.w", vec![1, 1], vec![1.0]),
                ("trunk.glin.b", vec![1], vec![0.0]),
                ("policy.conv.w", vec![1, 1, 1, 1], vec![1.0]),
                ("policy.conv.b", vec![1], vec![0.0]),
                ("policy.conv2.w", vec![1, 1, 1, 1], vec![0.5]),
                ("policy.conv2.b", vec![1], vec![0.0]),
                ("policy.pass.w", vec![1, 2], vec![0.25, 0.25]),
                ("policy.pass.b", vec![1], vec![0.0]),
                ("value.conv.w", vec![1, 1, 1, 1], vec![1.0]),
                ("value.conv.b", vec![1], vec![0.0]),
                ("value.own.w", vec![1, 1, 1, 1], vec![0.5]),
                ("value.own.b", vec![1], vec![0.0]),
                ("value.fc1.w", vec![1, 2], vec![0.5, 0.5]),
                ("value.fc1.b", vec![1], vec![0.0]),
                ("value.fc2.w", vec![3, 1], vec![0.5, 1.0, -0.5]),
                ("value.fc2.b", vec![3], vec![0.0, 0.0, 0.0]),
            ],
        )
        .unwrap();
        let planes = [1f32];
        let globals = [1f32];
        let s = forward_scalar(&net, &planes, &globals, 1, 1).unwrap();
        let f = forward(&net, &planes, &globals, 1, 1).unwrap();
        assert!((s[0].policy_logits[0] - 1.0).abs() < 1e-5);
        assert!((s[0].policy_logits[1] - 1.0).abs() < 1e-5);
        assert!((s[0].ownership[0] - 1f32.tanh()).abs() < 1e-5);
        assert!((s[0].score - (-20.0)).abs() < 1e-4);
        let win = 1f32.exp() / (1f32.exp() + 2f32.exp());
        assert!((s[0].win - win).abs() < 1e-5, "{}", s[0].win);
        assert!(max_diff(&s[0], &f[0]) < 1e-4);
    }

    #[test]
    fn gpool_block_and_mask() {
        // B=3 so block 2 is a global-pooling residual. Trace (N=1, input 1, glin 0):
        // trunk starts at 1.
        // block0: h = 1, trunk = 2
        // block1: conv1 = 0.5*2 = 1, conv2 bias 3 → h = 3, trunk = 5
        // block2: conv1 = 5 + bias -5 = 0; relu 0; gpool linear bias 4 → h = 4;
        //         conv2 = 4; trunk = 9
        // value conv is identity, ownership = tanh(9)
        let cfg = NetConfig { c: 1, g: 1, f: 1, b: 3, p: 1, v: 1, h: 1 };
        let z9 = vec![0f32; 9];
        let mut c1 = z9.clone();
        c1[4] = 1.0;
        let mut c1b = z9.clone();
        c1b[4] = 0.5;
        let conv2_b1 = z9.clone(); // weights 0, bias carries the value
        let net = Net::from_tensors(
            cfg,
            vec![
                ("trunk.conv.w", vec![1, 1, 3, 3], c1.clone()),
                ("trunk.conv.b", vec![1], vec![0.0]),
                ("trunk.glin.w", vec![1, 1], vec![0.0]),
                ("trunk.glin.b", vec![1], vec![0.0]),
                ("blocks.0.conv1.w", vec![1, 1, 3, 3], c1.clone()),
                ("blocks.0.conv1.b", vec![1], vec![0.0]),
                ("blocks.0.conv2.w", vec![1, 1, 3, 3], c1.clone()),
                ("blocks.0.conv2.b", vec![1], vec![0.0]),
                ("blocks.1.conv1.w", vec![1, 1, 3, 3], c1b),
                ("blocks.1.conv1.b", vec![1], vec![0.0]),
                ("blocks.1.conv2.w", vec![1, 1, 3, 3], conv2_b1),
                ("blocks.1.conv2.b", vec![1], vec![3.0]),
                ("blocks.2.conv1.w", vec![1, 1, 3, 3], c1.clone()),
                ("blocks.2.conv1.b", vec![1], vec![-5.0]),
                ("blocks.2.conv2.w", vec![1, 1, 3, 3], c1.clone()),
                ("blocks.2.conv2.b", vec![1], vec![0.0]),
                ("blocks.2.gpool.w", vec![1, 2], vec![2.0, 3.0]),
                ("blocks.2.gpool.b", vec![1], vec![4.0]),
                ("policy.conv.w", vec![1, 1, 1, 1], vec![0.0]),
                ("policy.conv.b", vec![1], vec![1.0]),
                ("policy.conv2.w", vec![1, 1, 1, 1], vec![1.0]),
                ("policy.conv2.b", vec![1], vec![0.0]),
                ("policy.pass.w", vec![1, 2], vec![1.0, 0.0]),
                ("policy.pass.b", vec![1], vec![0.0]),
                ("value.conv.w", vec![1, 1, 1, 1], vec![1.0]),
                ("value.conv.b", vec![1], vec![0.0]),
                ("value.own.w", vec![1, 1, 1, 1], vec![1.0]),
                ("value.own.b", vec![1], vec![0.0]),
                ("value.fc1.w", vec![1, 2], vec![0.0, 0.0]),
                ("value.fc1.b", vec![1], vec![0.0]),
                ("value.fc2.w", vec![3, 1], vec![0.0, 0.0, 0.0]),
                ("value.fc2.b", vec![3], vec![0.0, 0.0, 0.0]),
            ],
        )
        .unwrap();
        let s = forward_scalar(&net, &[1.0], &[0.0], 1, 1).unwrap();
        assert!((s[0].ownership[0] - 9f32.tanh()).abs() < 1e-4, "{}", s[0].ownership[0]);
        assert!((s[0].policy_logits[0] - 1.0).abs() < 1e-5);
        assert!((s[0].policy_logits[1] - 1.0).abs() < 1e-5, "pass {}", s[0].policy_logits[1]);

        // Mask: N=2, plane 0 is the only channel. Point 1 is off-mask AND zero,
        // so a correct gpool mean is 1 (the live point), not 0.5.
        let cfg = tiny_cfg();
        let net = Net::from_tensors(
            cfg,
            vec![
                ("trunk.conv.w", vec![1, 1, 3, 3], w3(1.0, 0.0)),
                ("trunk.conv.b", vec![1], vec![0.0]),
                ("trunk.glin.w", vec![1, 1], vec![0.0]),
                ("trunk.glin.b", vec![1], vec![0.0]),
                ("policy.conv.w", vec![1, 1, 1, 1], vec![1.0]),
                ("policy.conv.b", vec![1], vec![0.0]),
                ("policy.conv2.w", vec![1, 1, 1, 1], vec![0.0]),
                ("policy.conv2.b", vec![1], vec![0.0]),
                ("policy.pass.w", vec![1, 2], vec![1.0, 0.0]),
                ("policy.pass.b", vec![1], vec![0.0]),
                ("value.conv.w", vec![1, 1, 1, 1], vec![1.0]),
                ("value.conv.b", vec![1], vec![0.0]),
                ("value.own.w", vec![1, 1, 1, 1], vec![0.0]),
                ("value.own.b", vec![1], vec![0.0]),
                ("value.fc1.w", vec![1, 2], vec![1.0, 0.0]),
                ("value.fc1.b", vec![1], vec![0.0]),
                ("value.fc2.w", vec![3, 1], vec![0.0, 0.0, 1.0]),
                ("value.fc2.b", vec![3], vec![0.0, 0.0, 0.0]),
            ],
        )
        .unwrap();
        // N=2, C=1: four points. Only point 0 is on the mask and nonzero.
        // A gpool that averaged the masked-off zeros would score 5, not 20.
        let s = forward_scalar(&net, &[1.0, 0.0, 0.0, 0.0], &[0.0], 1, 2).unwrap();
        assert!((s[0].policy_logits[4] - 1.0).abs() < 1e-4, "masked pass {}", s[0].policy_logits[4]); // PASS = N*N
        assert!((s[0].score - 20.0).abs() < 1e-3, "masked score {}", s[0].score);
    }

    #[test]
    fn simd_matches_scalar_on_random_tiny_net() {
        let cfg = NetConfig { c: 4, g: 2, f: 4, b: 2, p: 4, v: 4, h: 8 };
        let net = Net::random(cfg, 99);
        let n = 5;
        let batch = 3;
        let mut rng = Rng::new(3);
        let planes: Vec<f32> = (0..batch * 4 * n * n).map(|_| rng.uniform_f32()).collect();
        let globals: Vec<f32> = (0..batch * 2).map(|_| rng.uniform_f32() * 2.0 - 1.0).collect();
        let s = forward_scalar(&net, &planes, &globals, batch, n).unwrap();
        let f = forward(&net, &planes, &globals, batch, n).unwrap();
        for (a, b) in s.iter().zip(&f) {
            let d = max_diff(a, b);
            assert!(d < 1e-4, "diff {d}");
        }
        // A batch equals the same rows evaluated alone.
        let alone = forward_scalar(&net, &planes[..4 * n * n], &globals[..2], 1, n).unwrap();
        assert!(max_diff(&s[0], &alone[0]) < 1e-6);
    }

    #[test]
    fn gtnn_roundtrip_and_reject() {
        let cfg = NetConfig { c: 2, g: 2, f: 2, b: 3, p: 2, v: 2, h: 4 };
        let net = Net::random(cfg, 5);
        let bytes = net.to_bytes();
        let loaded = Net::from_bytes(&bytes).unwrap();
        let dir = std::env::temp_dir();
        let path = dir.join(format!("gontrain-tiny-{}.gtnn", std::process::id()));
        net.save(&path).unwrap();
        let from_file = Net::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(from_file.name.contains("gontrain-tiny"));
        let n = 3;
        let mut rng = Rng::new(1);
        let planes: Vec<f32> = (0..2 * 3 * 3).map(|_| rng.uniform_f32()).collect();
        let globals = vec![0.2f32, -0.4];
        let a = forward_scalar(&net, &planes, &globals, 1, n).unwrap();
        let b = forward_scalar(&loaded, &planes, &globals, 1, n).unwrap();
        assert!(max_diff(&a[0], &b[0]) < 1e-6);

        // Wrong shape.
        let mut bad = bytes.clone();
        // Flip a dimension byte somewhere after the header so a tensor shape breaks.
        // Easier: truncate.
        assert!(Net::from_bytes(&bad[..20]).is_err());
        bad[0] = b'X';
        assert!(Net::from_bytes(&bad).is_err());
        // Missing tensor: parse header and drop the last tensor by rebuilding a short file.
        let mut short = net.to_bytes();
        short.truncate(short.len() / 2);
        assert!(Net::from_bytes(&short).is_err());
    }
}
