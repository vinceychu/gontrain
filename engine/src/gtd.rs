//! GTD1 self-play chunks. Little-endian, one header then fixed-size records.
//!
//! ```text
//! magic[4] = b"GTD1", version u32 = 1 | 2, N u32, C u32 = 12, G u32 = 5
//! record: planes u8×ceil(C·N·N/8), globals f32×G, policy f32×(N·N+1),
//!         value f32, score f32, ownership i8×N·N, weight f32
//!         [version 2 only] q_value f32, q_score f32
//! ```
//!
//! `q_value` is the root search value for the side to move on the `value` scale
//! (`2·winrate − 1`, in [−1, 1]); `q_score` is the root search score lead (points,
//! side to move). Version 1 files load with both set to 0.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::{GLOBALS, PLANES};

#[derive(Clone, Debug)]
pub struct Record {
    pub planes: Vec<u8>,
    pub globals: [f32; GLOBALS],
    pub policy: Vec<f32>,
    pub value: f32,
    pub score: f32,
    pub ownership: Vec<i8>,
    pub weight: f32,
    /// Version 2: root search value, `2·winrate − 1` (side to move). 0 in v1 files.
    pub q_value: f32,
    /// Version 2: root search score lead (side to move). 0 in v1 files.
    pub q_score: f32,
}

/// Version written by default.
pub const VERSION: u32 = 2;

#[derive(Clone, Debug)]
pub struct Loaded {
    pub version: u32,
    pub n: usize,
    pub c: usize,
    pub g: usize,
    pub records: Vec<Record>,
}

pub fn plane_bytes(n: usize) -> usize {
    (PLANES * n * n).div_ceil(8)
}

/// Record length of a version 1 file.
pub fn record_len(n: usize) -> usize {
    let n2 = n * n;
    plane_bytes(n) + GLOBALS * 4 + (n2 + 1) * 4 + 4 + 4 + n2 + 4
}

/// Record length for `version` (1 or 2).
pub fn record_len_version(n: usize, version: u32) -> usize {
    record_len(n) + if version >= 2 { 8 } else { 0 }
}

pub fn sanitize_run(run: &str) -> String {
    let s: String = run
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "run".into()
    } else {
        s
    }
}

pub struct Writer {
    version: u32,
    dir: PathBuf,
    run: String,
    n: usize,
    chunk: usize,
    seq: u32,
    count: usize,
    file: Option<BufWriter<File>>,
    path: PathBuf,
    pub files: Vec<PathBuf>,
}

impl Writer {
    /// Writer for the current [`VERSION`].
    pub fn create(dir: &Path, run: &str, n: usize, chunk: usize) -> Result<Self, String> {
        Self::create_version(dir, run, n, chunk, VERSION)
    }

    /// Writer for GTD1 `version` 1 (no q fields) or 2.
    pub fn create_version(dir: &Path, run: &str, n: usize, chunk: usize, version: u32) -> Result<Self, String> {
        if !(2..=crate::MAX_BOARD).contains(&n) {
            return Err("bad board size".into());
        }
        if !(1..=2).contains(&version) {
            return Err(format!("unsupported GTD1 version {version}"));
        }
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let mut w = Self {
            version,
            dir: dir.to_path_buf(),
            run: sanitize_run(run),
            n,
            chunk: chunk.max(1),
            seq: 0,
            count: 0,
            file: None,
            path: PathBuf::new(),
            files: Vec::new(),
        };
        w.open_next()?;
        Ok(w)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write_record(&mut self, rec: &Record) -> Result<(), String> {
        self.check(rec)?;
        if self.count >= self.chunk {
            self.finish_file()?;
            self.seq += 1;
            self.open_next()?;
        }
        let f = self.file.as_mut().ok_or_else(|| "gtd closed".to_string())?;
        f.write_all(&rec.planes).map_err(|e| e.to_string())?;
        for g in &rec.globals {
            f.write_all(&g.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for p in &rec.policy {
            f.write_all(&p.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        f.write_all(&rec.value.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&rec.score.to_le_bytes()).map_err(|e| e.to_string())?;
        let own: Vec<u8> = rec.ownership.iter().map(|o| *o as u8).collect();
        f.write_all(&own).map_err(|e| e.to_string())?;
        f.write_all(&rec.weight.to_le_bytes()).map_err(|e| e.to_string())?;
        if self.version >= 2 {
            f.write_all(&rec.q_value.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&rec.q_score.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        self.count += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if let Some(f) = self.file.as_mut() {
            f.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn check(&self, rec: &Record) -> Result<(), String> {
        let n2 = self.n * self.n;
        if rec.planes.len() != plane_bytes(self.n) {
            return Err("plane bytes".into());
        }
        if rec.policy.len() != n2 + 1 {
            return Err("policy len".into());
        }
        if rec.ownership.len() != n2 {
            return Err("ownership len".into());
        }
        Ok(())
    }

    fn open_next(&mut self) -> Result<(), String> {
        let name = format!("sp_{}_{}_{:04}.gtd", self.run, self.n, self.seq);
        let path = self.dir.join(name);
        let f = File::create(&path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        w.write_all(b"GTD1").map_err(|e| e.to_string())?;
        w.write_all(&self.version.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.n as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(PLANES as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(GLOBALS as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        self.path = path.clone();
        self.files.push(path);
        self.file = Some(w);
        self.count = 0;
        Ok(())
    }

    fn finish_file(&mut self) -> Result<(), String> {
        if let Some(mut f) = self.file.take() {
            f.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

pub fn load(path: &Path) -> Result<Loaded, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GTD1" {
        return Err("bad GTD1 magic".into());
    }
    let version = read_u32(&mut r)?;
    if !(1..=2).contains(&version) {
        return Err(format!("unsupported GTD1 version {version}"));
    }
    let n = read_u32(&mut r)? as usize;
    let c = read_u32(&mut r)? as usize;
    let g = read_u32(&mut r)? as usize;
    if !(2..=crate::MAX_BOARD).contains(&n) || c != PLANES || g != GLOBALS {
        return Err(format!("bad GTD1 header N={n} C={c} G={g}"));
    }
    let rec_len = record_len_version(n, version);
    let mut rest = Vec::new();
    r.read_to_end(&mut rest).map_err(|e| e.to_string())?;
    if rest.len() % rec_len != 0 {
        return Err(format!(
            "GTD1 length {} is not a multiple of record {rec_len}",
            rest.len()
        ));
    }
    let mut records = Vec::with_capacity(rest.len() / rec_len);
    for chunk in rest.chunks(rec_len) {
        records.push(decode_record(n, version, chunk)?);
    }
    Ok(Loaded { version, n, c, g, records })
}

fn decode_record(n: usize, version: u32, buf: &[u8]) -> Result<Record, String> {
    let n2 = n * n;
    let mut i = 0;
    let pb = plane_bytes(n);
    let planes = buf[i..i + pb].to_vec();
    i += pb;
    let mut globals = [0f32; GLOBALS];
    for g in &mut globals {
        *g = take_f32(buf, &mut i)?;
    }
    let mut policy = Vec::with_capacity(n2 + 1);
    for _ in 0..(n2 + 1) {
        policy.push(take_f32(buf, &mut i)?);
    }
    let value = take_f32(buf, &mut i)?;
    let score = take_f32(buf, &mut i)?;
    let ownership = buf[i..i + n2].iter().map(|b| *b as i8).collect();
    i += n2;
    let weight = take_f32(buf, &mut i)?;
    let (q_value, q_score) = if version >= 2 {
        (take_f32(buf, &mut i)?, take_f32(buf, &mut i)?)
    } else {
        (0.0, 0.0)
    };
    if i != buf.len() {
        return Err("record tail".into());
    }
    Ok(Record {
        planes,
        globals,
        policy,
        value,
        score,
        ownership,
        weight,
        q_value,
        q_score,
    })
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn take_f32(buf: &[u8], i: &mut usize) -> Result<f32, String> {
    if *i + 4 > buf.len() {
        return Err("truncated record".into());
    }
    let b: [u8; 4] = buf[*i..*i + 4].try_into().unwrap();
    *i += 4;
    Ok(f32::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_two_records_and_reject_magic() {
        let dir = std::env::temp_dir().join(format!("gtd-rt-{}-{}", std::process::id(), line!()));
        let _ = fs::remove_dir_all(&dir);
        let n = 5usize;
        let mut w = Writer::create(&dir, "unit/test", n, 1).unwrap();
        assert!(w.path().ends_with("sp_unit_test_5_0000.gtd"));
        let rec = |v: f32| Record {
            planes: vec![0xFF; plane_bytes(n)],
            globals: [0.0, 1.0, 0.0, -1.0, 1.0],
            policy: {
                let mut p = vec![0.0; n * n + 1];
                p[0] = 1.0;
                p
            },
            value: v,
            score: 3.5 * v,
            ownership: vec![1i8; n * n],
            weight: v.max(0.0),
            q_value: 0.25 * v,
            q_score: -1.5 * v,
        };
        w.write_record(&rec(1.0)).unwrap();
        w.write_record(&rec(-1.0)).unwrap();
        w.flush().unwrap();
        assert_eq!(w.files.len(), 2);
        let a = load(&w.files[0]).unwrap();
        let b = load(&w.files[1]).unwrap();
        assert_eq!(a.n, 5);
        assert_eq!(a.c, 12);
        assert_eq!(a.g, 5);
        assert_eq!(a.records.len(), 1);
        assert_eq!(b.records.len(), 1);
        assert!((a.records[0].value - 1.0).abs() < 1e-6);
        assert!((b.records[0].score + 3.5).abs() < 1e-5);
        assert_eq!(a.records[0].ownership[0], 1);
        assert!((a.records[0].policy.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(a.version, 2);
        assert!((a.records[0].q_value - 0.25).abs() < 1e-6);
        assert!((b.records[0].q_score - 1.5).abs() < 1e-6);
        let sz = fs::metadata(&w.files[0]).unwrap().len() as usize;
        assert_eq!(sz, 20 + record_len_version(n, 2));
        drop(w);
        let bad = dir.join("nope.gtd");
        fs::write(&bad, b"XXXX").unwrap();
        assert!(load(&bad).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn version1_still_written_and_read() {
        let dir = std::env::temp_dir().join(format!("gtd-v1-{}-{}", std::process::id(), line!()));
        let _ = fs::remove_dir_all(&dir);
        let n = 3usize;
        let mut w = Writer::create_version(&dir, "v1", n, 100, 1).unwrap();
        let rec = Record {
            planes: vec![0xA5; plane_bytes(n)],
            globals: [0.5, 0.0, 1.0, -1.0, 1.0],
            policy: vec![0.1; n * n + 1],
            value: -1.0,
            score: -2.5,
            ownership: vec![-1i8; n * n],
            weight: 1.0,
            q_value: 0.9,
            q_score: 9.0,
        };
        w.write_record(&rec).unwrap();
        w.write_record(&rec).unwrap();
        w.flush().unwrap();
        let path = w.files[0].clone();
        drop(w);
        let bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[4..8], &1u32.to_le_bytes());
        assert_eq!(bytes.len(), 20 + 2 * record_len(n));
        let l = load(&path).unwrap();
        assert_eq!(l.version, 1);
        assert_eq!(l.records.len(), 2);
        assert_eq!(l.records[1].q_value, 0.0, "v1 has no q fields");
        assert!((l.records[1].score + 2.5).abs() < 1e-6);
        assert_eq!(l.records[1].ownership, vec![-1i8; 9]);
        assert!(Writer::create_version(&dir, "v3", n, 1, 3).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
