//! Hand-rolled argv parser. `--key value`, `--key=value`, and bare `--flag`.

#[derive(Clone, Debug)]
pub struct Args {
    pairs: Vec<(String, String)>,
}

impl Args {
    pub fn parse(argv: &[String]) -> Result<Self, String> {
        let mut pairs = Vec::new();
        let mut i = 0;
        while i < argv.len() {
            let a = &argv[i];
            let Some(rest) = a.strip_prefix("--") else {
                return Err(format!("unexpected argument '{a}'"));
            };
            if rest.is_empty() || rest.starts_with('-') {
                return Err(format!("bad flag '{a}'"));
            }
            if let Some((k, v)) = rest.split_once('=') {
                if k.is_empty() {
                    return Err(format!("bad flag '{a}'"));
                }
                pairs.push((k.to_string(), v.to_string()));
            } else if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                pairs.push((rest.to_string(), argv[i + 1].clone()));
                i += 1;
            } else {
                pairs.push((rest.to_string(), "true".into()));
            }
            i += 1;
        }
        Ok(Self { pairs })
    }

    pub fn opt(&self, key: &str) -> Option<&str> {
        self.pairs
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn has(&self, key: &str) -> bool {
        self.pairs.iter().any(|(k, _)| k == key)
    }

    pub fn req(&self, key: &str) -> Result<&str, String> {
        self.opt(key).ok_or_else(|| format!("missing --{key}"))
    }

    pub fn usize(&self, key: &str, default: usize) -> Result<usize, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key} expects an integer, got '{v}'")),
        }
    }

    pub fn u32(&self, key: &str, default: u32) -> Result<u32, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key} expects an integer, got '{v}'")),
        }
    }

    pub fn u64(&self, key: &str, default: u64) -> Result<u64, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key} expects an integer, got '{v}'")),
        }
    }

    pub fn f32(&self, key: &str, default: f32) -> Result<f32, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key} expects a number, got '{v}'")),
        }
    }

    /// `--key` / `--key true|on|yes|1` or `--key false|off|no|0`.
    pub fn bool(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" | "1" => Ok(true),
                "false" | "off" | "no" | "0" => Ok(false),
                _ => Err(format!("--{key} expects on|off, got '{v}'")),
            },
        }
    }

    pub fn f64(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key} expects a number, got '{v}'")),
        }
    }
}

/// Cap worker threads. The box is shared; Gontrain stays at or under 8.
pub fn clamp_threads(n: usize) -> usize {
    n.clamp(1, 8)
}
