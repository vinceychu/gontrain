//! GTP coordinates. Column letters skip `I`. Row 0 of the board is GTP row N (the top).

use crate::board::PASS;

pub fn col_to_letter(col: usize) -> char {
    let code = if col >= 8 { col + 1 } else { col };
    (b'A' + code as u8) as char
}

pub fn letter_to_col(ch: char) -> Option<usize> {
    let u = ch.to_ascii_uppercase();
    if !u.is_ascii_uppercase() || u == 'I' {
        return None;
    }
    let v = (u as u8 - b'A') as usize;
    Some(if v > 8 { v - 1 } else { v })
}

/// Point index or [`PASS`] to a GTP vertex (`"D4"`, `"pass"`).
pub fn to_gtp(n: usize, mv: u16) -> String {
    if mv == PASS || mv as usize >= n * n {
        return "pass".to_string();
    }
    let p = mv as usize;
    let row = p / n;
    let col = p % n;
    let gtp_row = n - row;
    format!("{}{}", col_to_letter(col), gtp_row)
}

/// Parse a GTP vertex. `"pass"` / `"PASS"` → [`PASS`].
pub fn parse_gtp(n: usize, s: &str) -> Option<u16> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("pass") {
        return Some(PASS);
    }
    if t.is_empty() {
        return None;
    }
    let bytes = t.as_bytes();
    let col = letter_to_col(bytes[0] as char)?;
    let row_num: usize = t[1..].parse().ok()?;
    if row_num == 0 || row_num > n || col >= n {
        return None;
    }
    let row = n - row_num;
    Some((row * n + col) as u16)
}

/// SGF coordinate (lowercase, does not skip `i`). Pass is an empty string.
pub fn to_sgf(n: usize, mv: u16) -> String {
    if mv == PASS || mv as usize >= n * n {
        return String::new();
    }
    let p = mv as usize;
    let row = p / n;
    let col = p % n;
    format!(
        "{}{}",
        (b'a' + col as u8) as char,
        (b'a' + row as u8) as char
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_skips_i() {
        let n = 19;
        assert_eq!(to_gtp(n, 0), "A19");
        // Column 8 is J (I is skipped).
        assert_eq!(col_to_letter(8), 'J');
        assert_eq!(letter_to_col('J'), Some(8));
        assert_eq!(letter_to_col('I'), None);
        let p = parse_gtp(n, "D4").unwrap();
        assert_eq!(to_gtp(n, p), "D4");
        // D4 on 19x19: col 3, GTP row 4 → row index 15.
        assert_eq!(p, (15 * 19 + 3) as u16);
        assert_eq!(parse_gtp(9, "pass"), Some(PASS));
        assert_eq!(to_sgf(9, 0), "aa");
    }
}
