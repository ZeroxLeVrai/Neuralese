//! neuralese-scanner : parcours un gros fichier (dump SQL, export binaire,
//! blob de base de donnees) et signale les zones qui ressemblent a du
//! "Neuralese" decodable : base64, hex, gzip/zlib, listes de token IDs.
//!
//! Usage :
//!     cargo run --release -- <fichier> [--min-run 24] [--max-hits 200]
//!
//! Sortie : une ligne par candidat, avec l'offset, le type et un apercu
//! du contenu decode. Utilise ensuite python3/neuralese_decode.py pour
//! les decodages multi-couches.

use std::env;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::process::ExitCode;

const CHUNK: usize = 1 << 20;
const OVERLAP: usize = 64;
const PREVIEW: usize = 120;

#[derive(Debug)]
struct Hit {
    offset: u64,
    kind: &'static str,
    detail: String,
    decoded_len: usize,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: neuralese-scanner <fichier> [--min-run 24] [--max-hits 200]");
        return ExitCode::from(2);
    }
    let path = &args[1];
    let mut min_run: usize = 24;
    let mut max_hits: usize = 200;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--min-run" if i + 1 < args.len() => min_run = args[i + 1].parse().unwrap_or(24),
            "--max-hits" if i + 1 < args.len() => max_hits = args[i + 1].parse().unwrap_or(200),
            other => {
                eprintln!("argument inconnu: {other}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("impossible d'ouvrir {path}: {e}");
            return ExitCode::from(2);
        }
    };

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let _ = writeln!(out, "scan de {path} (min-run={min_run})");

    let mut offset: u64 = 0;
    let mut carry: Vec<u8> = Vec::new();
    let mut carry_start: u64 = 0;
    let mut buf = vec![0u8; CHUNK];
    let mut hits: Vec<Hit> = Vec::new();

    loop {
        let n = read_into(&mut file, &mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        let mut window = std::mem::take(&mut carry);
        window.extend_from_slice(&buf[..n]);
        let window_offset = carry_start;

        scan_window(&window, window_offset, min_run, &mut hits);

        let keep = OVERLAP.min(window.len());
        carry = window[window.len() - keep..].to_vec();
        carry_start = window_offset + (window.len() - keep) as u64;
        offset += n as u64;

        if hits.len() >= max_hits {
            hits.truncate(max_hits);
            let _ = writeln!(out, "(atteint max-hits={max_hits}, scan interrompu)");
            break;
        }
    }

    let _ = offset;
    if hits.is_empty() {
        let _ = writeln!(out, "aucun payload Neuralese detecte.");
    }
    for hit in &hits {
        let _ = writeln!(
            out,
            "offset 0x{:010x}  {:<10}  {} octets  {}",
            hit.offset, hit.kind, hit.decoded_len, hit.detail
        );
    }
    ExitCode::SUCCESS
}

fn read_into(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

fn is_b64(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'+' || b == b'/'
}

fn scan_window(window: &[u8], window_offset: u64, min_run: usize, hits: &mut Vec<Hit>) {
    let mut pos = 0;
    while pos < window.len() {
        if window[pos] == 0x1f && pos + 2 < window.len() && window[pos + 1] == 0x8b {
            if let Some(hit) = try_gzip(window, pos, window_offset) {
                hits.push(hit);
                pos += 4;
                continue;
            }
        }
        if is_b64(window[pos]) {
            let start = pos;
            while pos < window.len() && (is_b64(window[pos]) || window[pos] == b'=') {
                pos += 1;
            }
            let run = &window[start..pos];
            if run.len() >= min_run && run.len() % 4 == 0 {
                if let Some(hit) = try_base64(run, window_offset + start as u64) {
                    hits.push(hit);
                }
            }
        } else {
            pos += 1;
        }
    }
}

fn try_base64(run: &[u8], offset: u64) -> Option<Hit> {
    let decoded = b64_decode(run)?;
    if decoded.iter().filter(|b| b.is_ascii_graphic() || **b == b' ').count() * 10 < decoded.len() * 7 {
        return None;
    }
    let preview = printable_preview(&decoded);
    Some(Hit {
        offset,
        kind: "base64",
        detail: preview,
        decoded_len: decoded.len(),
    })
}

fn try_gzip(window: &[u8], pos: usize, offset: u64) -> Option<Hit> {
    let mut decoder = flate2::read::GzDecoder::new(&window[pos..]);
    let mut decoded = Vec::new();
    match decoder.read_to_end(&mut decoded) {
        Ok(_) if decoded.len() > 8 => {}
        _ => return None,
    }
    let preview = printable_preview(&decoded);
    Some(Hit {
        offset,
        kind: "gzip",
        detail: preview,
        decoded_len: decoded.len(),
    })
}

fn printable_preview(data: &[u8]) -> String {
    let end = PREVIEW.min(data.len());
    let mut s = String::with_capacity(end);
    for &b in &data[..end] {
        s.push(if b.is_ascii_graphic() || b == b' ' {
            b as char
        } else {
            '.'
        });
    }
    format!("\"{s}\"")
}

fn b64_decode(input: &[u8]) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a') as u32 + 26),
            b'0'..=b'9' => Some((b - b'0') as u32 + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let trimmed = input.strip_suffix(b"=").unwrap_or(input);
    let trimmed = trimmed.strip_suffix(b"=").unwrap_or(trimmed);
    if trimmed.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(trimmed.len() / 4 * 3);
    for chunk in trimmed.chunks(4) {
        let mut acc: u32 = 0;
        for &b in chunk {
            acc = (acc << 6) | val(b)?;
        }
        match chunk.len() {
            4 => out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8, acc as u8]),
            3 => out.extend_from_slice(&[(acc >> 10) as u8, (acc >> 2) as u8]),
            2 => out.push((acc >> 4) as u8),
            _ => return None,
        }
    }
    Some(out)
}
