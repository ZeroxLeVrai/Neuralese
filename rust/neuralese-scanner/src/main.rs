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
        if zero_width_run_len(&window[pos..]).is_some() {
            let start = pos;
            while pos < window.len() {
                match zero_width_run_len(&window[pos..]) {
                    Some(len) => pos += len,
                    None => break,
                }
            }
            let run_len = pos - start;
            if run_len >= min_run / 2 {
                hits.push(zero_width_hit(&window[start..pos], window_offset + start as u64));
            }
            continue;
        }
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
            let only_hex = run.iter().all(|b| b.is_ascii_hexdigit());
            if only_hex && run.len() % 2 == 0 {
                if let Some(hit) = try_hex(run, window_offset + start as u64) {
                    hits.push(hit);
                }
            } else {
                if run.len() >= min_run && run.len() % 4 == 0 {
                    if let Some(hit) = try_base64(run, window_offset + start as u64) {
                        hits.push(hit);
                    }
                }
                if run.len() >= min_run && run.len() % 2 == 0 {
                    if let Some(hit) = try_hex(run, window_offset + start as u64) {
                        hits.push(hit);
                    }
                }
            }
        } else {
            pos += 1;
        }
    }
}

/// Tente un decodage hexadecimal du run : soit du texte imprimable, soit un
/// flux gzip (magic 1f 8b) qu'on gonfle a la volee. Les blobs hex des dumps
/// (colonnes BLOB exportees) passent par ici.
fn try_hex(run: &[u8], offset: u64) -> Option<Hit> {
    if run.len() % 2 != 0 || run.len() < 8 {
        return None;
    }
    let mut decoded = Vec::with_capacity(run.len() / 2);
    for pair in run.chunks(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        decoded.push((hi * 16 + lo) as u8);
    }
    if decoded.len() < 4 {
        return None;
    }
    if decoded.starts_with(&[0x1f, 0x8b]) {
        if let Some(hit) = try_gzip(&decoded, 0, offset) {
            return Some(Hit {
                kind: "hex>gzip",
                detail: hit.detail,
                decoded_len: hit.decoded_len,
                offset,
            });
        }
        return None;
    }
    let printable = decoded.iter().filter(|b| b.is_ascii_graphic() || **b == b' ').count();
    if printable * 10 < decoded.len() * 9 {
        return None;
    }
    Some(Hit {
        offset,
        kind: "hex",
        detail: printable_preview(&decoded),
        decoded_len: decoded.len(),
    })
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

/// Longueur en octets du caractere zero-width a la position donnee, sinon 0.
/// Encodages UTF-8 : U+200B/200C/200D = E2 80 8B/8C/8D, U+2063 = E2 81 A3,
/// U+FEFF = EF BB BF.
fn zero_width_run_len(window: &[u8]) -> Option<usize> {
    if window.len() < 3 {
        return None;
    }
    match (window[0], window[1], window[2]) {
        (0xE2, 0x80, 0x8B | 0x8C | 0x8D) => Some(3),
        (0xE2, 0x81, 0xA3) => Some(3),
        (0xEF, 0xBB, 0xBF) => Some(3),
        _ => None,
    }
}

/// Decode les bits d'un run zero-width (ZWSP=0, ZWNJ=1) et en fait un apercu.
fn zero_width_hit(run: &[u8], offset: u64) -> Hit {
    let mut bits: Vec<bool> = Vec::with_capacity(run.len() / 3);
    for chunk in run.chunks(3) {
        if chunk.len() < 3 {
            break;
        }
        if chunk[2] == 0x8B {
            bits.push(false);
        } else if chunk[2] == 0x8C {
            bits.push(true);
        }
    }
    let mut decoded = Vec::with_capacity(bits.len() / 8);
    for byte_bits in bits.chunks(8) {
        if byte_bits.len() < 8 {
            break;
        }
        let mut byte = 0u8;
        for b in byte_bits {
            byte = (byte << 1) | (*b as u8);
        }
        decoded.push(byte);
    }
    let preview = printable_preview(&decoded);
    Hit {
        offset,
        kind: "zero-width",
        detail: format!("{} bits, payload: {preview}", bits.len()),
        decoded_len: decoded.len(),
    }
}

fn printable_preview(data: &[u8]) -> String {    let end = PREVIEW.min(data.len());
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
