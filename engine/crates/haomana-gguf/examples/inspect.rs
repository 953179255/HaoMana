//! Print the structure of a GGUF file: header, key metadata, tensor table,
//! tokenizer summary. Usage: cargo run -p haomana-gguf --example inspect -- <file.gguf>

use haomana_gguf::Gguf;
use std::collections::BTreeMap;

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: inspect <file.gguf>");
            std::process::exit(2);
        }
    };
    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open {path}: {e}");
            std::process::exit(1);
        }
    };
    println!("file        : {path}");
    println!("size        : {} bytes ({:.2} GiB)", g.file_size, g.file_size as f64 / 1073741824.0);
    println!("version     : {}", g.version);
    println!("alignment   : {}", g.alignment);
    println!("data_offset : {}", g.data_offset);
    println!("metadata    : {} keys", g.metadata.len());
    println!("tensors     : {}", g.tensors.len());

    // Scalar metadata (skip huge arrays; summarize them by element count).
    let mut arrays: Vec<(String, usize)> = Vec::new();
    let mut scalars: BTreeMap<&str, String> = BTreeMap::new();
    for (k, v) in &g.metadata {
        match v {
            haomana_gguf::MetaValue::Array(a) => arrays.push((k.clone(), a.len())),
            other => {
                let s = match other {
                    haomana_gguf::MetaValue::String(s) => format!("{s:?}"),
                    haomana_gguf::MetaValue::F32(f) => format!("{f}"),
                    haomana_gguf::MetaValue::F64(f) => format!("{f}"),
                    x => x
                        .as_i64()
                        .map(|i| i.to_string())
                        .unwrap_or_else(|| format!("{x:?}")),
                };
                scalars.insert(k.as_str(), s);
            }
        }
    }
    println!("\n-- scalar metadata --");
    for (k, v) in &scalars {
        if v.len() > 100 {
            println!("{k}: {:.100}...", v);
        } else {
            println!("{k}: {v}");
        }
    }
    println!("\n-- array metadata --");
    for (k, n) in &arrays {
        println!("{k}: array[{n}]");
    }

    println!("\n-- tensor table (first 25) --");
    let mut total: u64 = 0;
    for t in &g.tensors {
        total += t.byte_size().unwrap_or(0);
        if t.name.len() > 44 {
            // print long names truncated in the listing
            println!(
                "{:.44} dims={:?} type={} bytes={}",
                t.name,
                t.dims,
                t.ggml_type,
                t.byte_size().map(|b| b.to_string()).unwrap_or_else(|| "?".into())
            );
        } else {
            println!(
                "{:<44} dims={:?} type={} bytes={}",
                t.name,
                t.dims,
                t.ggml_type,
                t.byte_size().map(|b| b.to_string()).unwrap_or_else(|| "?".into())
            );
        }
    }
    println!("... total {} tensors, accounted bytes ~{} ({:.2} GiB)", g.tensors.len(), total, total as f64 / 1073741824.0);

    let types: std::collections::BTreeMap<u32, (usize, u64)> = {
        let mut m = std::collections::BTreeMap::new();
        for t in &g.tensors {
            let e = m.entry(t.ggml_type).or_insert((0usize, 0u64));
            e.0 += 1;
            e.1 += t.byte_size().unwrap_or(0);
        }
        m
    };
    println!("\n-- type histogram --");
    for (ty, (n, bytes)) in types {
        println!("type {ty}: {n} tensors, {:.2} GiB", bytes as f64 / 1073741824.0);
    }

    if let Some(toks) = g.tokenizer_tokens() {
        println!("\ntokenizer tokens: {}", toks.len());
        for (i, t) in toks.iter().take(5).enumerate() {
            println!("  [{i}] {t:?}");
        }
    }
    if let Some(types) = g.tokenizer_token_types() {
        println!("tokenizer token types: {}", types.len());
    }
}
