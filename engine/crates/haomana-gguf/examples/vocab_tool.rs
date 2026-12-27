//! Vocab / frequency helper for draft-head short-table experiments.
//!   vocab_tool dump <model.gguf> <out.tsv>
//!   vocab_tool freq <model.gguf> <out.tsv> <file>...

use haomana_gguf::tokenizer::Tokenizer;
use haomana_gguf::Gguf;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: vocab_tool dump <gguf> <out.tsv> | freq <gguf> <out.tsv> <file>...");
        std::process::exit(2);
    }
    let g = Gguf::open(&args[2]).expect("open gguf");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let n = tok.tokens.len();
    match args[1].as_str() {
        "dump" => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3]).unwrap());
            for i in 0..n {
                let ty = tok.token_types.get(i).copied().unwrap_or(-1);
                writeln!(f, "{}\t{}\t{:?}", i, ty, tok.tokens[i]).unwrap();
            }
            eprintln!("dumped {} tokens", n);
        }
        "freq" => {
            let mut counts = vec![0u64; n];
            let mut total = 0u64;
            for path in &args[4..] {
                let text = match std::fs::read(path) {
                    Ok(b) => String::from_utf8_lossy(&b).into_owned(),
                    Err(e) => {
                        eprintln!("skip {path}: {e}");
                        continue;
                    }
                };
                for id in tok.encode(&text) {
                    if (id as usize) < n {
                        counts[id as usize] += 1;
                        total += 1;
                    }
                }
            }
            let mut order: Vec<usize> = (0..n).filter(|&i| counts[i] > 0).collect();
            order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
            let mut f = std::io::BufWriter::new(std::fs::File::create(&args[3]).unwrap());
            for i in order {
                writeln!(f, "{}\t{}\t{}", i, counts[i], counts[i] as f64 / total.max(1) as f64).unwrap();
            }
            eprintln!("tokens total={} distinct={}", total, args.len());
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    }
}
