//! Tokenizer helper for offline traces: encode a UTF-8 prompt file to token
//! ids or decode ids back to text.
//!
//!   tok_dump encode <model.gguf> <prompt.txt>   -> comma-separated ids on stdout
//!   tok_dump decode <model.gguf> <ids.txt>      -> text on stdout

use haomana_gguf::tokenizer::Tokenizer;
use haomana_gguf::Gguf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: tok_dump encode|decode <model.gguf> <file>");
        std::process::exit(2);
    }
    let g = Gguf::open(&a[2]).expect("open model");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let text = std::fs::read_to_string(&a[3]).expect("read input file");
    match a[1].as_str() {
        "encode" => {
            let ids = tok.encode(&text);
            let s: Vec<String> = ids.iter().map(|v| v.to_string()).collect();
            println!("{}", s.join(","));
            eprintln!("[tok_dump] {} chars -> {} tokens", text.chars().count(), ids.len());
        }
        "decode" => {
            let ids: Vec<u32> = text
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().expect("token id"))
                .collect();
            print!("{}", tok.decode(&ids));
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    }
}
