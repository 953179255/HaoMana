//! Check the GGUF BPE tokenizer against reference token IDs produced by llama-tokenize.

use haomana_gguf::tokenizer::Tokenizer;
use haomana_gguf::Gguf;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".to_string());
    let g = Gguf::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let cases: Vec<(&str, Vec<u32>)> = vec![
        (
            "Hello world! 你好，世界！",
            vec![9419, 1814, 0, 220, 109266, 3709, 96748, 6115],
        ),
        (
            "The quick brown fox jumps over 13 lazy dogs. 2+2=4",
            vec![
                760, 3841, 13477, 37550, 33075, 888, 220, 16, 18, 15217, 12228, 13, 220, 17, 10, 17,
                28, 19,
            ],
        ),
        (
            "line1\nline2\n\n  indented\ttab",
            vec![1021, 16, 198, 1021, 17, 271, 220, 1214, 15397, 56196],
        ),
        (
            "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n",
            vec![248045, 846, 198, 109266, 248046, 198, 248045, 74455, 198],
        ),
    ];
    let mut ok = true;
    for (text, expect) in &cases {
        let got = tok.encode(text);
        if &got == expect {
            println!("[ok] {:?} -> {} tokens", text, got.len());
        } else {
            ok = false;
            println!("[FAIL] {:?}\n  got   {:?}\n  want  {:?}", text, got, expect);
            let mut line = String::new();
            for &id in &got {
                line.push_str(&format!("{id}:{:?} ", tok.token_text(id).unwrap_or("?")));
            }
            println!("  got tokens: {line}");
        }
        let dec = tok.decode(&got);
        if dec != *text {
            println!("  [note] decode roundtrip differs: {:?}", dec);
        }
    }
    println!(
        "special ids: im_start={:?} im_end={:?} eos={:?} bos={:?} pad={:?} tokens={} types:{}",
        tok.special_id("<|im_start|>"),
        tok.special_id("<|im_end|>"),
        tok.eos_id,
        tok.bos_id,
        tok.pad_id,
        tok.tokens.len(),
        tok.token_types.len()
    );
    // dump a few token strings to show the byte-level encoding form
    for id in [1814u32, 198, 271, 220, 56196] {
        println!("token[{id}] = {:?}", tok.token_text(id));
    }
    if !ok {
        std::process::exit(1);
    }
}
