use haomana_gguf::tokenizer::Tokenizer;
use haomana_gguf::Gguf;
fn hex(s: &str) -> String { s.bytes().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().join(" ") }
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let g = Gguf::open(&path).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    for id in 248066..248071u32 {
        let s = t.token_text(id).unwrap_or("?");
        println!("tok {} bytes=[{}] type={:?}", id, hex(s), t.token_types.get(id as usize));
    }
    // strings built from bytes: 0x3c = '<'
    let no_space = format!("{}think{}", '<', '>');
    let with_space = format!(" {}think{}", '<', '>');
    let close = format!("{}/think{}", '<', '>');
    for s in [&no_space, &with_space, &close] {
        println!("s=[{}] -> ids={:?}", hex(s), t.encode(s));
    }
    // the literal from the gguf template: space + "think" word? build ' thinking' from bytes
    let w = format!(" {}ing", "think");
    println!("text=[{}] -> ids={:?}", hex(&w), t.encode(&w));
}
