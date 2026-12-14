use haomana_engine::cpu::Model;
fn main() {
    let m = Model::load("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf", Some("../strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")).unwrap();
    let user = std::env::args().nth(1).unwrap_or("用一句话解释什么是推理引擎。".into());
    let mut s = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    s.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n"));
    s.push_str("<|im_start|>assistant\n");
    s.push_str("<\x74hink>");
    s.push_str("</\x74hink>");
    let ids = m.tok.encode(&s);
    println!("len={} ids={:?}", ids.len(), ids);
    for &i in &ids { print!("{:?} ", m.tok.token_text(i).unwrap_or("?")); }
    println!();
}
