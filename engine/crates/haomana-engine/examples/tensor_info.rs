//! Dump tensor type/geometry for a GGUF model (debug helper).
use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
fn main() {
    let path = std::env::args().nth(1).expect("usage: tensor_info model.gguf [prefix]");
    let pref = std::env::args().nth(2).unwrap_or_default();
    let g = Gguf::open(&path).expect("open");
    for t in &g.tensors {
        if !t.name.starts_with(&pref) {
            continue;
        }
        if let Ok(w) = Weight::new(&g, &t.name) {
            println!(
                "{:<44} ty={:<2} n={:<6} k={:<5} row_bytes={}",
                t.name, w.ty, w.nrows, w.ne0, w.row_bytes()
            );
        }
    }
}
