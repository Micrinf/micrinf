//! Checks of the output vocabulary of the lm_head.

use super::*;

/// The output vocabulary ("vocabulary A") is whatever the dense file holds: `vocab_map` [V] (logits index -> token id)
/// and lm_head [V, ...]. The lm_head kernels compute 4 rows per simdgroup without a tail,
/// so V must be a multiple of 4; the block top-k kernels need TOPK real rows in a partial last block; the penalty
/// bitmap and argmax take any V.
pub(crate) fn check_vocab_a(vocab_a: usize, lm_rows: usize) -> Result<()> {
    if vocab_a != lm_rows {
        return Err(Error(format!("vocab_map has {vocab_a} entries but lm_head has {lm_rows} rows")));
    }
    if vocab_a == 0 || !vocab_a.is_multiple_of(4) {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: must be a positive multiple of 4 (lm_head GEMV)"
        )));
    }
    // the stage-1 top-k (kBlockTopkR / kPenTopk) takes TOPK candidates per block of BLOCK rows: a last block with
    // fewer real rows would rank its padding among them
    let tail = vocab_a % BLOCK;
    if tail != 0 && tail < TOPK {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: its last block of {tail} rows is below {TOPK} (lm_head top-k)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_vocabularies() {
        // the model's heads: a (148,104 rows; last block 648) and full (248,320; last block 512)
        assert!(check_vocab_a(148_104, 148_104).is_ok());
        assert!(check_vocab_a(248_320, 248_320).is_ok());
        assert!(check_vocab_a(4096, 4096).is_ok());
        assert!(check_vocab_a(148_104, 148_100).is_err());
        assert!(check_vocab_a(4098, 4098).is_err(), "not a multiple of 4");
        assert!(check_vocab_a(4096 + 60, 4096 + 60).is_err(), "a last block of 60 rows");
        assert!(check_vocab_a(4096 + 64, 4096 + 64).is_ok());
    }
}
