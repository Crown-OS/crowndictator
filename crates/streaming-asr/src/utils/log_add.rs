//! `ln(e^a + e^b)` without overflow, for merging hypothesis scores.

#[must_use]
pub fn log_add(a: f32, b: f32) -> f32 {
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    if low == f32::NEG_INFINITY {
        return high;
    }
    high + (low - high).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::log_add;

    #[test]
    fn adds_probabilities() {
        let sum = log_add(0.25f32.ln(), 0.5f32.ln());
        assert!((sum.exp() - 0.75).abs() < 1e-6);
        assert_eq!(log_add(f32::NEG_INFINITY, -1.0), -1.0);
    }
}
