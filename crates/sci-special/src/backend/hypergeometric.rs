//! Hypergeometric functions reusing Bessel kernels and shared precision arithmetic.
use crate::backend::{StrErr, double_double::Dd};
use sci_core::Float;

// For b >= 1/2 and |z| <= 12, term k is bounded by 48^k/(2k)!.
// Evaluate the small tail in binary64 and use compensated Horner steps
// for the cancellation-sensitive leading terms. The k=16 bound is <4e-9
// and the k=29 bound is <1e-29. Leave near-zeros to the full series.
pub(crate) fn short_0f1(b: f64, z: f64) -> Option<f64> {
    if !(0.5..=128.0).contains(&b) || !(-12.0..0.0).contains(&z) {
        return None;
    }
    let mut tail = 1.0;
    for k in (17..=28).rev() {
        tail = 1.0 + tail * (z / ((b + (k - 1) as f64) * k as f64));
    }
    // Carry the residual of 1 + z*tail/denominator into the next step.
    // The two fused operations recover multiplication and division errors.
    let mut error = 0.0;
    for k in (1..=16).rev() {
        let d = Dd::sum(b, (k - 1) as f64).mul_small(k as f64);
        let product = z * tail;
        let q = product / d.hi;
        let residual = z.mul_add(tail, -product) + (-q).mul_add(d.hi, product);
        let next = Dd::sum(1.0, q);
        error = next.lo + (residual + (z * error - q * d.lo)) / d.hi;
        tail = next.hi;
    }
    let value = tail + error;
    (value.abs() > 1e-6).then_some(value)
}

// For small parameters, bound the tail of the compensated defining series
// directly. Keep the backend's 8 eps per step roundoff budget and 1e-13 target.
pub(crate) fn short_2f1(a: f64, b: f64, c: f64, x: f64) -> Option<f64> {
    if !(-2.0..=2.0).contains(&a)
        || !(-2.0..=2.0).contains(&b)
        || !(0.5..=128.0).contains(&c)
        || !(-1.0..=0.875).contains(&x)
    {
        return None;
    }
    if x == 0.0 || a == 0.0 || b == 0.0 {
        return Some(1.0);
    }
    // Pfaff's transformation halves the maximum argument for negative x.
    // Transform the larger parameter to keep the new numerator small.
    let (a, b) = (a.min(b), a.max(b));
    let (b, z) = if x < -0.25 {
        (c - b, x / (x - 1.0))
    } else {
        (b, x)
    };
    let (mut term, mut sum, mut correction, mut weighted) = (1.0, 1.0, 0.0, 1.0);
    for k in 0..256 {
        let n = k as f64;
        term *= (a + n) * (b + n) * z / ((c + n) * (n + 1.0));
        let adjusted = term - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
        weighted += (n + 2.0) * term.abs();
        if k >= 1 && term.abs() <= 1e-14 * sum.abs() {
            // Each subsequent positive factor ratio lies between its next
            // value and one. Reject cancellation before applying the prefactor.
            let j = n + 1.0;
            let ratio = z.abs() * ((j + a) / (j + 1.0)).max(1.0) * ((j + b) / (j + c)).max(1.0);
            if ratio < 1.0 && term.abs() * ratio <= 1e-14 * sum.abs() * (1.0 - ratio) {
                if 8.0 * f64::EPSILON * weighted > 8e-14 * sum.abs() {
                    return None;
                }
                return Some(if z == x {
                    sum
                } else {
                    (1.0 - x).powf(-a) * sum
                });
            }
        }
    }
    None
}

const ERROR: StrErr =
    "hyp0f1: Requires finite arguments and a parameter outside the nonpositive integers.";

fn validate(v: f64) -> Result<(), StrErr> {
    if !v.is_finite() || (v <= 0.0 && v == v.floor()) {
        Err(ERROR)
    } else {
        Ok(())
    }
}
/// Double-double power series for real `z`. Returns `None` when the series
/// is outside its range or loses too much precision to cancellation.
/// Full-precision anchors retain terms to 1e-32 and require a 1e-26 relative
/// roundoff estimate; ordinary scalar evaluation keeps its existing thresholds.
pub(super) fn series_real<const FULL_PRECISION: bool>(v: f64, z: f64) -> Option<Dd> {
    let norm = z.abs();
    if norm > 100.0 && !(v > 0.0 && norm / v < 16.0) {
        return None;
    }
    let mut real = Dd::from(1.0);
    // Positive and negative terms are accumulated separately, so every
    // accumulation is the cheaper same-sign double-double addition; one full
    // addition combines them at the end.
    let (mut positive, mut negative) = (real, Dd::from(0.0));
    let mut peak: f64 = 1.0;
    for k in 1..=4096 {
        // term_k = term_(k-1) z / ((v + k - 1) k); v + k - 1 is exact in
        // double-double and the integer factor k needs no promotion.
        let kf = k as f64;
        let denominator = Dd::sum(v, kf - 1.0).mul_f64(kf);
        real = real.mul_f64(z).div_dd(denominator);
        if real.hi >= 0.0 {
            positive = positive.add_same_sign(real);
        } else {
            negative = negative.add_same_sign(real);
        }
        let term = real.hi.abs();
        let magnitude = (positive.hi + negative.hi).abs();
        peak = peak.max(term);
        if !magnitude.is_finite() {
            return None;
        }
        // Once the next ratio |z| / ((v + k) (k + 1)) is below one half, the
        // remaining tail is at most twice the current term, so terms below
        // 1e-20 of the sum are beyond binary64 resolution.
        let tail_bounded = (v + kf) * (kf + 1.0) > 2.0 * norm;
        let tolerance = if FULL_PRECISION { 1e-32 } else { 1e-20 };
        if (tail_bounded && term <= tolerance * magnitude)
            || term <= 1e-32 * magnitude
            || term == 0.0
        {
            let sum = positive + negative;
            let accuracy = if FULL_PRECISION { 1e-26 } else { 1e-13 };
            if peak * 1e-30 > accuracy * sum.hi.abs() {
                return None;
            }
            return Some(sum);
        }
    }
    None
}

// Certify compensated binary64 summation using an absolute-term forward-error
// bound. The same bound works for alternating terms, provided the final result
// is not too small relative to the term magnitudes; cancellation-sensitive
// cases fall through to the existing double-double/Bessel kernels.
fn compensated_series(v: f64, z: f64) -> Option<f64> {
    if v <= 0.0 || !(-10.0..=100.0).contains(&z) {
        return None;
    }
    let (mut term, mut sum, mut correction, mut weighted) = (1.0, 1.0, 0.0, 2.0);
    for k in 1..=256 {
        let kf = k as f64;
        term *= z / ((v + (kf - 1.0)) * kf);
        let adjusted = term - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
        // Four rounded operations per term, and two eps for compensated sum.
        weighted += (4.0 * kf + 2.0) * term.abs();
        if !sum.is_finite() {
            return None;
        }
        if (v + kf) * (kf + 1.0) > 2.0 * z.abs() && term.abs() <= 0.125 * f64::EPSILON * sum.abs() {
            // gamma_(4k) <= (4k)*eps/(1-1024*eps), since k <= 256.
            let error = f64::EPSILON * weighted / (1.0 - 1024.0 * f64::EPSILON) + 2.0 * term.abs();
            return (error <= 16.0 * f64::EPSILON * sum.abs()).then_some(sum);
        }
    }
    None
}

fn real_kernel(v: f64, z: f64) -> Result<f64, StrErr> {
    validate(v)?;
    if !z.is_finite() {
        return Err(ERROR);
    }
    if z == 0.0 {
        return Ok(1.0);
    }
    // Large negative arguments with |z| > v have strongly alternating
    // terms. The strict binary64 error bound usually rejects this region;
    // go directly to the higher-precision series to avoid a redundant pass.
    let cancellation_prone = v > 0.0 && z < -3.0 && v < -z;
    if !cancellation_prone && let Some(value) = compensated_series(v, z) {
        return Ok(value);
    }
    if let Some(value) = series_real::<false>(v, z) {
        return Ok(value.hi);
    }
    let root = z.abs().sqrt();
    let bessel = if z > 0.0 {
        crate::backend::bessel::ive(v - 1.0, 2.0 * root)?
    } else {
        crate::backend::cyl_bessel_j(v - 1.0, 2.0 * root)?
    };
    if bessel == 0.0 {
        return Err("hyp0f1: Bessel kernel underflow prevents reliable rescaling.");
    }
    let logarithm = crate::backend::cephes64::lgam(v)
        + (1.0 - v) * root.ln()
        + if z > 0.0 { 2.0 * root } else { 0.0 };
    Ok((logarithm + bessel.abs().ln()).exp() * crate::backend::gammasgn(v)? * bessel.signum())
}

// Taylor continuation across the real axis from z*f''+v*f'-f=0.
// Keeping powers of the transverse displacement inside the recurrence avoids
// subtracting almost equal Bessel phases to obtain a small imaginary component.

/// Confluent hypergeometric limit function 0F1(;v;z) for real arguments.
///
/// Requires finite arguments; nonpositive integer `v` is a pole. Uses
/// double-double series near zero and exponentially scaled Bessel kernels
/// elsewhere, combining prefactors logarithmically to avoid intermediate overflow.
pub fn hyp0f1<T: Float>(v: T, z: T) -> Result<T, StrErr> {
    let v = v.to_f64().ok_or(ERROR)?;
    let z = z.to_f64().ok_or(ERROR)?;
    crate::backend::utils::finish(real_kernel(v, z)?, ERROR)
}

#[cfg(test)]
mod tests {
    use super::{compensated_series, real_kernel};

    #[test]
    fn negative_shortcut_preserves_any_certified_binary64_result() {
        // The expensive fallback must agree whenever the previous, stricter
        // binary64 bound could certify the result, even outside benchmark inputs.
        let parameters = [0.01, 0.05, 0.125, 0.5, 1.0, 1.5, 2.5, 3.0, 5.0, 10.0, 25.0];
        let arguments = [
            -3.0000001, -3.001, -3.01, -3.1, -3.25, -3.5, -4.0, -5.0, -7.5, -10.0, -20.0, -50.0,
            -100.0,
        ];
        for v in parameters {
            for z in arguments {
                if v < -z {
                    let candidate = real_kernel(v, z).unwrap();
                    if let Some(certified) = compensated_series(v, z) {
                        assert!(
                            (candidate - certified).abs()
                                <= 4e-13 * candidate.abs().max(certified.abs()).max(1.0),
                            "0F1(;{v};{z})={candidate}, certified={certified}"
                        );
                    }
                }
            }
        }
    }
}
