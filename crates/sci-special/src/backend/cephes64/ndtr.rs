// Rust translation adapted from spec_math 0.1.6 (MIT); see LICENSES.
/*                                                     ndtr.c
 *
 *     Normal distribution function
 *
 *
 *
 * SYNOPSIS:
 *
 * double x, y, ndtr();
 *
 * y = ndtr( x );
 *
 *
 *
 * DESCRIPTION:
 *
 * Returns the area under the Gaussian probability density
 * function, integrated from minus infinity to x:
 *
 *                            x
 *                             -
 *                   1        | |          2
 *    ndtr(x)  = ---------    |    exp( - t /2 ) dt
 *               sqrt(2pi)  | |
 *                           -
 *                          -inf.
 *
 *             =  ( 1 + erf(z) ) / 2
 *             =  erfc(z) / 2
 *
 * where z = x/sqrt(2). Computation is via the functions
 * erf and erfc.
 *
 *
 * ACCURACY:
 *
 *                      Relative error:
 * arithmetic   domain     # trials      peak         rms
 *    IEEE     -13,0        30000       3.4e-14     6.7e-15
 *
 *
 * ERROR MESSAGES:
 *
 *   message         condition         value returned
 * erfc underflow    x > 37.519379347       0.0
 *
 */

/*
 * Cephes Math Library Release 2.2:  June, 1992
 * Copyright 1984, 1987, 1988, 1992 by Stephen L. Moshier
 * Direct inquiries to 30 Frost Street, Cambridge, MA 02140
 */

#![allow(clippy::excessive_precision)]

#[allow(unused_imports)]
use sci_core::Float;

use crate::backend::cephes64::consts::{M_SQRT1_2, MAXLOG, MINLOG};
use crate::backend::cephes64::polevl::{p1evl, polevl};

const P: [f64; 9] = [
    2.46196981473530512524E-10,
    5.64189564831068821977E-1,
    7.46321056442269912687E0,
    4.86371970985681366614E1,
    1.96520832956077098242E2,
    5.26445194995477358631E2,
    9.34528527171957607540E2,
    1.02755188689515710272E3,
    5.57535335369399327526E2,
];

const Q: [f64; 8] = [
    /* 1.00000000000000000000E0, */
    1.32281951154744992508E1,
    8.67072140885989742329E1,
    3.54937778887819891062E2,
    9.75708501743205489753E2,
    1.82390916687909736289E3,
    2.24633760818710981792E3,
    1.65666309194161350182E3,
    5.57535340817727675546E2,
];

const R: [f64; 6] = [
    5.64189583547755073984E-1,
    1.27536670759978104416E0,
    5.01905042251180477414E0,
    6.16021097993053585195E0,
    7.40974269950448939160E0,
    2.97886665372100240670E0,
];

const S: [f64; 6] = [
    /* 1.00000000000000000000E0, */
    2.26052863220117276590E0,
    9.39603524938001434673E0,
    1.20489539808096656605E1,
    1.70814450747565897222E1,
    9.60896809063285878198E0,
    3.36907645100081516050E0,
];

const T: [f64; 5] = [
    9.60497373987051638749E0,
    9.00260197203842689217E1,
    2.23200534594684319226E3,
    7.00332514112805075473E3,
    5.55923013010394962768E4,
];

const U: [f64; 5] = [
    /* 1.00000000000000000000E0, */
    3.35617141647503099647E1,
    5.21357949780152679795E2,
    4.59432382970980127987E3,
    2.26290000613890934246E4,
    4.92673942608635921086E4,
];

// $$\mathrm{ndtr}(x) = \frac{1}{\sqrt{2\,\pi}}\,\int_{-\infty}^{x}
// {\exp\left(-\frac{1}{2}\,t^2\right)\,dt} = \frac{1 + \mathrm{erf}(z)}{2} =
// \frac{\mathrm{erfc}(z)}{2}$$

pub fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        //sf_error("ndtr", SF_ERROR_DOMAIN, NULL);
        return f64::NAN;
    }

    let x = a * M_SQRT1_2;
    let z = x.abs();

    if a < -37.0 {
        // Evaluate the complete probability before rounding to subnormal
        // precision. Form the exponent from a rather than the rounded a/√2.
        return gaussian_tail(-0.5 * a, a, 0.5 * erfc_scaled(z));
    }

    if z < M_SQRT1_2 {
        return 0.5 + 0.5 * erf_unit(x);
    }
    let tail = 0.5
        * if z < 1.0 {
            1.0 - erf_unit(z)
        } else {
            erfc_large(z)
        };
    if x > 0.0 { 1.0 - tail } else { tail }
}

// $$\mathrm{erfc}(x)= 1 - \mathrm{erf}(x) = \frac{2}{\sqrt{\pi}}\int_{x}^{\infty}{\exp(-t^2)\,dt}$$

pub fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        //sf_error("erfc", SF_ERROR_DOMAIN, NULL);
        return f64::NAN;
    }

    let x = a.abs();

    if x < 1.0 {
        return 1.0 - erf_unit(a);
    }
    erfc_large(a)
}

// The callers have already handled NaN and |a| < 1.
fn erfc_large(a: f64) -> f64 {
    let x = a.abs();
    let z = -a * a;

    if z < -MAXLOG {
        return if a < 0.0 {
            2.0
        } else {
            gaussian_tail(-x, x, erfc_scaled(x))
        };
    }

    let z = z.exp();

    let (p, q) = if x < 8.0 {
        (polevl(x, &P, 8), p1evl(x, &Q, 8))
    } else {
        (polevl(x, &R, 5), p1evl(x, &S, 6))
    };

    let mut y = (z * p) / q;

    if a < 0.0 {
        y = 2.0 - y;
    }

    if y != 0.0 {
        y
    } else if a < 0.0 {
        // Underflow conditions
        2.0
    } else {
        0.0
    }
}

// The factor is positive and less than one. Splitting exp(left * right)
// keeps the intermediate products normal and rounds the final tail only once
// in the subnormal range. Recover the rounding error of the exponent with FMA.
fn gaussian_tail(left: f64, right: f64, factor: f64) -> f64 {
    let exponent = left * right;
    if exponent < MINLOG {
        return 0.0;
    }
    let correction = left.mul_add(right, -exponent);
    let half = (0.5 * exponent).exp();
    (half * factor * correction.exp()) * half
}

pub fn erf(x: f64) -> f64 {
    if x.abs() <= 1.0 {
        erf_unit(x)
    } else {
        (1.0 - erfc(x.abs())).copysign(x)
    }
}

#[inline]
fn erf_unit(x: f64) -> f64 {
    let z = x * x;
    x * polevl(z, &T, 4) / p1evl(z, &U, 5)
}

/// Positive-axis exp(x*x)*erfc(x) using the same rational approximation as erfc.
pub(crate) fn erfc_scaled(x: f64) -> f64 {
    if x == f64::INFINITY {
        return 0.0;
    }
    if x < 8.0 {
        polevl(x, &P, 8) / p1evl(x, &Q, 8)
    } else if x < 1e50 {
        polevl(x, &R, 5) / p1evl(x, &S, 6)
    } else {
        0.56418958354775628695 / x
    }
}
