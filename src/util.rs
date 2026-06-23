//! Small helpers shared across the crate.

use indicatif::ProgressStyle;

/// Convert a `usize` to `u64`, saturating at `u64::MAX` if it does not fit.
pub(crate) fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Convert a `u64` count to `f64` for metric math. The conversion only loses
/// precision past 2^53, far beyond any realistic confusion-matrix count.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

/// Build a bar `ProgressStyle` from a template, falling back to the default bar
/// if the template is invalid. Every bar in the crate uses the `"=> "` progress
/// characters, so only the template differs between call sites.
pub(crate) fn progress_style(template: &str) -> ProgressStyle {
    match ProgressStyle::with_template(template) {
        Ok(style) => style,
        Err(_) => ProgressStyle::default_bar(),
    }
    .progress_chars("=> ")
}
