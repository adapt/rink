//! Spatial merge order and pixel normalization from Qwen's image processor.
use anyhow::{Result, ensure};
use image::{
    ImageBuffer, RgbImage,
    imageops::{FilterType, resize},
};
pub const PATCH_TOKEN: u32 = 248056;
pub const VISION_START: u32 = 248053;
pub const VISION_END: u32 = 248054;

pub fn grid(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(
        width > 0 && height > 0 && width.max(height) as f64 / width.min(height) as f64 <= 200.,
        "unsupported Qwen4 image aspect ratio"
    );
    let w = width as f64;
    let h = height as f64;
    let mut x = (w / 32.).round_ties_even().max(1.);
    let mut y = (h / 32.).round_ties_even().max(1.);
    let area = x * y * 1024.;
    if area > 16777216. {
        let scale = (16777216. / (w * h)).sqrt();
        x = (w * scale / 32.).floor().max(1.);
        y = (h * scale / 32.).floor().max(1.);
    } else if area < 65536. {
        let scale = (65536. / (w * h)).sqrt();
        x = (w * scale / 32.).ceil();
        y = (h * scale / 32.).ceil();
    }
    Ok((x as usize, y as usize))
}
pub struct Image {
    pub(crate) width: usize,
    pub(crate) height: usize,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) patches: Vec<f32>,
}
impl Image {
    pub fn from_rgba(w: usize, h: usize, rgba: &[u8]) -> Result<Self> {
        let (width, height) = grid(w, h)?;
        ensure!(
            w.checked_mul(h).and_then(|n| n.checked_mul(4)) == Some(rgba.len()),
            "invalid RGBA dimensions"
        );
        let rgb: Vec<u8> = rgba
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let img: RgbImage =
            ImageBuffer::from_raw(u32::try_from(w)?, u32::try_from(h)?, rgb).unwrap();
        let pixels = resize(
            &img,
            (width * 32) as u32,
            (height * 32) as u32,
            FilterType::CatmullRom,
        );
        // A still image is duplicated along the two-frame patch axis. The
        // patch projection sums its two temporal weight slices at load time.
        let mut patches = Vec::with_capacity(width * height * 4 * 768);
        for y in 0..height {
            for x in 0..width {
                for dy in 0..2 {
                    for dx in 0..2 {
                        for c in 0..3 {
                            for py in 0..16 {
                                for px in 0..16 {
                                    let p = pixels.get_pixel(
                                        (32 * x + 16 * dx + px) as u32,
                                        (32 * y + 16 * dy + py) as u32,
                                    );
                                    patches.push(f32::from(p[c]) * (2. / 255.) - 1.);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            width,
            height,
            patches,
        })
    }
    pub fn tokens(&self) -> usize {
        self.width * self.height
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn patch_order_matches_the_two_by_two_spatial_merger() {
        let width = 256;
        let rgba: Vec<u8> = (0..width * width)
            .flat_map(|i| [(i % width / 16) as u8, (i / width / 16) as u8, 255, 255])
            .collect();
        let image = Image::from_rgba(width, width, &rgba).unwrap();
        assert_eq!(image.tokens(), 64);
        let patch =
            |p: usize, c: usize| ((image.patches[p * 768 + c * 256] + 1.) * 127.5).round() as u8;
        assert_eq!(
            (0..5)
                .map(|p| (patch(p, 0), patch(p, 1)))
                .collect::<Vec<_>>(),
            [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)]
        );
    }
}
