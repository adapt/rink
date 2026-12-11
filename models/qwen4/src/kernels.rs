use anyhow::Result;
use rink_core::{Accelerator, Argument, KernelSource};
use rink_metal::{Metal, MetalBuffer as B, MetalKernel};
use std::collections::HashMap;

pub struct Kernels(HashMap<&'static str, MetalKernel>);
impl Kernels {
    pub fn new(d: &mut Metal) -> Result<Self> {
        let source = KernelSource {
            name: "qwen4-35b",
            metal: Some(concat!(
                include_str!("kernels.metal"),
                "\n",
                include_str!("vision.metal")
            )),
            cuda: None,
            subgroup_size: Some(32),
        };
        let mut map = HashMap::new();
        for name in [
            "vision_mm",
            "vision_position",
            "vision_norm",
            "vision_rope",
            "vision_attention",
            "pack4",
            "project",
            "project4",
            "project_mm",
            "expert_groups",
            "expert_tiles",
            "expand",
            "norm",
            "norm_decode",
            "project_split",
            "mix",
            "inject",
            "conv",
            "delta",
            "gate_norm",
            "route",
            "swiglu",
            "combine",
            "ple_gate",
            "ple_add",
            "rope_cache",
            "index_cache",
            "compress",
            "index_score",
            "select_blocks",
            "attention",
            "attn_finish",
            "argmax_part",
            "argmax",
        ] {
            map.insert(name, d.compile(&source, name)?);
        }
        Ok(Self(map))
    }
    // All callers are internal. Tensor shapes are checked at load, token IDs
    // and cache bounds before encoding each batch. p holds kernel dimensions.
    pub fn run(
        &self,
        d: &mut Metal,
        name: &str,
        buffers: &[&B],
        p: &[usize],
        threads: usize,
        group: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            buffers.len() <= 9 && p.len() <= 12,
            "invalid Qwen4 Metal argument count"
        );
        let mut args = std::array::from_fn::<_, 10, _>(|_| Argument::Skip);
        let mut params = [0u32; 12];
        for (dst, &src) in params.iter_mut().zip(p) {
            *dst = u32::try_from(src)?;
        }
        for (a, b) in args.iter_mut().zip(buffers) {
            *a = Argument::Buffer(*b);
        }
        args[9] = Argument::Bytes(bytemuck::cast_slice(&params));
        unsafe { d.dispatch(&self.0[name], &args, threads, group) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn routed_q4_projection_matches_scalar_dot_products() -> Result<()> {
        let mut d = Metal::new()?;
        let kernels = Kernels::new(&mut d)?;
        let (cols, rows, experts) = (512, 32, 8);
        // Use exactly representable group minima and steps. Distinct rows,
        // experts and input vectors catch incorrect byte strides and routing.
        let weights: Vec<u16> = (0..cols * rows * experts)
            .map(|i| {
                bf16::from_f32(((i / 64) % 3) as f32 + ((i + i / cols) % 16) as f32 * 0.25)
                    .to_bits()
            })
            .collect();
        let w = d.upload(bytemuck::cast_slice(&weights))?;
        let groups = weights.len() / 64;
        let packed = d.allocate(groups * 36)?;
        kernels.run(&mut d, "pack4", &[&packed, &w], &[groups], groups * 32, 128)?;
        let ids = [3u32, 7, 1, 6, 4, 2, 0, 5];
        let routes = d.upload(bytemuck::cast_slice(&ids))?;
        let x: Vec<f32> = (0..cols * 8)
            .map(|i| ((i * 7 + i / cols) % 17) as f32 - 8.)
            .collect();
        let input = d.upload(bytemuck::cast_slice(&x))?;
        let out = d.allocate(rows * 8 * 4)?;
        for (kernel, rows_per_simd) in [("project", 1), ("project4", 4)] {
            for routed in [0, 1] {
                kernels.run(
                    &mut d,
                    kernel,
                    &[&out, &packed, &input, &routes],
                    &[cols, rows, 1, 8, routed, 0, 0],
                    rows * 8 * 32 / rows_per_simd,
                    128,
                )?;
                let mut got = vec![0f32; rows * 8];
                d.read_into(&out, bytemuck::cast_slice_mut(&mut got))?;
                for (choice, &expert) in ids.iter().enumerate() {
                    for r in 0..rows {
                        let offset = (expert as usize * rows + r) * cols;
                        let expected: f32 = (0..cols)
                            .map(|i| {
                                bf16::from_bits(weights[offset + i]).to_f32()
                                    * x[routed * choice * cols + i]
                            })
                            .sum();
                        assert_eq!(got[choice * rows + r], expected);
                    }
                }
            }
        }
        // An incomplete final tile must use the real token stride.
        let n = 19;
        let x: Vec<f32> = (0..n * cols)
            .map(|i| ((i / cols + 3 * i) % 15) as f32 - 7.)
            .collect();
        let input = d.upload(bytemuck::cast_slice(&x))?;
        let out = d.allocate(n * rows * 4)?;
        kernels.run(
            &mut d,
            "project_mm",
            &[&out, &packed, &input, &routes, &routes],
            &[cols, rows, n, 1, 0, 0, 0],
            n.div_ceil(16) * 256,
            256,
        )?;
        let mut got = vec![0f32; n * rows];
        d.read_into(&out, bytemuck::cast_slice_mut(&mut got))?;
        for t in 0..n {
            for r in 0..rows {
                let expected: f32 = (0..cols)
                    .map(|i| bf16::from_bits(weights[r * cols + i]).to_f32() * x[t * cols + i])
                    .sum();
                assert_eq!(got[t * rows + r], expected);
            }
        }
        let split = d.allocate(3 * rows * 4)?;
        kernels.run(
            &mut d,
            "project_split",
            &[&split, &packed, &input],
            &[cols, rows, 3, 1, 0, 0, 2],
            3 * rows * 256,
            256,
        )?;
        let mut small = vec![0f32; 3 * rows];
        d.read_into(&split, bytemuck::cast_slice_mut(&mut small))?;
        assert_eq!(small, got[2 * rows..5 * rows]);
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn sparse_attention_selects_complete_blocks_and_breaks_ties() -> Result<()> {
        let mut d = Metal::new()?;
        let kernels = Kernels::new(&mut d)?;
        let groups = 773;
        let scores: Vec<f32> = (0..groups).map(|i| ((i * 73) % 51) as f32).collect();
        let input = d.upload(bytemuck::cast_slice(&scores))?;
        let out = d.allocate(512 * 4)?;
        kernels.run(
            &mut d,
            "select_blocks",
            &[&out, &input],
            &[1, groups * 4 - 1, groups],
            256,
            256,
        )?;
        let mut selected = [0u32; 512];
        d.read_into(&out, bytemuck::cast_slice_mut(&mut selected))?;
        let mut expected: Vec<_> = (0..groups as u32).collect();
        expected.sort_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        selected.sort();
        expected.truncate(512);
        expected.sort();
        assert_eq!(selected.as_slice(), expected);
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn sparse_attention_reads_selected_blocks_and_the_incomplete_tail() -> Result<()> {
        use half::f16;
        let mut d = Metal::new()?;
        let k = Kernels::new(&mut d)?;
        let end = 2057usize;
        // Omit the first two complete blocks. The last, incomplete block
        // contributes independently of the 2,048-token budget.
        let selected: Vec<u32> = (2..514).collect();
        let selected = d.upload(bytemuck::cast_slice(&selected))?;
        let q = d.allocate(4096 * 4)?;
        let qg = d.allocate(8192 * 4)?;
        let keys = d.allocate(end * 512 * 2)?;
        let values: Vec<u16> = (0..end * 512)
            .map(|i| f16::from_f32((i / 512 % 127 + i % 512 / 256) as f32).to_bits())
            .collect();
        let values = d.upload(bytemuck::cast_slice(&values))?;
        let tiles = 65;
        let partial = d.allocate(16 * tiles * 260 * 4)?;
        let out = d.allocate(4096 * 4)?;
        let p = [1, end - 1, tiles];
        k.run(
            &mut d,
            "attention",
            &[&partial, &q, &keys, &values, &selected],
            &p,
            16 * tiles * 32,
            128,
        )?;
        k.run(
            &mut d,
            "attn_finish",
            &[&out, &partial, &qg],
            &p,
            16 * 32,
            128,
        )?;
        let mut got = vec![0f32; 4096];
        d.read_into(&out, bytemuck::cast_slice_mut(&mut got))?;
        let mean = (8..end).map(|i| (i % 127) as f32).sum::<f32>() / (end - 8) as f32;
        for (i, &v) in got.iter().enumerate() {
            assert!((v - 0.5 * (mean + (i / 2048) as f32)).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gated_delta_prefill_matches_a_scalar_recurrence() -> Result<()> {
        let mut d = Metal::new()?;
        let k = Kernels::new(&mut d)?;
        let n = 4;
        let values: Vec<f32> = (0..n * 8192)
            .map(|i| ((i * 17 + i / 8192 * 11) % 67) as f32 / 33. - 1.)
            .collect();
        let qkv = d.upload(bytemuck::cast_slice(&values))?;
        let ab = d.allocate(n * 32 * 4)?;
        let dt = d.allocate(32 * 4)?;
        let rate = d.upload(bytemuck::cast_slice(&[1f32; 32]))?;
        let state = d.allocate(32 * 128 * 128 * 4)?;
        let out = d.allocate(n * 4096 * 4)?;
        k.run(
            &mut d,
            "delta",
            &[&out, &qkv, &ab, &ab, &rate, &dt, &state],
            &[n, 0],
            32 * 128 * 32,
            128,
        )?;
        let mut got = vec![0f32; n * 4096];
        d.read_into(&out, bytemuck::cast_slice_mut(&mut got))?;
        for h in [0, 1, 18, 31] {
            for v in [0, 73, 127] {
                let mut s = [0f32; 128];
                for t in 0..n {
                    let start = t * 8192 + h / 2 * 128;
                    let q = &values[start..start + 128];
                    let key = &values[start + 2048..start + 2176];
                    let norm = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let qn = norm(q) * 128f32.sqrt();
                    let kn = norm(key);
                    s.iter_mut().for_each(|v| *v *= 0.5);
                    let read = s.iter().zip(key).map(|(s, k)| s * k / kn).sum::<f32>();
                    let update = 0.5 * (values[t * 8192 + 4096 + h * 128 + v] - read);
                    for i in 0..128 {
                        s[i] += key[i] / kn * update;
                    }
                    let y = s.iter().zip(q).map(|(s, q)| s * q / qn).sum::<f32>();
                    assert!((y - got[t * 4096 + h * 128 + v]).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn vision_projection_handles_partial_tiles_and_residuals() -> Result<()> {
        let mut d = Metal::new()?;
        let k = Kernels::new(&mut d)?;
        let (cols, rows, n) = (48, 37, 19);
        let weights: Vec<u16> = (0..cols * rows)
            .map(|i| bf16::from_f32(((i * 3) % 7) as f32 - 3.).to_bits())
            .collect();
        let inputs: Vec<f32> = (0..cols * n).map(|i| ((i * 5) % 9) as f32 - 4.).collect();
        let residual: Vec<f32> = (0..rows * n).map(|i| (i % 11) as f32).collect();
        let w = d.upload(bytemuck::cast_slice(&weights))?;
        let x = d.upload(bytemuck::cast_slice(&inputs))?;
        let out = d.upload(bytemuck::cast_slice(&residual))?;
        let bias = d.upload(bytemuck::cast_slice(&vec![0.5f32; rows]))?;
        k.run(
            &mut d,
            "vision_mm",
            &[&out, &w, &x, &bias, &out],
            &[cols, rows, n, 1],
            n.div_ceil(16) * rows.div_ceil(32) * 256,
            256,
        )?;
        let mut got = vec![0f32; n * rows];
        d.read_into(&out, bytemuck::cast_slice_mut(&mut got))?;
        for t in 0..n {
            for r in 0..rows {
                let dot: f32 = (0..cols)
                    .map(|c| inputs[t * cols + c] * bf16::from_bits(weights[r * cols + c]).to_f32())
                    .sum();
                assert_eq!(got[t * rows + r], dot + 0.5 + residual[t * rows + r]);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn grouped_experts_match_individual_routed_projections() -> Result<()> {
        let mut d = Metal::new()?;
        let k = Kernels::new(&mut d)?;
        let (n, cols, rows) = (65, 64, 32);
        let ids: Vec<u32> = (0..n * 8)
            .map(|s| ((s % 8 + s / 8 % 19) % 24) as u32)
            .collect();
        let ids = d.upload(bytemuck::cast_slice(&ids))?;
        let groups = d.allocate(256 * (n + 1) * 4)?;
        let tiles = d.allocate((1 + n * 8) * 4)?;
        k.run(
            &mut d,
            "expert_groups",
            &[&groups, &ids],
            &[n],
            256 * 32,
            128,
        )?;
        k.run(&mut d, "expert_tiles", &[&tiles, &groups], &[n], 32, 32)?;
        let raw: Vec<_> = (0..24 * rows * cols)
            .map(|i| bf16::from_f32((i % 13) as f32 / 4. - 1.).to_bits())
            .collect();
        let raw = d.upload(bytemuck::cast_slice(&raw))?;
        let packed = d.allocate(24 * rows * 36)?;
        k.run(
            &mut d,
            "pack4",
            &[&packed, &raw],
            &[24 * rows],
            24 * rows * 32,
            128,
        )?;
        let x: Vec<_> = (0..n * 8 * cols).map(|i| (i % 17) as f32 - 8.).collect();
        let input = d.upload(bytemuck::cast_slice(&x))?;
        let out = d.allocate(n * 8 * rows * 4)?;
        for per_slot in [0, 1] {
            let p = [cols, rows, n, 8, per_slot, 0, 0];
            k.run(
                &mut d,
                "project4",
                &[&out, &packed, &input, &ids],
                &p,
                n * 8 * rows * 8,
                128,
            )?;
            let mut expected = vec![0f32; n * 8 * rows];
            d.read_into(&out, bytemuck::cast_slice_mut(&mut expected))?;
            let grouped = d.allocate(n * 8 * rows * 4)?;
            k.run(
                &mut d,
                "project_mm",
                &[&grouped, &packed, &input, &groups, &tiles],
                &p,
                (256 + n / 2) * 256,
                256,
            )?;
            let mut got = vec![0f32; expected.len()];
            d.read_into(&grouped, bytemuck::cast_slice_mut(&mut got))?;
            assert!(got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.001));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn router_normalizes_the_eight_selected_experts_with_stable_ties() -> Result<()> {
        let mut d = Metal::new()?;
        let k = Kernels::new(&mut d)?;
        let scores: Vec<f32> = (0..512)
            .map(|i| ((i * 7 + i / 256) % 73) as f32 / 8.)
            .collect();
        let logits = d.upload(bytemuck::cast_slice(&scores))?;
        let ids = d.allocate(16 * 4)?;
        let probs = d.allocate(16 * 4)?;
        k.run(&mut d, "route", &[&ids, &probs, &logits], &[2], 64, 32)?;
        let mut got = [0u32; 16];
        let mut weights = [0f32; 16];
        d.read_into(&ids, bytemuck::cast_slice_mut(&mut got))?;
        d.read_into(&probs, bytemuck::cast_slice_mut(&mut weights))?;
        for t in 0..2 {
            let s = &scores[t * 256..][..256];
            let mut order: Vec<u32> = (0..256).collect();
            order.sort_by(|&a, &b| s[b as usize].total_cmp(&s[a as usize]).then(a.cmp(&b)));
            assert_eq!(&got[t * 8..][..8], &order[..8]);
            let total: f32 = order[..8].iter().map(|&id| s[id as usize].exp()).sum();
            for i in 0..8 {
                assert!((weights[t * 8 + i] - s[order[i] as usize].exp() / total).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
