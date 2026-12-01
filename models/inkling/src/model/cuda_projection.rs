use super::*;

impl<A: Accelerator> Inkling<A> {
    pub(super) fn cuda_projection(
        &mut self,
        y: &A::Buffer,
        w: &Weight<A::Buffer>,
        x: &A::Buffer,
        rows: usize,
        cols: usize,
        offset: usize,
    ) -> Result<bool> {
        if self.native_dense_prefill(y, w, x, rows, cols, offset)? {
            return Ok(true);
        }
        if self.batch >= 64 && rows >= 1024 && w.dtype == 1 && cols % 32 == 0 && offset % 4 == 0 {
            self.run(
                "matmul_cuda_bf16",
                &[y, &w.buffer, x],
                &[rows, cols, w.dtype, self.batch, offset],
                &[],
                rows.div_ceil(64) * self.batch.div_ceil(32) * 128,
                128,
            )?;
            return Ok(true);
        }
        if self.batch == 1
            && (cols % 4 != 0 || rows < 128)
            && w.dtype == 1
            && matches!(cols, 2304 | 4608)
        {
            self.run(
                "matvec_bf16_cooperative",
                &[y, &w.buffer, x],
                &[rows, cols, w.dtype, 1, offset],
                &[],
                rows * 256,
                256,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Project three BF16 components in one GEMM. A BF16 weight is exact and
    /// the three components preserve the precision of the FP32 activation.
    fn native_dense_prefill(
        &mut self,
        output: &A::Buffer,
        weight: &Weight<A::Buffer>,
        input: &A::Buffer,
        rows: usize,
        cols: usize,
        offset: usize,
    ) -> Result<bool> {
        if !self.device.has_bf16_matmul()
            || self.batch < 32
            || weight.dtype != 1
            || rows < 16
            || cols % 2 != 0
            || offset % 2 != 0
        {
            return Ok(false);
        }
        let elements = self.batch * cols;
        let outputs = self.batch * rows;
        let split_bytes = 3 * elements * 2;
        let products_start = split_bytes.next_multiple_of(256);
        let products_bytes = 3 * outputs * 4;
        let total = products_start + products_bytes;
        let scratch = self.projection_workspace(total)?;
        let split = scratch.view(0, split_bytes)?;
        let products = scratch.view(products_start, products_bytes)?;
        self.split_bf16(&split, input, elements, offset)?;
        // SAFETY: split holds three initialized B x K matrices. The packed
        // weights are N x K and the disjoint scratch view holds 3B x N FP32.
        unsafe {
            self.device.bf16_matmul(
                &products,
                &weight.buffer,
                &split,
                [3 * self.batch, rows, cols],
            )?;
        }
        self.run(
            "dense_merge_f32",
            &[output, &products],
            &[outputs],
            &[],
            outputs,
            128,
        )?;
        Ok(true)
    }

    pub(super) fn split_bf16(
        &mut self,
        split: &A::Buffer,
        input: &A::Buffer,
        elements: usize,
        offset: usize,
    ) -> Result<()> {
        self.run(
            "dense_split_bf16",
            &[split, input],
            &[elements, offset],
            &[],
            elements / 2,
            128,
        )
    }

    pub(super) fn projection_workspace(&mut self, total: usize) -> Result<A::Buffer> {
        if self
            .dense_workspace
            .as_ref()
            .is_none_or(|b| b.byte_len() < total)
        {
            if let Some(old) = self.dense_workspace.take() {
                self.pool.put(old);
            }
            self.dense_workspace = Some(self.pool.take(&mut self.device, total)?);
        }
        Ok(self.dense_workspace.as_ref().unwrap().clone())
    }
}
