"""Triton NF4 matmul for decode batches of 8-16 rows, the range where it beats bitsandbytes.

Profile (runs/ab/profile.txt): 82% of a proof attempt is decoder forward, and 84% of that GPU time is
bitsandbytes' gemm_4bit. This kernel reads each packed byte once, dequantizes in registers (NF4 code tree x
double-quantized absmax) and multiplies all rows with tensor-core dots. Clean RTX 5070 numbers, 4096-11008 dims:
vs bitsandbytes 0.5x at 1 row, 1.0x at 4, 1.3-1.5x at 8, 1.0-1.3x at 16; whole decode step 30.2 vs 35.3 ms at
8 candidates, 26.3 vs 22.5 ms at 4. So it only dispatches for 8-16 rows; prefill, training and smaller batches
keep bitsandbytes. It runs at ~140 GB/s of ~670: ALU-bound on the 30 selects per byte.
"""
import bitsandbytes as bnb
import torch
import triton
import triton.language as tl

MIN_ROWS, MAX_ROWS = 8, 16
# bitsandbytes' NF4 codebook (bnb.functional.get_4bit_type('nf4')), checked against qs.code at dispatch
NF4 = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
       -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
       0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)


@triton.jit
def _nf4_value(i):
    """Codebook lookup in registers (15 selects, binary tree on the index bits): a per-element gather from
    memory capped the kernel at ~40 GB/s."""
    b0, b1, b2, b3 = (i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0
    p0 = tl.where(b0, -0.6961928009986877, -1.0)
    p1 = tl.where(b0, -0.39491748809814453, -0.5250730514526367)
    p2 = tl.where(b0, -0.18477343022823334, -0.28444138169288635)
    p3 = tl.where(b0, 0.0, -0.09105003625154495)
    p4 = tl.where(b0, 0.16093020141124725, 0.07958029955625534)
    p5 = tl.where(b0, 0.33791524171829224, 0.24611230194568634)
    p6 = tl.where(b0, 0.5626170039176941, 0.44070982933044434)
    p7 = tl.where(b0, 1.0, 0.7229568362236023)
    q0 = tl.where(b1, p1, p0)
    q1 = tl.where(b1, p3, p2)
    q2 = tl.where(b1, p5, p4)
    q3 = tl.where(b1, p7, p6)
    r0 = tl.where(b2, q1, q0)
    r1 = tl.where(b2, q3, q2)
    return tl.where(b3, r1, r0)


@triton.autotune(configs=[triton.Config({'BLOCK_N': n, 'SPLIT_K': sk, 'GROUP': g}, num_warps=w, num_stages=st)
                          for n in (32, 64, 128) for sk in (1, 2, 4) for g in (1, 2, 4) for w in (4,) for st in (2, 3)],
                 key=['N', 'K', 'M_PAD'], reset_to_zero=['y_ptr'])
@triton.jit
def _nf4_kernel(x_ptr, w_ptr, qabs_ptr, code2_ptr, abs2_ptr, offset, y_ptr, M, N, K,
                BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr, GROUP: tl.constexpr, M_PAD: tl.constexpr):
    """One 64-weight quantization block per step: one absmax per output row, no reshapes. bitsandbytes packs
    element 2j in the high nibble and 2j+1 in the low one, so the even and odd columns are two dots."""
    pid, split = tl.program_id(0), tl.program_id(1)  # split-K: a decode GEMV has too few output tiles
    rows = tl.arange(0, M_PAD)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = cols < N
    half = tl.arange(0, 32)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    row_ok = rows[:, None] < M
    for g0 in range(split * GROUP, K // 64, SPLIT_K * GROUP):  # GROUP blocks per step: more bytes in flight
        for gi in tl.static_range(GROUP):
            b = g0 + gi
            xs = x_ptr + rows[:, None] * K + b * 64 + 2 * half[None, :]
            x_even = tl.load(xs, mask=row_ok, other=0.0)
            x_odd = tl.load(xs + 1, mask=row_ok, other=0.0)
            packed = tl.load(w_ptr + cols[:, None] * (K // 2) + b * 32 + half[None, :], mask=col_ok[:, None], other=0)
            blk = cols * (K // 64) + b
            q = tl.load(qabs_ptr + blk, mask=col_ok, other=0)
            absmax = (tl.load(code2_ptr + q.to(tl.int32)) * tl.load(abs2_ptr + blk // 256, mask=col_ok, other=0.0)
                      + offset)[:, None]
            w_hi = (_nf4_value(packed >> 4) * absmax).to(tl.bfloat16)
            w_lo = (_nf4_value(packed & 15) * absmax).to(tl.bfloat16)
            acc += tl.dot(x_even, tl.trans(w_hi)) + tl.dot(x_odd, tl.trans(w_lo))
    tl.atomic_add(y_ptr + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & col_ok[None, :],
                  sem='relaxed')


def _code_ok(qs, _cache={}):
    key = qs.code.data_ptr()
    if key not in _cache:
        _cache[key] = torch.allclose(qs.code.float().cpu(), torch.tensor(NF4))
    return _cache[key]


def _groups_ok(K):
    # bitsandbytes blocks the flattened weight: rows must hold whole 64-blocks, and 4 | K/64 for every tiling
    return K % 256 == 0


def supported(x, weight):
    qs = weight.quant_state
    return (x.is_cuda and qs is not None and _code_ok(qs) and qs.quant_type == 'nf4' and qs.blocksize == 64
            and qs.state2 is not None and qs.state2.blocksize == 256 and _groups_ok(qs.shape[1])
            and MIN_ROWS <= x.numel() // x.shape[-1] <= MAX_ROWS and not (torch.is_grad_enabled() and x.requires_grad))


def nf4_matmul(x, weight):
    """x (..., K) @ dequant(weight).T -> (..., N) in bfloat16."""
    qs = weight.quant_state
    N, K = qs.shape
    x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
    y = torch.zeros(x2.shape[0], N, dtype=torch.float32, device=x.device)
    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']), meta['SPLIT_K'])  # noqa: E731
    if not hasattr(qs, 'offset_float'):  # reading the CUDA scalar every call would sync the GPU
        qs.offset_float = float(qs.offset)
    _nf4_kernel[grid](x2, weight, qs.absmax, qs.state2.code, qs.state2.absmax, qs.offset_float, y,
                      x2.shape[0], N, K, M_PAD=16)  # tl.dot needs at least 16 rows
    return y.to(torch.bfloat16).reshape(*x.shape[:-1], N)


_original = bnb.nn.Linear4bit.forward


def _forward(self, x):
    if not supported(x, self.weight):
        return _original(self, x)
    y = nf4_matmul(x, self.weight)
    if self.bias is not None:
        y = y + self.bias.to(y.dtype)
    return y.to(x.dtype)


def install():
    """Route 8-16-row calls of every bitsandbytes Linear4bit through the Triton kernel."""
    bnb.nn.Linear4bit.forward = _forward
