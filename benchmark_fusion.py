"""CUDA microbenchmark: gated delta updates only, not end-to-end decoding."""
import statistics
import time

import torch
import triton
import triton.language as tl


@triton.jit
def update(K, V, G, OUT, T: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, 32)
    j = tl.arange(0, 16) + tl.program_id(1) * 16
    m = tl.zeros((32, 16), tl.float32)
    for t in range(T):
        p = b * T + t
        if tl.load(G + p) != 0:
            k = tl.load(K + p * 32 + i)
            v = tl.load(V + p * 64 + j)
            error = v - tl.sum(k[:, None] * m, axis=0)
            m = m + k[:, None] * error[None, :]
    tl.store(OUT + b * 2048 + i[:, None] * 64 + j[None, :], m)


def fused(k, v, g):
    b, t, _ = k.shape
    out = k.new_empty(b, 32, 64)
    update[(b, 4)](k, v, g, out, t)
    return out


def eager(k, v, g, skip=False):
    m = k.new_zeros(len(k), 32, 64)
    for t in range(k.size(1)):
        key, value = k[:, t:t+1], v[:, t:t+1]
        if skip:
            active = g[:, t].nonzero().flatten()
            if active.numel():
                a, sub = key[active], m[active]
                m[active] = sub + a.transpose(1, 2).bmm(value[active] - a.bmm(sub))
        else:
            error = value - key.bmm(m)
            m = m + key.transpose(1, 2).bmm(g[:, t, None, None] * error)
    return m


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    print('batch length active% path median_us tokens/s')
    for length in (16, 64):
        for batch in (1, 32):
            k = torch.nn.functional.normalize(torch.randn(batch, length, 32, device='cuda'), dim=-1)
            v = torch.randn(batch, length, 64, device='cuda')
            for rate in (0.125, 1.0):
                g = torch.rand(batch, length, device='cuda').argsort(1) < int(length * rate)
                expected = eager(k, v, g)
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = fused(k, v, g)
                torch.cuda.synchronize()
                if batch == 1 and rate == 0.125:
                    print('first launch including JIT/cache lookup (ms)', (time.perf_counter()-start)*1000)
                torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(eager(k, v, g, True), expected, atol=1e-5, rtol=1e-5)
                for name, fn in [('dense', eager), ('skip', lambda a,b,c: eager(a,b,c,True)), ('fused', fused)]:
                    samples = []
                    for _ in range(15):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        fn(k, v, g)
                        torch.cuda.synchronize()
                        samples.append(time.perf_counter()-start)
                    elapsed = statistics.median(samples[4:])
                    print(batch, length, rate*100, name, round(elapsed*1e6, 1), round(batch*length/elapsed))


if __name__ == '__main__':
    main()
