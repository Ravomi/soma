"""CPU time to first greedy token, including input construction and cache lookup."""
import statistics
import sys
import time

import torch

from eval_llm import generate
from model.model_soma import SomaConfig, SomaForCausalLM
from model.prefix_cache import PrefixCache


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = SomaForCausalLM(SomaConfig()).eval()
    cache = PrefixCache(model)
    lengths = []
    print('prefix mode median_ms tokens state_bytes tuple_bytes')
    for n in (32, 128, 512):
        ids = torch.randint(6400, (n + 8,)).tolist()
        for mode in ('full', 'cold', 'hit'):
            active = None if mode == 'full' else cache
            # Count real input tokens on a separate, untimed warmup pass.
            lengths.clear()
            if mode == 'cold':
                cache.clear()
            hook = model.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
            generate(model, ids, 1, 0, cache=active, prefix_len=n)
            hook.remove()
            times = []
            for _ in range(11):
                if mode == 'cold':
                    cache.clear()
                start = time.perf_counter()
                generate(model, ids, 1, 0, cache=active, prefix_len=n)
                times.append((time.perf_counter() - start) * 1000)
            key = tuple(ids[:n])
            state = cache._entries[key] if active else []
            size = sum(t.numel() * t.element_size() for layer in state for t in layer)
            print(n, mode, round(statistics.median(times), 3), sum(lengths), size,
                  sys.getsizeof(key) if active else 0)


if __name__ == '__main__':
    main()
