#!/usr/bin/env python3
"""Compare matched rink bench reports, including repeated or order-reversed runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def trials(report):
    return {(t["prefill"]["tokens"], t["decode"]["tokens"], t["repetition"]): t
            for t in report["trials"]}


def compare(pairs, tolerance):
    timings = defaultdict(lambda: ([], []))
    reference = pairs[0][0]
    for before, after in pairs:
        for key in ("device", "context", "kv_cache", "reference", "profile_kernels", "prefill_batch"):
            if before[key] != reference[key] or after[key] != reference[key]:
                raise ValueError(f"benchmark setting {key} differs")
        old, new = trials(before), trials(after)
        if not old or old.keys() != new.keys():
            raise ValueError("prompt lengths, decode lengths or repetitions differ within a pair")
        for key in old:
            if old[key]["generated_ids"] != new[key]["generated_ids"]:
                raise ValueError(f"generated tokens differ for {key}")
            for phase in ("prefill", "decode"):
                for counter in ("allocations", "dispatches", "command_buffers", "readback_bytes"):
                    if new[key][phase][counter] > old[key][phase][counter]:
                        raise ValueError(f"{phase} {counter} increased for {key}")
                rates = timings[key[:2] + (phase,)]
                for samples, report in zip(rates, (old, new)):
                    samples.append(report[key][phase]["tokens_per_second"])
    passed = True
    for (prompt, decode, phase), (old_rates, new_rates) in sorted(timings.items()):
        a, b = median(old_rates), median(new_rates)
        change = 100 * (b / a - 1)
        print(f"{prompt:6} prompt, {decode:3} decode | {phase:7} | "
              f"{a:7.1f} -> {b:7.1f} tok/s | {change:+.1f}% ({len(old_rates)} trials)")
        passed &= change >= -tolerance
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--repeat", type=Path, nargs=2, action="append", default=[],
                        metavar=("BEFORE", "AFTER"), help="pool another matched pair of reports")
    parser.add_argument("--tolerance-percent", type=float, default=5,
                        help="maximum accepted drop in median tokens/second (default 5)")
    args = parser.parse_args()
    if not 0 <= args.tolerance_percent < 100:
        parser.error("tolerance must be between 0 and 100 percent")
    pairs = [(json.loads(a.read_text()), json.loads(b.read_text()))
             for a, b in [(args.before, args.after), *args.repeat]]
    raise SystemExit(0 if compare(pairs, args.tolerance_percent)
                     else "throughput regression exceeds tolerance")
