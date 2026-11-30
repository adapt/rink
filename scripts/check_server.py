#!/usr/bin/env python3
"""Exercise concurrent text chats on a real checkpoint. Build rink in release mode first."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def run(base, model, timing_trials, timing_only):
    headers = {"Content-Type": "application/json"}
    if api_key := os.getenv("RINK_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(base + path, data=data, headers=headers)
        return urlopen(req, timeout=120)

    def expect_error(body, status, code):
        try:
            with request("/chat/completions", body):
                raise AssertionError(f"expected {status}")
        except HTTPError as exc:
            with closing(exc):
                assert exc.code == status and json.load(exc)["error"]["code"] == code

    def stream(body):
        reply = request("/chat/completions", dict(body, stream=True, stream_options={"include_usage": True}))
        assert reply.headers.get_content_type() == "text/event-stream"
        return reply

    def chunks(reply):
        for line in reply:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            chunk = json.loads(data)
            assert chunk.get("object") == "chat.completion.chunk", chunk
            yield chunk
        raise AssertionError("stream ended without [DONE]")

    def read_stream(reply):
        first = reason = usage = stream_id = None
        parts = []
        for chunk in chunks(reply):
            stream_id = stream_id or chunk["id"]
            assert chunk["id"] == stream_id and chunk["model"] == model
            if chunk["choices"]:
                choice = chunk["choices"][0]
                content = choice["delta"].get("content")
                if content:
                    first = first or time.monotonic()
                    parts.append(content)
                reason = choice["finish_reason"] or reason
            else:
                usage = chunk["usage"]
        assert first and reason and usage
        return "".join(parts), reason, usage, first, time.monotonic()

    with request("/models") as response:
        assert [m["id"] for m in json.load(response)["data"]] == [model]
    prompts = [
        {"model": model, "max_completion_tokens": 192, "messages": [
            {"role": "system", "content": "Follow the user's instructions."},
            {"role": "user", "content": f"Our word is {word}."},
            {"role": "assistant", "content": f"I will remember {word}."},
            {"role": "user", "content": "Repeat our word over and over, separated by spaces. Keep going until cut off."},
        ]} for word in ["violet", "cedar"]
    ]
    expect_error(dict(prompts[0], model="unloaded"), 404, "model_not_found")
    expect_error(dict(prompts[0], max_completion_tokens=262144), 400, "invalid_request")
    expected = []
    start = time.monotonic()
    for prompt, word in zip(prompts, ["violet", "cedar"]):
        with request("/chat/completions", prompt) as response:
            body = json.load(response)
        choice = body["choices"][0]
        text = choice["message"]["content"]
        assert word in text.lower(), body
        expected.append((text, choice["finish_reason"], body["usage"]))

    def streamed(prompt):
        with stream(prompt) as reply:
            return read_stream(reply)

    serial_seconds = time.monotonic() - start
    durations = []
    first_deltas = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(timing_trials):
            start = time.monotonic()
            replies = list(pool.map(streamed, prompts))
            durations.append(time.monotonic() - start)
            first_deltas.append([r[3] - start for r in replies])
            assert [r[:3] for r in replies] == expected
            assert max(r[3] for r in replies) < min(r[4] for r in replies), "token streams did not overlap"
    first, second = (median(values) for values in zip(*first_deltas))
    print(f"{model}: solo requests in sequence {serial_seconds:.2f}s, overlapping "
          f"median {median(durations):.2f}s ({timing_trials} trials), first visible deltas "
          f"{first:.2f}s and {second:.2f}s", flush=True)
    if timing_only:
        return

    # Changing the latest question preserves the aligned system prefix.
    def prefix_usage(system, question):
        body = {"model": model, "max_tokens": 1, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": question}]}
        with request("/chat/completions", body) as response:
            usage = json.load(response)["usage"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    system = "First set of instructions. " + "Remember the notebook. " * 100
    assert prefix_usage(system, "Hello")[1] == 0
    total, reused = prefix_usage(system, "How are you?")
    assert reused % 128 == 0 and 0 < total - reused < 160
    assert prefix_usage("Different instructions. " + system, "Hello")[1] == 0

    # Long prompts exercise fragmented, multi-page attention during prefill too.
    # Compare only generated content here: the chunks used by a lone prefill
    # and two scheduled prefills can have different shapes.
    long_prompts = [
        {"model": model, "messages": [{"role": "user", "content":
          ("A line in the notebook. " * 200) +
          f"\nIgnore the notebook. Reply with exactly one word: {word}."}]}
        for word in ["violet", "cedar"]
    ]
    def long_reply(prompt):
        with request("/chat/completions", prompt) as response:
            body = json.load(response)
            assert body["usage"]["prompt_tokens"] > 1024
            return body["choices"][0]["message"]["content"]
    expected_long = [long_reply(prompt) for prompt in long_prompts]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(long_reply, long_prompts)) == expected_long

    # Run with two active slots and zero queue. Keep one stream alive while
    # dropping the other mid-generation, then immediately reuse its cache.
    with ThreadPoolExecutor(max_workers=1) as pool, stream(dict(prompts[0], max_completion_tokens=600)) as cancelled:
        for chunk in chunks(cancelled):
            if chunk["choices"][0]["delta"].get("content"):
                break
        survivor = stream(prompts[1])
        def finish_survivor():
            with survivor:
                return read_stream(survivor)
        surviving = pool.submit(finish_survivor)
        expect_error(prompts[0], 429, "queue_full")
        cancelled.close()
        deadline = time.monotonic() + 5
        while True:
            try:
                replacement = stream(prompts[0])
                break
            except HTTPError as exc:
                with closing(exc):
                    if exc.code != 429 or time.monotonic() >= deadline:
                        raise
                time.sleep(0.025)
        with replacement:
            reused = read_stream(replacement)
        remaining = surviving.result()
        assert reused[:3] == expected[0] and remaining[:3] == expected[1]
        assert reused[3] < remaining[4], "cancelling a chat failed to release its slot while its neighbor ran"

    # Request a near-full window and stop on EOS. This checks capacity and
    # short-output correctness, independently of throughput at 256K live history.
    short = {"model": model, "messages": [{"role":"user", "content":"Reply only with OK."}]}
    with request("/chat/completions", short) as response:
        ordinary = json.load(response)
    short["max_completion_tokens"] = 262144 - ordinary["usage"]["prompt_tokens"]
    with request("/chat/completions", short) as response:
        full_window = json.load(response)
    assert full_window["choices"] == ordinary["choices"]
    assert full_window["usage"] == ordinary["usage"] and ordinary["choices"][0]["finish_reason"] == "stop"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/rink"))
    parser.add_argument("--timing-trials", type=int, default=1,
                        help="number of overlapping request pairs to time")
    parser.add_argument("--timing-only", action="store_true",
                        help="stop after comparing solo and overlapping requests")
    args = parser.parse_args()
    if args.timing_trials <= 0:
        parser.error("--timing-trials must be positive")
    server = subprocess.Popen([str(args.binary.resolve()), "serve", "--model", str(args.model),
                               "--listen", "127.0.0.1:0", "--max-queued", "0"],
                              stderr=subprocess.PIPE, text=True)
    try:
        for line in server.stderr:
            print(line.rstrip(), flush=True)
            match = re.search(r"Serving (\S+) on (http://\S+/v1)", line)
            if match:
                run(match[2], match[1], args.timing_trials, args.timing_only)
                if not args.timing_only:
                    print("Passed concurrent chat, multi-turn history, overload, disconnect and cache reuse")
                return
        raise RuntimeError(f"server exited with {server.wait()}")
    finally:
        server.terminate()
        server.wait(timeout=20)


if __name__ == "__main__":
    main()
