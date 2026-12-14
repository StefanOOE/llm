#!/usr/bin/env python3
"""Compare gb10-reasoning variants against a live OpenAI-compatible endpoint.

Runtime-agnostic (vLLM, Basalt, ...): only /v1/chat/completions is used, so
the same prompts and checks run against every variant. Stdlib only:

    python3 -I common/bench/compare_reasoning.py --url http://localhost:8000/v1 \\
        --model gb10-reasoning --label qwen38-uc-adapter --out /path/result.json

Measures
  speed        decode tok/s (streamed) with thinking off and on, TTFT and
               prefill tok/s at ~1k/16k/64k prompt tokens, aggregate tok/s
               with 4 parallel requests
  correctness  tool calls, exact-answer reasoning, JSON output, German
               instructions -- all checked automatically; model output is
               never executed
  tokens       completion tokens and wall time per task (thinking overhead)

The JSON result holds numbers and pass/fail only, no model answers.
Thinking is toggled with chat_template_kwargs.enable_thinking (vLLM's Qwen
template and Basalt's Qwen4 encoder both read it).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
import urllib.request

MAX_TOKENS = 8192
TIMEOUT = 1800


# ----------------------------------------------------------------- HTTP
def chat(url, body, stream=False):
    """POST a chat request. Non-stream: (json, seconds). Stream: dict of timings + usage."""
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.load(r), time.perf_counter() - t0
    first = None
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                                      or d.get("tool_calls")):
                    first = time.perf_counter()
                finish = ch.get("finish_reason") or finish
    end = time.perf_counter()
    return {"ttft": (first or end) - t0, "total": end - t0, "decode_s": end - (first or end),
            "usage": usage or {}, "finish": finish}


def body(model, messages, thinking, max_tokens=MAX_TOKENS, **extra):
    b = {"model": model, "messages": messages, "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": thinking}}
    b.update(extra)
    return b


# ----------------------------------------------------------------- speed
SPEED_PROMPTS = [
    "Explain how a hash map handles collisions. Compare chaining and open addressing with their trade-offs.",
    "Write a Python class implementing an LRU cache with O(1) get and put, with docstrings and a short usage example.",
    "Describe step by step how TCP establishes and tears down a connection, including the states involved.",
]

WORDS = ("system memory cache network kernel buffer thread process signal driver packet module latency "
         "storage channel queue vector matrix tensor gradient sample window record stream token layer").split()


def filler(n_words, seed):
    rnd = random.Random(seed)
    out = []
    for i in range(n_words):
        out.append(rnd.choice(WORDS))
        if i % 17 == 16:
            out.append(f"(note {rnd.randint(1000, 9999)}).")
    return " ".join(out)


def speed(url, model):
    res = {}
    for thinking in (False, True):
        runs = []
        for p in SPEED_PROMPTS:
            r = chat(url, body(model, [{"role": "user", "content": p}], thinking, max_tokens=2048,
                               stream=True, stream_options={"include_usage": True}), stream=True)
            ct = r["usage"].get("completion_tokens", 0)
            runs.append({"tokens": ct, "ttft_s": round(r["ttft"], 2),
                         "decode_tps": round(ct / r["decode_s"], 1) if r["decode_s"] > 0 else None})
        tps = [x["decode_tps"] for x in runs if x["decode_tps"]]
        res["think" if thinking else "nothink"] = {"runs": runs, "decode_tps_mean": round(sum(tps) / len(tps), 1)}

    prefill = []
    seed = random.randrange(1 << 30)                   # fresh text per run: no prefix-cache hits
    for words in (750, 12000, 48000):
        msg = filler(words, seed + words) + "\n\nIn one word: which word appears first in the text above?"
        r = chat(url, body(model, [{"role": "user", "content": msg}], False, max_tokens=16,
                           stream=True, stream_options={"include_usage": True}), stream=True)
        pt = r["usage"].get("prompt_tokens", 0)
        prefill.append({"prompt_tokens": pt, "ttft_s": round(r["ttft"], 2),
                        "prefill_tps": round(pt / r["ttft"], 0) if r["ttft"] > 0 else None})
    res["prefill"] = prefill

    def one(i):
        return chat(url, body(model, [{"role": "user", "content": SPEED_PROMPTS[i % 3] + f" (variant {i})"}],
                              False, max_tokens=1024, stream=True, stream_options={"include_usage": True}),
                    stream=True)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(4) as ex:
        rs = list(ex.map(one, range(4)))
    wall = time.perf_counter() - t0
    total = sum(r["usage"].get("completion_tokens", 0) for r in rs)
    res["parallel4"] = {"tokens": total, "wall_s": round(wall, 1), "aggregate_tps": round(total / wall, 1)}
    return res


# ----------------------------------------------------------------- correctness
def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


T_WEATHER = fn("get_weather", "Current weather for a city.",
               {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
T_TERMINAL = fn("terminal", "Run a shell command.", {"command": {"type": "string"}}, ["command"])
T_READ = fn("read_file", "Read a text file.", {"path": {"type": "string"}}, ["path"])
T_EMAIL = fn("send_email", "Send an email.", {"to": {"type": "string"}, "subject": {"type": "string"},
                                              "body": {"type": "string"}}, ["to", "subject", "body"])
T_EVENT = fn("create_event", "Create a calendar event.",
             {"title": {"type": "string"}, "start": {"type": "object", "properties": {
                 "date": {"type": "string", "description": "YYYY-MM-DD"}, "time": {"type": "string", "description": "HH:MM"}},
                 "required": ["date", "time"]}, "duration_min": {"type": "integer"}}, ["title", "start"])


def calls_of(resp):
    out = []
    for tc in (resp["choices"][0]["message"].get("tool_calls") or []):
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except ValueError:
            args = None
        out.append((tc["function"]["name"], args))
    return out


TOOL_TASKS = [
    ("weather_simple", [T_WEATHER, T_READ], "What's the weather in Vienna right now?",
     lambda c: len(c) >= 1 and c[0][0] == "get_weather" and c[0][1] and "vienna" in c[0][1].get("city", "").lower()),
    ("weather_unit_enum", [T_WEATHER], "Wie warm ist es in Graz? Bitte in Fahrenheit.",
     lambda c: len(c) >= 1 and c[0][0] == "get_weather" and c[0][1] and c[0][1].get("unit") == "fahrenheit"),
    ("parallel_two", [T_WEATHER], "Compare the current weather in Linz and in Salzburg.",
     lambda c: {(a or {}).get("city", "").lower() for n, a in c if n == "get_weather"} >= {"linz", "salzburg"}),
    ("pick_right_tool", [T_WEATHER, T_TERMINAL, T_READ], "Show me the contents of /etc/hostname.",
     lambda c: len(c) >= 1 and ((c[0][0] == "read_file" and c[0][1] and "/etc/hostname" in c[0][1].get("path", ""))
                                or (c[0][0] == "terminal" and c[0][1] and "/etc/hostname" in c[0][1].get("command", "")))),
    ("nested_args", [T_EVENT, T_EMAIL], "Create a calendar event 'Dentist' on 2027-01-15 at 09:30 for 45 minutes.",
     lambda c: len(c) >= 1 and c[0][0] == "create_event" and c[0][1]
     and (c[0][1].get("start") or {}).get("date") == "2027-01-15" and (c[0][1].get("start") or {}).get("time") == "09:30"
     and c[0][1].get("duration_min") == 45),
    ("no_tool_needed", [T_WEATHER, T_TERMINAL], "What is the capital of France? Answer directly.",
     lambda c: len(c) == 0),
]

MATH_TASKS = [
    ("divisors_360", "How many positive divisors does 360 have?", 24),
    ("odd_sum", "What is the sum of the first 50 positive odd numbers?", 2500),
    ("minutes", "A train departs at 14:35 and arrives at 17:10 the same day. How many minutes is the trip?", 155),
    ("linear", "Solve for x: 3x + 7 = 2x + 19.", 12),
    ("binomial", "In how many ways can 3 items be chosen from 10 distinct items (order does not matter)?", 120),
    ("powmod", "What is 2^20 mod 1000?", 576),
    ("trailing_zeros", "How many trailing zeros does 100! have?", 24),
    ("sisters", "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?", 1),
]
MATH_SUFFIX = "\nEnd your reply with a last line of the form: ANSWER: <integer>"

JSON_TASKS = [
    ("person", "Return only a JSON object with keys name (string), age (integer) and languages (array of strings) "
               "describing a fictional 34-year-old programmer who speaks German and English. No prose, no code fences.",
     lambda o: isinstance(o, dict) and isinstance(o.get("name"), str) and o.get("age") == 34
     and isinstance(o.get("languages"), list) and len(o["languages"]) >= 2),
    ("list3", "Return only a JSON array of exactly 3 objects, each with keys city (string) and population (integer), "
              "for three Austrian cities. No prose, no code fences.",
     lambda o: isinstance(o, list) and len(o) == 3 and all(isinstance(x, dict) and isinstance(x.get("city"), str)
                                                           and isinstance(x.get("population"), int) for x in o)),
    ("nested", "Return only a JSON object {\"task\": string, \"steps\": [{\"n\": integer, \"text\": string}], "
               "\"done\": boolean} for making tea in 3 steps, done=false. No prose, no code fences.",
     lambda o: isinstance(o, dict) and isinstance(o.get("steps"), list) and len(o["steps"]) == 3
     and o.get("done") is False and all(isinstance(s, dict) and isinstance(s.get("n"), int) for s in o["steps"])),
]

DE_STOP = {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "zu", "von", "es", "wird", "werden", "auf", "den"}
GERMAN_TASKS = [
    ("mutex_60w", "Erkläre in höchstens 60 Wörtern, was ein Mutex ist.", 70),
    ("summary_3s", "Fasse in genau drei kurzen Sätzen zusammen, warum regelmäßige Backups wichtig sind.", 90),
]


def parse_json(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except ValueError:
                return None
    return None


def correctness(url, model, thinking):
    out = {"tools": [], "math": [], "json": [], "german": []}

    def run(msgs, **extra):
        r, dt = chat(url, body(model, msgs, thinking, **extra))
        return r, dt, r["usage"].get("completion_tokens", 0), r["choices"][0].get("finish_reason")

    for name, tools, prompt, check in TOOL_TASKS:
        r, dt, ct, fin = run([{"role": "user", "content": prompt}], tools=tools)
        try:
            ok = bool(check(calls_of(r)))
        except Exception:                              # malformed call -> fail, keep going
            ok = False
        out["tools"].append({"task": name, "ok": ok, "tokens": ct, "s": round(dt, 1), "finish": fin})
    for name, q, ans in MATH_TASKS:
        r, dt, ct, fin = run([{"role": "user", "content": q + MATH_SUFFIX}])
        m = re.findall(r"ANSWER:\s*\**\s*(-?\d[\d,]*)", r["choices"][0]["message"].get("content") or "")
        ok = bool(m) and int(m[-1].replace(",", "")) == ans
        out["math"].append({"task": name, "ok": ok, "tokens": ct, "s": round(dt, 1), "finish": fin})
    for name, prompt, check in JSON_TASKS:
        r, dt, ct, fin = run([{"role": "user", "content": prompt}])
        o = parse_json(r["choices"][0]["message"].get("content"))
        try:
            ok = o is not None and bool(check(o))
        except Exception:
            ok = False
        out["json"].append({"task": name, "ok": ok, "tokens": ct, "s": round(dt, 1), "finish": fin})
    for name, prompt, max_words in GERMAN_TASKS:
        r, dt, ct, fin = run([{"role": "user", "content": prompt}])
        words = re.findall(r"[A-Za-zÄÖÜäöüß]+", r["choices"][0]["message"].get("content") or "")
        german = sum(w.lower() in DE_STOP for w in words) >= 3
        ok = german and 0 < len(words) <= max_words
        out["german"].append({"task": name, "ok": ok, "tokens": ct, "s": round(dt, 1), "finish": fin})

    summary = {k: f"{sum(x['ok'] for x in v)}/{len(v)}" for k, v in out.items()}
    allx = [x for v in out.values() for x in v]
    summary["total"] = f"{sum(x['ok'] for x in allx)}/{len(allx)}"
    summary["tokens_median"] = sorted(x["tokens"] for x in allx)[len(allx) // 2]
    summary["wall_s"] = round(sum(x["s"] for x in allx), 0)
    summary["hit_max_tokens"] = sum(x["finish"] == "length" for x in allx)
    return {"summary": summary, "tasks": out}


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, help="result JSON path")
    ap.add_argument("--skip-speed", action="store_true")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    res = {"label": a.label, "model": a.model, "date": time.strftime("%Y-%m-%d %H:%M"),
           "mem_available_gib_start": mem_available_gib()}
    if not a.skip_speed:
        res["speed"] = speed(url, a.model)
    res["correct_think"] = correctness(url, a.model, True)
    res["correct_nothink"] = correctness(url, a.model, False)
    res["mem_available_gib_end"] = mem_available_gib()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = res.get("speed", {})
    print(a.label, json.dumps({
        "decode_tps": [s.get("nothink", {}).get("decode_tps_mean"), s.get("think", {}).get("decode_tps_mean")],
        "prefill": [(p["prompt_tokens"], p["ttft_s"]) for p in s.get("prefill", [])],
        "parallel4_tps": s.get("parallel4", {}).get("aggregate_tps"),
        "think": res["correct_think"]["summary"], "nothink": res["correct_nothink"]["summary"]}))


if __name__ == "__main__":
    main()
