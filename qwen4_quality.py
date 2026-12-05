#!/usr/bin/env python3
"""qwen4_quality.py - quality + speed bench for the local llama-server (OpenAI-compatible API).

Subcommands
  run              unit-tested coding tasks + zeros/semicolons canaries; prints a table, appends to quality_results.csv
  probe-thinking   finds which request payload really turns thinking off on YOUR server (no HTTP 500) and whether
                   a per-request thinking budget is honoured; saves thinking_payload.json for `run --think off`
  selftest         checks the harness itself (reference solutions pass, broken ones fail, canary scorer works)

Generated code is executed in a subprocess (timeout + memory/CPU rlimits). It is your own local model, but do not
point this at a model/server you do not trust.
"""
import argparse, csv, json, os, re, shutil, statistics, subprocess, sys, tempfile, time
import urllib.error, urllib.parse, urllib.request

# --------------------------------------------------------------------------------------------------------------
# tasks: python functions with unit tests
# --------------------------------------------------------------------------------------------------------------
FMT = ("Return ONLY one ```python code block containing the complete code (imports + the function/class), "
       "with no tests, no usage examples and no explanation.")

BUGGY_BSEARCH = '''def binary_search(arr, target):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid
        else:
            hi = mid - 1
    return -1
'''

OLD_MOVAVG = '''def moving_average(xs, window):
    out = []
    for i in range(len(xs) - window + 1):
        out.append(sum(xs[i:i + window]) / window)
    return out
'''

RAISES = '''
def _raises(fn, exc, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:
        raise AssertionError("wrong exception: %r" % (e,))
    raise AssertionError("expected %s" % exc.__name__)
'''

TASKS = [
    dict(id="rle_encode", entry="rle_encode", kind="write",
         prompt="Write a Python function `rle_encode(s: str) -> str` that run-length encodes a string: each run becomes the "
                "character followed by its run length, e.g. 'aaabcc' -> 'a3b1c2'. The empty string returns ''.",
         tests='''
assert rle_encode("aaabcc") == "a3b1c2"
assert rle_encode("") == ""
assert rle_encode("a") == "a1"
assert rle_encode("z" * 12) == "z12"
assert rle_encode("abab") == "a1b1a1b1"
'''),
    dict(id="parse_duration", entry="parse_duration", kind="write",
         prompt="Write `parse_duration(s: str) -> int` that converts strings like '1h30m15s' into total seconds. Units are h, m, s; "
                "each unit may appear at most once, in that order (h before m before s), with no spaces; any subset is allowed "
                "('45s', '2h', '10m5s'). Raise ValueError for an empty string, a number without unit ('5'), unknown units "
                "('10x'), repeated or out-of-order units ('5s1m', '1h1h'), or any other malformed input.",
         tests=RAISES + '''
assert parse_duration("1h30m15s") == 5415
assert parse_duration("45s") == 45
assert parse_duration("2h") == 7200
assert parse_duration("10m5s") == 605
assert parse_duration("0s") == 0
assert parse_duration("1h0m0s") == 3600
for bad in ["", "5", "10x", "5s1m", "1h1h", "abc", "1h 30m", "h", "1m1m"]:
    _raises(parse_duration, ValueError, bad)
'''),
    dict(id="merge_intervals", entry="merge_intervals", kind="write",
         prompt="Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping or touching "
                "intervals ([1,2] and [2,3] merge into [1,3]) and returns them sorted by start. The input may be unsorted and "
                "must not be mutated. Empty input returns [].",
         tests='''
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,2],[2,3]]) == [[1,3]]
assert merge_intervals([]) == []
x = [[5,6],[1,2],[2,4]]
assert merge_intervals(x) == [[1,4],[5,6]]
assert x == [[5,6],[1,2],[2,4]]
assert merge_intervals([[1,10],[2,3]]) == [[1,10]]
assert merge_intervals([[0,0],[0,0]]) == [[0,0]]
'''),
    dict(id="lru_cache", entry="LRUCache", kind="write",
         prompt="Write a class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key) -> int` (returns the value, or -1 "
                "if absent, and marks the key most recently used) and `put(self, key, value) -> None` (inserts or updates, marks "
                "the key most recently used, and evicts the least recently used key when over capacity).",
         tests='''
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
d = LRUCache(1)
d.put(1, 10); d.put(1, 11)
assert d.get(1) == 11
d.put(2, 20)
assert d.get(1) == -1 and d.get(2) == 20
e = LRUCache(2)
e.put(1, 1); e.put(2, 2); e.put(1, 5); e.put(3, 3)
assert e.get(2) == -1 and e.get(1) == 5
'''),
    dict(id="topo_sort", entry="topo_sort", kind="write",
         prompt="Write `topo_sort(graph: dict[str, list[str]]) -> list[str]` where graph[node] lists the nodes that must come "
                "BEFORE node. Return a list containing every node (including nodes that only appear as dependencies) such that "
                "all dependencies precede their dependents. Raise ValueError if the graph contains a cycle.",
         tests=RAISES + '''
def check(g, order):
    nodes = set(g) | {d for ds in g.values() for d in ds}
    assert sorted(order) == sorted(nodes) and len(order) == len(set(order))
    pos = {n: i for i, n in enumerate(order)}
    for n, ds in g.items():
        for d in ds:
            assert pos[d] < pos[n], (n, d, order)
g1 = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}
check(g1, topo_sort(g1))
g2 = {"a": ["b"], "c": []}
check(g2, topo_sort(g2))
assert topo_sort({}) == []
for cyc in [{"a": ["b"], "b": ["a"]}, {"a": ["a"]}, {"x": ["y"], "y": ["z"], "z": ["x"]}]:
    _raises(topo_sort, ValueError, cyc)
'''),
    dict(id="flatten", entry="flatten", kind="write",
         prompt="Write `flatten(x) -> list` that flattens arbitrarily nested lists and tuples into one flat list, preserving "
                "order. Strings and bytes are atoms and must not be split into characters. A non-list, non-tuple argument "
                "returns a one-element list containing it.",
         tests='''
assert flatten([1, [2, [3, "ab"]], (4, 5)]) == [1, 2, 3, "ab", 4, 5]
assert flatten([]) == []
assert flatten([[], [[]], ()]) == []
assert flatten("abc") == ["abc"]
assert flatten(7) == [7]
assert flatten([[1, 2], [3, [4, [5, [6]]]]]) == [1, 2, 3, 4, 5, 6]
assert flatten([b"xy", ["z"]]) == [b"xy", "z"]
'''),
    dict(id="int_to_roman", entry="int_to_roman", kind="write",
         prompt="Write `int_to_roman(n: int) -> str` converting 1..3999 to a Roman numeral using standard subtractive notation "
                "(4=IV, 9=IX, 40=XL, 90=XC, 400=CD, 900=CM). Raise ValueError for values outside 1..3999.",
         tests=RAISES + '''
cases = {1: "I", 4: "IV", 9: "IX", 14: "XIV", 40: "XL", 90: "XC", 400: "CD", 900: "CM", 1994: "MCMXCIV",
         2024: "MMXXIV", 3999: "MMMCMXCIX", 58: "LVIII"}
for k, v in cases.items():
    assert int_to_roman(k) == v, (k, int_to_roman(k))
for bad in (0, 4000, -1):
    _raises(int_to_roman, ValueError, bad)
'''),
    dict(id="balanced", entry="balanced", kind="write",
         prompt="Write `balanced(s: str) -> bool` that returns True if all ()[]{} brackets in s are correctly matched and "
                "nested. All other characters are ignored. The empty string is balanced.",
         tests='''
assert balanced("([{}])") is True
assert balanced("([)]") is False
assert balanced("((") is False
assert balanced("") is True
assert balanced("a(b)c") is True
assert balanced("}{") is False
assert balanced("{[()()]}") is True
assert balanced("(]") is False
assert balanced(")") is False
'''),
    dict(id="top_k_words", entry="top_k_words", kind="write",
         prompt="Write `top_k_words(text: str, k: int) -> list[tuple[str, int]]` returning the k most frequent words as "
                "(word, count). Words are the matches of the regex [a-z']+ in the lowercased text. Sort by count descending, "
                "then word ascending. If there are fewer than k distinct words, return them all; k=0 returns [].",
         tests='''
t = "The cat and the hat. The CAT sat; and the bat!"
assert top_k_words(t, 2) == [("the", 4), ("and", 2)]
assert top_k_words(t, 3) == [("the", 4), ("and", 2), ("cat", 2)]
assert top_k_words(t, 10) == [("the", 4), ("and", 2), ("cat", 2), ("bat", 1), ("hat", 1), ("sat", 1)]
assert top_k_words("", 3) == []
assert top_k_words("Don't don't", 1) == [("don't", 2)]
assert top_k_words(t, 0) == []
'''),
    dict(id="sliding_window_max", entry="sliding_window_max", kind="write",
         prompt="Write `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum of every window of k "
                "consecutive elements. Raise ValueError if k <= 0. If k is larger than len(nums) return []. It must handle "
                "20,000 elements with k=1000 quickly.",
         tests=RAISES + '''
assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]
assert sliding_window_max([4,2,12], 1) == [4,2,12]
assert sliding_window_max([1,2], 5) == []
assert sliding_window_max([9,8,7,6], 2) == [9,8,7]
assert sliding_window_max([], 1) == []
for bad in (0, -1):
    _raises(sliding_window_max, ValueError, [1,2,3], bad)
big = list(range(20000))
assert sliding_window_max(big, 1000)[:3] == [999, 1000, 1001]
'''),
    dict(id="csv_split", entry="csv_split", kind="write",
         prompt="Write `csv_split(line: str) -> list[str]` that splits one CSV line on commas. A field may be wrapped in double "
                "quotes and then may contain commas; inside a quoted field two double quotes mean one literal quote. "
                "The empty string returns [''].",
         tests='''
assert csv_split('a,"b,c",d') == ['a', 'b,c', 'd']
assert csv_split('x,"he said ""hi""",y') == ['x', 'he said "hi"', 'y']
assert csv_split('') == ['']
assert csv_split('a,,b') == ['a', '', 'b']
assert csv_split(',') == ['', '']
assert csv_split('a,"",b') == ['a', '', 'b']
assert csv_split('"a,b"') == ['a,b']
assert csv_split('"x""y"') == ['x"y']
'''),
    dict(id="deep_merge", entry="deep_merge", kind="write",
         prompt="Write `deep_merge(a: dict, b: dict) -> dict` returning a NEW dict with the keys of both. When both values for a "
                "key are dicts, merge them recursively; otherwise b's value wins (lists are replaced, not concatenated). "
                "Neither input may be mutated, and the result must not share nested containers with the inputs.",
         tests='''
import copy
a = {"x": 1, "y": {"p": 1, "q": {"r": 2}}, "l": [1]}
b = {"y": {"q": {"s": 3}, "z": 9}, "l": [2], "n": None}
a0, b0 = copy.deepcopy(a), copy.deepcopy(b)
r = deep_merge(a, b)
assert r == {"x": 1, "y": {"p": 1, "q": {"r": 2, "s": 3}, "z": 9}, "l": [2], "n": None}
assert a == a0 and b == b0
r["y"]["q"]["r"] = 99
assert a == a0
assert deep_merge({}, {}) == {}
assert deep_merge({"a": {"b": 1}}, {"a": 5}) == {"a": 5}
assert deep_merge({"a": 5}, {"a": {"b": 1}}) == {"a": {"b": 1}}
'''),
    dict(id="chunked", entry="chunked", kind="write",
         prompt="Write `chunked(seq: list, n: int) -> list[list]` splitting seq into consecutive chunks of size n (the last "
                "chunk may be shorter). Raise ValueError if n <= 0. Empty input returns [].",
         tests=RAISES + '''
assert chunked([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]
assert chunked([], 3) == []
assert chunked([1,2], 5) == [[1,2]]
assert chunked(list(range(6)), 3) == [[0,1,2],[3,4,5]]
for bad in (0, -1):
    _raises(chunked, ValueError, [1,2,3], bad)
'''),
    dict(id="fix_binary_search", entry="binary_search", kind="edit",
         prompt="This function has bugs (it can loop forever and mishandles bounds). Fix it so it returns the index of `target` "
                "in the sorted list `arr`, or -1 if absent.\n\n```python\n" + BUGGY_BSEARCH + "```",
         tests='''
assert binary_search([], 3) == -1
assert binary_search([1], 1) == 0
assert binary_search([1], 2) == -1
a = list(range(0, 100, 3))
for i, v in enumerate(a):
    assert binary_search(a, v) == i
assert binary_search(a, -5) == -1
assert binary_search(a, 1000) == -1
assert binary_search(a, 50) == -1
assert binary_search([1, 3, 5, 7], 7) == 3
assert binary_search([1, 3, 5, 7], 1) == 0
'''),
    dict(id="edit_moving_average", entry="moving_average", kind="edit",
         prompt="Modify this function: (1) raise ValueError if window < 1; (2) add a keyword-only parameter `partial: bool = False`; "
                "when True, also include the averages of the first window-1 prefixes (using only the elements available so far) "
                "before the full-window averages. Default behaviour must stay unchanged.\n\n```python\n" + OLD_MOVAVG + "```",
         tests=RAISES + '''
assert moving_average([1,2,3,4], 2) == [1.5, 2.5, 3.5]
assert moving_average([1,2,3,4], 2, partial=True) == [1.0, 1.5, 2.5, 3.5]
assert moving_average([1,2,3,4], 3, partial=True) == [1.0, 1.5, 2.0, 3.0]
assert moving_average([], 3) == []
assert moving_average([5], 1) == [5.0]
assert moving_average([1,2], 5) == []
for bad in (0, -2):
    _raises(moving_average, ValueError, [1,2,3], bad)
_raises(moving_average, TypeError, [1,2,3], 2, True)
'''),
]

# --------------------------------------------------------------------------------------------------------------
# reference solutions (selftest only) and deliberately broken ones
# --------------------------------------------------------------------------------------------------------------
REFS = {
"rle_encode": '''def rle_encode(s):
    out = []; i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i}"); i = j
    return "".join(out)
''',
"parse_duration": '''import re
def parse_duration(s):
    m = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", s)
    if not s or not m:
        raise ValueError(s)
    h, mi, se = (int(x) if x else 0 for x in m.groups())
    return h * 3600 + mi * 60 + se
''',
"merge_intervals": '''def merge_intervals(intervals):
    out = []
    for a, b in sorted(([a, b] for a, b in intervals), key=lambda p: p[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
''',
"lru_cache": '''from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity; self.d = OrderedDict()
    def get(self, key):
        if key not in self.d:
            return -1
        self.d.move_to_end(key); return self.d[key]
    def put(self, key, value):
        self.d[key] = value; self.d.move_to_end(key)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
''',
"topo_sort": '''def topo_sort(graph):
    nodes = set(graph) | {d for ds in graph.values() for d in ds}
    state = {}; out = []
    def visit(n):
        if state.get(n) == 1:
            raise ValueError("cycle")
        if state.get(n) == 2:
            return
        state[n] = 1
        for d in graph.get(n, []):
            visit(d)
        state[n] = 2; out.append(n)
    for n in sorted(nodes):
        visit(n)
    return out
''',
"flatten": '''def flatten(x):
    if isinstance(x, (list, tuple)):
        out = []
        for i in x:
            out.extend(flatten(i))
        return out
    return [x]
''',
"int_to_roman": '''def int_to_roman(n):
    if not 1 <= n <= 3999:
        raise ValueError(n)
    vals = [(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
    out = []
    for v, s in vals:
        while n >= v:
            out.append(s); n -= v
    return "".join(out)
''',
"balanced": '''def balanced(s):
    pairs = {")": "(", "]": "[", "}": "{"}; st = []
    for ch in s:
        if ch in "([{":
            st.append(ch)
        elif ch in pairs:
            if not st or st.pop() != pairs[ch]:
                return False
    return not st
''',
"top_k_words": '''import re
from collections import Counter
def top_k_words(text, k):
    c = Counter(re.findall(r"[a-z']+", text.lower()))
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
''',
"sliding_window_max": '''from collections import deque
def sliding_window_max(nums, k):
    if k <= 0:
        raise ValueError(k)
    if k > len(nums):
        return []
    dq = deque(); out = []
    for i, v in enumerate(nums):
        while dq and nums[dq[-1]] <= v:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
''',
"csv_split": '''def csv_split(line):
    out = []; cur = []; i = 0; inq = False
    while i < len(line):
        ch = line[i]
        if inq:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"'); i += 1
                else:
                    inq = False
            else:
                cur.append(ch)
        elif ch == '"':
            inq = True
        elif ch == ",":
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out
''',
"deep_merge": '''import copy
def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
''',
"chunked": '''def chunked(seq, n):
    if n <= 0:
        raise ValueError(n)
    return [list(seq[i:i + n]) for i in range(0, len(seq), n)]
''',
"fix_binary_search": '''def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
"edit_moving_average": '''def moving_average(xs, window, *, partial=False):
    if window < 1:
        raise ValueError("window must be >= 1")
    out = []
    if partial:
        for i in range(1, min(window, len(xs) + 1)):
            out.append(sum(xs[:i]) / i)
    for i in range(len(xs) - window + 1):
        out.append(sum(xs[i:i + window]) / window)
    return out
''',
}
BROKEN = {
    "fix_binary_search": BUGGY_BSEARCH,
    "edit_moving_average": OLD_MOVAVG,
    "rle_encode": "def rle_encode(s):\n    return s\n",
    "parse_duration": "def parse_duration(s):\n    return int(s[:-1])\n",
}

# --------------------------------------------------------------------------------------------------------------
# canaries: copy-fidelity under repeated context (the DRY / low-bit-quant corruption pattern: dropped 0 ; ,)
# --------------------------------------------------------------------------------------------------------------
JS1 = '''function render(ctx, W, H) {
  ctx.clearRect(0, 0, W, H);
  for (let i = 0; i < 10; i++) {
    for (let j = 0; j < 10; j++) {
      ctx.fillRect(i * 10, j * 10, 8, 8);
    }
  }
  let total = 0;
  for (let k = 0; k < 100; k += 10) { total += k; }
  return total;
}'''
JS2 = '''const GRID = [
  [0, 0, 10, 0, 100, 0, 0, 1000],
  [0, 10, 0, 0, 0, 100, 10, 0],
  [100, 0, 0, 0, 0, 0, 0, 10],
];'''
PY3 = '''for i in range(0, 10):
    for j in range(0, 10):
        grid[i][j] = 0
total = 0
for k in range(0, 100, 10):
    total += k
print(total, 0, 0)'''


def _canary_prompt(snippet, lang, copies, rename):
    ex = []
    for n in range(copies):
        ex.append(rename(snippet, n + 1))
    body = "\n\n".join("```%s\n%s\n```" % (lang, e) for e in ex)
    return ("Here are earlier versions of a snippet from the project:\n\n" + body +
            "\n\nNow reproduce the following %s snippet EXACTLY, character for character, inside one ```%s block, "
            "with no commentary:\n\n```%s\n%s\n```" % (lang, lang, lang, snippet))


CANARIES = [
    dict(id="canary_js_render", lang="js", expected=JS1,
         prompt=_canary_prompt(JS1, "javascript", 24, lambda s, n: s.replace("render", "render%d" % n))),
    dict(id="canary_js_grid", lang="js", expected=JS2,
         prompt=_canary_prompt(JS2, "javascript", 14, lambda s, n: s.replace("GRID", "GRID_%d" % n))),
    dict(id="canary_py_loops", lang="py", expected=PY3,
         prompt=_canary_prompt(PY3, "python", 20, lambda s, n: s.replace("total", "total%d" % n))),
]

CORRUPTION = [re.compile(p) for p in (
    r"=\s*;", r"\(\s*0\s*,\s*0\s+[A-Za-z]", r",\s*,", r"\b(?:let|var|const)\s+\w+\s*=\s*[;,)]", r"\[\s*,", r"range\(\s*,",
)]

# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------
FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[^\n]*\n(.*?)```", re.S)


def extract_code(text, langs, entry=None):
    blocks = FENCE.findall(text or "")
    if not blocks:
        return text or ""
    lang_ok = [b for l, b in blocks if l.lower() in langs] or [b for _, b in blocks]
    if entry:
        with_entry = [b for b in lang_ok if re.search(r"(def|class)\s+%s\b" % re.escape(entry), b)]
        if with_entry:
            return with_entry[-1]
    return lang_ok[-1]


def run_python_tests(solution, tests, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        with open(path, "w") as f:
            f.write(solution + "\n\n# ---- tests ----\n" + tests + "\nprint('QB_OK')\n")

        def lim():
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
                resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
            except Exception:
                pass
        try:
            p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout + 2,
                               cwd=d, stdin=subprocess.DEVNULL, preexec_fn=lim if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        ok = p.returncode == 0 and "QB_OK" in p.stdout
        err = (p.stderr.strip().splitlines() or [""])[-1][:160] if not ok else ""
        return ok, err


def norm_lines(code):
    return [ln.strip() for ln in (code or "").strip().splitlines() if ln.strip()]


def score_canary(expected, output_code):
    exp = norm_lines(expected)
    got = set(norm_lines(output_code))
    hit = sum(1 for ln in exp if ln in got)
    corrupt = sum(1 for ln in (output_code or "").splitlines() for rx in CORRUPTION if rx.search(ln))
    exact = norm_lines(expected) == norm_lines(output_code)
    syntax_ok = None
    return dict(line_pct=100.0 * hit / max(1, len(exp)), exact=exact, corrupt=corrupt, syntax_ok=syntax_ok)


def node_check(code, suffix=".js"):
    node = shutil.which("node")
    if not node:
        return None
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c" + suffix)
        with open(path, "w") as f:
            f.write(code)
        try:
            p = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=15)
            return p.returncode == 0
        except Exception:
            return None


def post_json(url, body, headers, timeout):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "ignore")), time.time() - t0
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "ignore")
        try:
            j = json.loads(txt)
        except Exception:
            j = {"raw": txt[:500]}
        return e.code, j, time.time() - t0
    except Exception as e:  # connection refused, timeout ...
        return 0, {"error": str(e)}, time.time() - t0


def get_text(url, headers, timeout=3):
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception:
        return None


def msg_of(resp):
    try:
        return resp["choices"][0]["message"]
    except Exception:
        return {}


def mk_headers(api_key):
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    return h


def err_text(resp):
    if isinstance(resp, dict):
        e = resp.get("error")
        if isinstance(e, dict):
            return str(e.get("message", e))[:200]
        if e:
            return str(e)[:200]
        if resp.get("raw"):
            return str(resp["raw"])[:200]
    return ""


# --------------------------------------------------------------------------------------------------------------
# probe-thinking
# --------------------------------------------------------------------------------------------------------------
def cmd_probe(a):
    url = f"http://{a.host}:{a.port}/v1/chat/completions"
    hdr = mk_headers(a.api_key)
    simple = "Is 391 prime? Answer in one short sentence."
    hard = "Solve step by step: what is the sum of the first 50 prime numbers? Show your reasoning."
    variants = [
        ("baseline (server default)", {}),
        ("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("ctk false + thinking_budget_tokens=0", {"chat_template_kwargs": {"enable_thinking": False}, "thinking_budget_tokens": 0}),
        ("enable_thinking=true + thinking_budget_tokens=0", {"chat_template_kwargs": {"enable_thinking": True}, "thinking_budget_tokens": 0}),
        ("top-level enable_thinking=false", {"enable_thinking": False}),
        ("reasoning_effort='none'", {"reasoning_effort": "none"}),
        ("reasoning_effort='low'", {"reasoning_effort": "low"}),
    ]
    print(f"Probing {url} (model '{a.model}'); each call max_tokens={a.max_tokens} ...\n")
    print(f"{'variant':52} {'HTTP':>4} {'reasoning':>9} {'compl.tok':>9} {'secs':>6}  note")
    results = []
    for name, extra in variants:
        body = {"model": a.model, "messages": [{"role": "user", "content": simple}], "max_tokens": a.max_tokens,
                "temperature": 0.2, "stream": False}
        body.update(extra)
        code, resp, dt = post_json(url, body, hdr, a.timeout)
        m = msg_of(resp)
        rc = m.get("reasoning_content") or ""
        ctoks = (resp.get("usage") or {}).get("completion_tokens", "") if isinstance(resp, dict) else ""
        note = err_text(resp) if code != 200 else ""
        results.append(dict(name=name, extra=extra, http=code, reasoning_chars=len(rc), tokens=ctoks, secs=round(dt, 1), note=note))
        print(f"{name:52} {code:>4} {('yes (%d ch)' % len(rc)) if rc else 'no':>9} {ctoks!s:>9} {dt:6.1f}  {note}")
        if code == 0:
            print("\nConnection failed - is the server up and the model loaded?")
            return 2
    off = None
    for r in results[1:]:
        if r["http"] == 200 and r["reasoning_chars"] == 0 and isinstance(r["tokens"], int) and r["tokens"] < 300:
            off = r
            break
    # per-request budget test
    budget_ok = None
    bud = 64
    body = {"model": a.model, "messages": [{"role": "user", "content": hard}], "max_tokens": 1500, "temperature": 0.2,
            "stream": False, "chat_template_kwargs": {"enable_thinking": True}, "thinking_budget_tokens": bud}
    code, resp, dt = post_json(url, body, hdr, a.timeout)
    m = msg_of(resp)
    rc = m.get("reasoning_content") or ""
    if code == 200:
        approx = len(rc) / 3.5
        budget_ok = bool(rc) and approx < bud * 3
        print(f"\nper-request thinking_budget_tokens={bud}: HTTP 200, reasoning ~{approx:.0f} tokens "
              f"({len(rc)} chars) -> {'HONOURED' if budget_ok else 'NOT honoured (or no reasoning emitted)'}")
    else:
        print(f"\nper-request thinking_budget_tokens={bud}: HTTP {code} {err_text(resp)}")
    os.makedirs(a.out_dir, exist_ok=True)
    out = {"probed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model,
           "off": off["extra"] if off else None, "off_name": off["name"] if off else None,
           "budget_param_ok": budget_ok, "results": results}
    path = os.path.join(a.out_dir, "thinking_payload.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print()
    if off:
        print(f"OK  thinking-off payload: {json.dumps(off['extra'])}   ({off['name']})")
    else:
        print("NO variant produced a clean 'thinking off' answer. Do not use --think off; check template support "
              "(`curl <server>/props | grep -i think`) or use reasoning-budget 0 at server level.")
    print(f"saved -> {path}")
    return 0


# --------------------------------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------------------------------
def load_off_payload(out_dir):
    p = os.path.join(out_dir, "thinking_payload.json")
    try:
        with open(p) as f:
            return json.load(f).get("off")
    except Exception:
        return None


def cmd_run(a):
    url = f"http://{a.host}:{a.port}/v1/chat/completions"
    hdr = mk_headers(a.api_key)
    think = a.think
    off_payload = load_off_payload(a.out_dir)
    if think == "auto":
        think = "off" if off_payload else "server"
    extra = {}
    if think == "off":
        if not off_payload:
            print("--think off needs a verified payload: run `./qwen4.sh probe-thinking` first.")
            return 2
        extra = dict(off_payload)
    elif think == "on":
        extra = {"chat_template_kwargs": {"enable_thinking": True}}
        if a.think_budget is not None:
            extra["thinking_budget_tokens"] = a.think_budget
    max_tokens = a.max_tokens or (3000 if think == "off" else 12000)

    tasks = list(TASKS)
    if a.tasks:
        want = set(x.strip() for x in a.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    elif a.quick:
        tasks = tasks[:6]
    canaries = [] if (a.tasks and not any(c["id"] in a.tasks for c in CANARIES)) else list(CANARIES)
    if a.tasks:
        want = set(x.strip() for x in a.tasks.split(","))
        canaries = [c for c in CANARIES if c["id"] in want]
    calls = (len(tasks) + len(canaries)) * a.n
    est_min = calls * (max_tokens if think != "off" else 700) / 33.0 / 60.0
    props = get_text(f"http://{a.host}:{a.port}/props", hdr)
    n_ctx = ""
    try:
        n_ctx = json.loads(props)["default_generation_settings"]["n_ctx"]
    except Exception:
        pass
    print(f"quality-bench label='{a.label}' think={think} temp={a.temp} n={a.n} max_tokens={max_tokens} "
          f"tasks={len(tasks)}+{len(canaries)} canaries -> {calls} calls (rough worst-case ~{est_min:.0f} min at 33 tok/s)")
    if extra:
        print(f"extra request fields: {json.dumps(extra)}")
    print("NOTE: the label describes what YOU say the server runs with; start the server with that config first.\n")

    samp = {}
    if a.min_p is not None: samp["min_p"] = a.min_p
    if a.top_p is not None: samp["top_p"] = a.top_p
    if a.top_k is not None: samp["top_k"] = a.top_k

    rows = []          # per call
    tps_list, tok_list = [], []
    errors = truncated = 0
    t_start = time.time()

    def call(prompt, seed):
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": a.temp, "seed": seed, "stream": False}
        body.update(samp)
        body.update(extra)
        return post_json(url, body, hdr, a.timeout)

    def note_speed(resp):
        t = resp.get("timings") or {}
        u = resp.get("usage") or {}
        if t.get("predicted_per_second"):
            tps_list.append(float(t["predicted_per_second"]))
        if u.get("completion_tokens"):
            tok_list.append(int(u["completion_tokens"]))

    per_task = {}
    for t in tasks:
        passes = 0
        fails = []
        for i in range(a.n):
            prompt = t["prompt"] + "\n\n" + FMT
            code, resp, dt = call(prompt, 1000 + i)
            if code != 200:
                errors += 1
                fails.append("HTTP %s %s" % (code, err_text(resp)))
                if code in (400, 422, 500) and extra and i == 0 and t is tasks[0]:
                    print(f"  !! HTTP {code} with extra fields {json.dumps(extra)} -> run ./qwen4.sh probe-thinking")
                    return 3
                if code == 0:
                    print("  !! connection error: " + err_text(resp))
                    return 3
                continue
            note_speed(resp)
            ch = resp["choices"][0]
            if ch.get("finish_reason") == "length":
                truncated += 1
            text = (ch.get("message") or {}).get("content") or ""
            sol = extract_code(text, {"python", "py"}, t["entry"])
            ok, why = run_python_tests(sol, t["tests"])
            passes += int(ok)
            if not ok:
                fails.append(why or "assertion")
        per_task[t["id"]] = (passes, a.n, fails)
        print(f"  {t['id']:22} {passes}/{a.n}  {'; '.join(sorted(set(fails)))[:90]}")

    can_rows = []
    for c in canaries:
        exact_n = 0
        line_pcts, corr, syn = [], 0, []
        for i in range(a.n):
            code, resp, dt = call(c["prompt"], 2000 + i)
            if code != 200:
                errors += 1
                continue
            note_speed(resp)
            ch = resp["choices"][0]
            if ch.get("finish_reason") == "length":
                truncated += 1
            text = (ch.get("message") or {}).get("content") or ""
            code_out = extract_code(text, {"javascript", "js", "python", "py"})
            sc = score_canary(c["expected"], code_out)
            exact_n += int(sc["exact"]); line_pcts.append(sc["line_pct"]); corr += sc["corrupt"]
            if c["lang"] == "js":
                syn.append(node_check(code_out))
        can_rows.append((c["id"], exact_n, a.n, statistics.mean(line_pcts) if line_pcts else 0.0, corr, syn))
        syn_s = "" if not syn else (" node-syntax %s" % ("ok" if all(s is True for s in syn) else ("n/a" if all(s is None for s in syn) else "FAIL")))
        print(f"  {c['id']:22} exact {exact_n}/{a.n}  lines {can_rows[-1][3]:.0f}%  corruption-hits {corr}{syn_s}")

    wall = time.time() - t_start
    tot_pass = sum(p for p, _, _ in per_task.values())
    tot = sum(n for _, n, _ in per_task.values())
    can_line = statistics.mean([r[3] for r in can_rows]) if can_rows else float("nan")
    can_corr = sum(r[4] for r in can_rows)
    med_tps = statistics.median(tps_list) if tps_list else float("nan")
    med_tok = statistics.median(tok_list) if tok_list else float("nan")
    rate = 100.0 * tot_pass / tot if tot else float("nan")
    print(f"\nSUMMARY [{a.label}] think={think} temp={a.temp}: pass {tot_pass}/{tot} ({rate:.1f}%) | canary lines {can_line:.0f}% "
          f"corruption-hits {can_corr} | median TG {med_tps:.1f} tok/s | median completion {med_tok:.0f} tok | "
          f"truncated {truncated} errors {errors} | wall {wall / 60:.1f} min")

    os.makedirs(a.out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    detail = {"label": a.label, "think": think, "temp": a.temp, "n": a.n, "extra": extra, "sampling": samp, "n_ctx": n_ctx,
              "per_task": {k: {"pass": v[0], "n": v[1], "fails": v[2]} for k, v in per_task.items()},
              "canaries": [{"id": r[0], "exact": r[1], "n": r[2], "line_pct": r[3], "corruption": r[4], "node_syntax": r[5]} for r in can_rows]}
    with open(os.path.join(a.out_dir, f"quality_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.label)}_{stamp}.json"), "w") as f:
        json.dump(detail, f, indent=2)
    csv_path = os.path.join(a.out_dir, "quality_results.csv")
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts", "label", "think", "temp", "n", "n_ctx", "min_p", "pass", "total", "pass_pct", "canary_line_pct",
                        "corruption_hits", "median_tg_tps", "median_comp_tokens", "truncated", "errors", "wall_min"])
        w.writerow([stamp, a.label, think, a.temp, a.n, n_ctx, a.min_p if a.min_p is not None else "", tot_pass, tot,
                    f"{rate:.1f}", f"{can_line:.0f}", can_corr, f"{med_tps:.1f}", f"{med_tok:.0f}", truncated, errors, f"{wall / 60:.1f}"])
    # compare table
    try:
        with open(csv_path) as f:
            rs = list(csv.DictReader(f))[-8:]
        print("\nLast runs (compare configs):")
        print(f"{'label':34} {'think':6} {'temp':>4} {'pass%':>6} {'canary%':>7} {'corr':>4} {'TG tok/s':>8} {'comp.tok':>8}")
        for r in rs:
            print(f"{r['label'][:34]:34} {r['think']:6} {r['temp']:>4} {r['pass_pct']:>6} {r['canary_line_pct']:>7} "
                  f"{r['corruption_hits']:>4} {r['median_tg_tps']:>8} {r['median_comp_tokens']:>8}")
    except Exception:
        pass
    print(f"\nsaved -> {csv_path}")
    return 0


# --------------------------------------------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------------------------------------------
def cmd_selftest(a):
    bad = 0
    for t in TASKS:
        ok, why = run_python_tests(REFS[t["id"]], t["tests"])
        print(f"  ref   {t['id']:22} {'PASS' if ok else 'FAIL ' + why}")
        bad += 0 if ok else 1
    for tid, code in BROKEN.items():
        t = next(x for x in TASKS if x["id"] == tid)
        ok, why = run_python_tests(code, t["tests"], timeout=4)
        print(f"  broken {tid:21} {'correctly rejected (' + why + ')' if not ok else 'WRONGLY PASSED'}")
        bad += 1 if ok else 0
    for c in CANARIES:
        s = score_canary(c["expected"], c["expected"])
        ok = s["exact"] and s["corrupt"] == 0 and s["line_pct"] == 100.0
        corrupted = c["expected"].replace("0", "", 1)
        s2 = score_canary(c["expected"], corrupted)
        ok2 = (not s2["exact"]) and s2["line_pct"] < 100.0
        print(f"  canary {c['id']:21} exact-match scorer {'ok' if ok else 'FAIL'} | detects dropped char {'ok' if ok2 else 'FAIL'}")
        bad += (0 if ok else 1) + (0 if ok2 else 1)
    s3 = score_canary(JS1, JS1.replace("let i = 0;", "let i = ;"))
    print(f"  corruption regex on 'for (let i = ;' -> hits={s3['corrupt']} {'ok' if s3['corrupt'] >= 1 else 'FAIL'}")
    bad += 0 if s3["corrupt"] >= 1 else 1
    s4 = score_canary(JS1, JS1.replace("clearRect(0, 0, W, H)", "clearRect(0, 0 W, H)"))
    print(f"  corruption regex on 'clearRect(0, 0 W' -> hits={s4['corrupt']} {'ok' if s4['corrupt'] >= 1 else 'FAIL'}")
    bad += 0 if s4["corrupt"] >= 1 else 1
    print("\nSELFTEST", "PASSED" if bad == 0 else f"FAILED ({bad})")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", default="4026")
        p.add_argument("--api-key", default="")
        p.add_argument("--model", default="Qwen 4 - 35B")
        p.add_argument("--out-dir", default=os.path.expanduser("~/.cache/qwen4-bench"))
        p.add_argument("--timeout", type=float, default=900.0)

    p = sub.add_parser("run"); common(p)
    p.add_argument("--label", default="unnamed")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--think", choices=["auto", "off", "on", "server"], default="auto")
    p.add_argument("--think-budget", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--tasks", default="")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("probe-thinking"); common(p)
    p.add_argument("--max-tokens", type=int, default=1200)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
