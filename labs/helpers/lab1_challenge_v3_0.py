"""Provided tools for Lab 1's optional challenge: a better language model with 40,000 counts.

You do not need to read this file. Lab 1's notebook downloads it when you start the challenge, checks its digest and
imports it. It holds the challenge's rules (the merge and count budgets, the supported encoders, the mixing rules), the
experiment tools and the submission writer. It holds no scoring formula of its own: every probability goes through
your sequence_bits from Lab 1, which the challenge looks up each time it scores, so a fix you make in Lab 1 is used by
your next experiment.

Challenge version language-model-v3, helper release 3.0. A released file is never edited: a change ships as a new
file (lab1_challenge_v3_1.py), so a notebook saved earlier keeps loading the file its digest names.

Staff: the leaderboard's evaluator is _workfiles/challenges/tokenizer/tokeval_v3.py, which never runs learner code;
tests/test_helper_v3.py checks this file against it.
"""
from __future__ import annotations

import copy
import heapq
import json
import math
import os
import re
import time
from collections import Counter
from functools import lru_cache

VERSION = "language-model-v3"
RELEASE = "3.0"
MAX_MERGES = 500
MAX_COUNTS = 40000
MAX_ORDER = 5
MAX_TABLES = 3
ALPHABET = tuple(sorted("abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'\"()- "))
PIECE = re.compile(r" ?[a-z0-9]+| ?[^\sa-z0-9]+|\s+")
LAMBDAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
BOS = "<s>"
KINDS = ("mine", "reference", "worked example", "example", "my lab")
NO_LIMIT = 10 ** 9
_MISSING = {"my lab": "No completed Lab 1 model in this session: MY_MERGES is not set. Run Part II's Task 4 cell to "
                      "add it, load a saved record with challenge.load(), or start from the reference."}


class ScorerError(Exception):
    """sequence_bits is missing or no longer passes the checks, so no score would mean anything."""


# ---------------------------------------------------------------- tokenizers (fixed by the rules)

def _merge(seq, a, b):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(seq[i]); i += 1
    return out


def check_merges(merges, budget=MAX_MERGES):
    """The rules the scorer applies to a merge list. Returns the merges as tuples, or stops with the first problem."""
    if not isinstance(merges, (list, tuple)):
        raise ValueError("The merges are a list of pairs of strings.")
    if len(merges) > budget:
        raise ValueError(f"{len(merges)} merges is over the budget of {budget}.")
    vocab = set(ALPHABET)
    out = []
    for i, m in enumerate(merges):
        if not (isinstance(m, (list, tuple)) and len(m) == 2 and all(isinstance(s, str) for s in m)):
            raise ValueError(f"Merge {i} is not a pair of strings: {m!r}")
        a, b = m
        for half in (a, b):
            if half not in vocab:
                raise ValueError(f"Merge {i}: {half!r} is not a token yet. Each half must be a character or an earlier merge's result.")
        if a + b in vocab:
            raise ValueError(f"Merge {i}: {a + b!r} is already a token.")
        if len(a + b) > 64:
            raise ValueError(f"Merge {i}: tokens are limited to 64 characters.")
        vocab.add(a + b)
        out.append((a, b))
    return out


def check_tokenizer(tokenizer, budget=MAX_MERGES):
    if not isinstance(tokenizer, dict):
        raise ValueError('The tokenizer is a dict: {"merges": [...], "encoder": "bpe" or "fewest", "pieces": "within" or "across"}.')
    merges = check_merges(tokenizer.get("merges", []), budget)
    encoder, pieces = tokenizer.get("encoder", "bpe"), tokenizer.get("pieces", "within")
    if encoder not in ("bpe", "fewest"):
        raise ValueError(f'Unknown encoder {encoder!r}: use "bpe" or "fewest".')
    if pieces not in ("within", "across"):
        raise ValueError(f'Unknown pieces {pieces!r}: use "within" or "across".')
    if pieces == "across" and encoder != "bpe":
        raise ValueError('Pieces "across" works with the "bpe" encoder only.')
    return merges, encoder, pieces


def _bpe_within(merges):
    """Lab 1's encoder: each piece starts as characters, then the merges apply in order."""
    cache = {}

    def encode(text):
        out = []
        for piece in PIECE.findall(text):
            s = cache.get(piece)
            if s is None:
                s = list(piece)
                for a, b in merges:
                    if len(s) < 2:
                        break
                    if a in s:
                        s = _merge(s, a, b)
                cache[piece] = s
            out.extend(s)
        return out
    return encode


def _fewest_within(merges):
    """Each piece split into the fewest tokens of the vocabulary; on a tie, the split whose first token is longest."""
    vocab = set(ALPHABET) | {a + b for a, b in merges}
    longest = max(len(v) for v in vocab)

    @lru_cache(maxsize=None)
    def split(piece):
        n = len(piece)
        best, first = [0] * (n + 1), [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            b = None
            for j in range(min(n, i + longest), i, -1):
                if piece[i:j] in vocab and (b is None or 1 + best[j] < b):
                    b, first[i] = 1 + best[j], j
            best[i] = b
        out, i = [], 0
        while i < n:
            out.append(piece[i:first[i]]); i = first[i]
        return tuple(out)

    def encode(text):
        out = []
        for piece in PIECE.findall(text):
            out.extend(split(piece))
        return out
    return encode


def _bpe_across(merges):
    """The merges applied in order over the whole story, so a token may join two pieces (for example "of the")."""
    rank = {pair: r for r, pair in enumerate(merges)}

    def encode(text):
        tok = list(text)
        n = len(tok)
        if n < 2:
            return tok
        nxt, prv = list(range(1, n)) + [-1], list(range(-1, n - 1))
        heap = [(rank[(tok[i], tok[i + 1])], i) for i in range(n - 1) if (tok[i], tok[i + 1]) in rank]
        heapq.heapify(heap)
        while heap:
            r, i = heapq.heappop(heap)
            if tok[i] is None:
                continue
            j = nxt[i]
            if j < 0 or rank.get((tok[i], tok[j])) != r:
                continue
            tok[i], tok[j] = tok[i] + tok[j], None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                q = rank.get((tok[i], tok[k]))
                if q is not None:
                    heapq.heappush(heap, (q, i))
            left = prv[i]
            if left >= 0:
                q = rank.get((tok[left], tok[i]))
                if q is not None:
                    heapq.heappush(heap, (q, left))
        return [t for t in tok if t is not None]
    return encode


def make_encoder(tokenizer, budget=MAX_MERGES):
    """The tokenizer part of a design, as a function from text to tokens, and the vocabulary size."""
    merges, encoder, pieces = check_tokenizer(tokenizer, budget)
    if pieces == "across":
        enc = _bpe_across(merges)
    elif encoder == "bpe":
        enc = _bpe_within(merges)
    else:
        enc = _fewest_within(merges)
    return enc, len(ALPHABET) + len(merges)


# ---------------------------------------------------------------- counts, mixing rules, plain helpers

def grams(tokens, n):
    """Every n-gram of a story: n - 1 start symbols first, so every token is predicted, the first one included."""
    s = [BOS] * (n - 1) + list(tokens)
    return [tuple(s[i - n + 1:i + 1]) for i in range(n - 1, len(s))]


def most_frequent(counts, k):
    """The k most frequent n-grams, ties broken by the n-grams' text, so the result is the same on every run."""
    if k >= len(counts):
        return set(counts)
    return {g for g, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]}


def _check_weights(w, what):
    if any(not isinstance(x, (int, float)) or x is None or x < 0 or math.isnan(x) for x in w):
        raise ValueError(f"{what}: every weight must be a number, 0 or more.")
    if abs(sum(w) - 1.0) > 1e-9:
        raise ValueError(f"{what}: the weights must add up to 1 (they add up to {sum(w)}).")


def _check_adaptive(ad, m):
    if not isinstance(ad, dict):
        raise ValueError('adaptive is a dict: {"on": table, "thresholds": [...], "weights": [[...], ...]}.')
    on, th, ws = ad.get("on"), ad.get("thresholds"), ad.get("weights")
    if not (isinstance(on, int) and 0 <= on < m):
        raise ValueError('adaptive: "on" must be the number of a table (0 for the first).')
    if not (isinstance(th, list) and all(isinstance(t, (int, float)) for t in th) and th == sorted(th)):
        raise ValueError('adaptive: "thresholds" must be a list of numbers in increasing order.')
    if not (isinstance(ws, list) and len(ws) == len(th) + 1):
        raise ValueError('adaptive: one weight list per range, so len(thresholds) + 1 of them.')
    for k, wv in enumerate(ws):
        if not (isinstance(wv, list) and len(wv) == m):
            raise ValueError(f"adaptive: range {k} needs one weight per table.")
        _check_weights(wv, f"range {k}")
    return on, list(th), [list(map(float, wv)) for wv in ws]


def mix_of(reader):
    """The mixing rule of a reader: (fixed weights, None) or (None, (on, thresholds, weights))."""
    comps = reader["components"]
    if reader.get("adaptive") is None:
        w = [c.get("weight", 1.0 if len(comps) == 1 else None) for c in comps]
        _check_weights(w, "weights")
        return w, None
    return None, _check_adaptive(reader["adaptive"], len(comps))


def _mix_args(design):
    w, ad = mix_of(design["reader"])
    return (w, None) if ad is None else (None, dict(on=ad[0], thresholds=ad[1], weights=ad[2]))


def token_bits(table, weights=None, adaptive=None):
    """The cost in bits of every token in a token table under a mix."""
    m = len(table["probs"])
    if adaptive is None:
        if weights is None or len(weights) != m:
            raise ValueError(f"Give one weight per table ({m}).")
        _check_weights(list(weights), "weights")
        rule = lambda i: weights
    else:
        on, th, ws = _check_adaptive(adaptive, m)
        S = table["support"][on]
        rule = lambda i: ws[sum(S[i] >= t for t in th)]
    P = table["probs"]
    out = []
    for i in range(len(P[0])):
        w = rule(i)
        out.append(-math.log2(sum(w[k] * P[k][i] for k in range(m))))
    return out


def score_weights(table, weights=None, adaptive=None):
    """Bits per character of a mix on the story in a token table: fixed weights (one per table, adding up to 1), or
    adaptive = {"on": table, "thresholds": [...], "weights": [[...], ...]}. It scores; it does not choose."""
    total = 0.0
    for b in token_bits(table, weights, adaptive):
        total += b
    return total / table["chars"]


def plain(design):
    """A copy of a design as plain data, the form the leaderboard receives. Later edits to the design do not reach it."""
    return json.loads(json.dumps({"tokenizer": design["tokenizer"], "reader": design["reader"]}))


def _key(obj):
    return json.dumps(obj, sort_keys=True)


def _remember(cache, key, value, limit):
    if len(cache) >= limit:
        cache.pop(next(iter(cache)))
    cache[key] = value


class Table:
    """One n-gram table: the kept counts and their history totals. sequence_bits scores it, with the history (the
    tokens before the last one, as a tuple) in the place of the previous token."""

    def __init__(self, order, kept, counts, V, sequence_bits):
        self.order, self.V, self._sequence_bits = order, V, sequence_bits
        self.pairs, self.contexts = Counter(), Counter()
        for g in kept:
            self.pairs[(g[:-1], g[-1])] = counts[g]
            self.contexts[g[:-1]] += counts[g]
        self.lam = None

    def bits(self, g, lam=None):
        return self._sequence_bits([g[:-1], g[-1]], self.pairs, self.contexts, self.V, self.lam if lam is None else lam)

    def prob(self, g):
        return 2.0 ** -self.bits(g)


# ---------------------------------------------------------------- the checks sequence_bits must pass

_LAB = ({("a", "b"): 2, ("b", "a"): 1}, {"a": 2, "b": 1})
_TRI = ({(("the", "cat"), "sat"): 1, (("the", "cat"), "mat"): 1}, {("the", "cat"): 2})
CHECKS = (
    ("Lab 1's first check: b always followed a", (["a", "b"], *_LAB, 2, 0), 0.0),
    ("Lab 1's second check: (0 + 1) / (1 + 2)", (["b", "b"], *_LAB, 2, 1), math.log2(3)),
    ("three tokens: two factors, added", (["a", "b", "a"], *_LAB, 2, 1), 1.0),
    ("a history of two tokens, as a tuple", ([("the", "cat"), "sat"], *_TRI, 6, 0.1), -math.log2(1.1 / 2.6)),
    ("a history the table kept nothing for", ([("x", "y"), "z"], {}, {}, 548, 0.1), math.log2(548)),
)


def _probe(fn):
    """Run every check. Returns the values, or raises ScorerError naming the first check that fails."""
    out = []
    for label, args, want in CHECKS:
        try:
            got = fn(*args)
        except Exception as e:                                   # a learner's function can fail in any way
            raise ScorerError(f"sequence_bits stopped on the check '{label}': {type(e).__name__}: {e}. "
                              "Fix it in Lab 1's Task 2 cell, run that cell, then run this one again.") from None
        if not isinstance(got, (int, float)) or not abs(got - want) < 1e-9:
            raise ScorerError(f"sequence_bits gives {got!r} on the check '{label}', where {want:.6f} is expected. "
                              "Fix it in Lab 1's Task 2 cell, run that cell, then run this one again.")
        out.append(float(got))
    return tuple(out)


# ---------------------------------------------------------------- the challenge

def _same(a, b):
    """Two recorded runs are the same if everything but their number matches."""
    return {k: v for k, v in a.items() if k != "id"} == {k: v for k, v in b.items() if k != "id"}


class Challenge:
    """The challenge's data, scorer and experiment record. The notebook makes one:

        challenge = Challenge(stories=STORIES, get_sequence_bits=lambda: sequence_bits)

    get_sequence_bits is asked for the current function every time the challenge scores. If the function changed, or
    gives different values on the checks, every score that depended on it is thrown away and recomputed.

    Everything a method returns is a copy: changing it, or anything passed to your own functions, cannot change the
    scorer's counts, tables or record.
    """
    on = True

    def __init__(self, stories, get_sequence_bits, quiet=False, record="language_model_history.json"):
        stories = list(stories)
        if len(stories) != 12 or not all(isinstance(s, str) and s for s in stories):
            raise ValueError("The challenge needs Lab 1's twelve stories. Run Lab 1's cell that loads them first.")
        if not callable(get_sequence_bits):
            raise TypeError("get_sequence_bits is a function that returns your sequence_bits, for example "
                            "lambda: sequence_bits.")
        self.train_docs, self.valid_docs, self.dev_docs = stories[:10], [stories[10]], [stories[11]]
        self.max_merges, self.max_counts, self.max_order, self.max_tables = MAX_MERGES, MAX_COUNTS, MAX_ORDER, MAX_TABLES
        self.version, self.release = VERSION, RELEASE
        self._get = get_sequence_bits
        self._fn, self._values = None, None
        self._tokens, self._counts = {}, {}                      # do not depend on sequence_bits
        self._tables, self._token_tables = {}, {}                # do
        self.runs = []
        self.prediction = ""
        self._latest = None
        self.record = record                                     # saved after every run; None keeps nothing on disk
        self._sequence_bits()
        if not quiet:
            print("Your sequence_bits passes the checks. The challenge is ready.")
        if record and os.path.exists(record):
            self.load(record)

    # -------------------------------------------------- the learner's function, current every time

    def _sequence_bits(self):
        try:
            fn = self._get()
        except NameError:
            raise ScorerError("sequence_bits is not defined in this session. Run Lab 1's Task 2 cell first.") from None
        if not callable(fn):
            raise ScorerError("get_sequence_bits must return your sequence_bits function.")
        values = _probe(fn)
        if fn is not self._fn or values != self._values:
            self._tables.clear()
            self._token_tables.clear()
            self._fn, self._values = fn, values
        return fn

    # -------------------------------------------------- tokens and counts (the scorer's own; you get copies)

    def _tokenize(self, tokenizer):
        key = _key(tokenizer)
        if key not in self._tokens:
            encode, V = make_encoder(tokenizer, NO_LIMIT)      # check_design applies the merge limit
            toks = {"V": V, "encode": encode}
            for name, docs in (("train", self.train_docs), ("valid", self.valid_docs), ("dev", self.dev_docs)):
                toks[name] = [encode(d) for d in docs]
                if any("".join(t) != d for d, t in zip(docs, toks[name])):
                    raise ValueError("This tokenizer loses text: joining its tokens does not give back the story.")
            _remember(self._tokens, key, toks, limit=8)
        return self._tokens[key]

    def tokenize(self, tokenizer):
        """Tokens of the training stories, story 11 and story 12 under a tokenizer, and the vocabulary size."""
        toks = self._tokenize(tokenizer)
        return {"V": toks["V"], "encode": toks["encode"],
                **{name: [list(t) for t in toks[name]] for name in ("train", "valid", "dev")}}

    def _training_counts(self, tokenizer, n):
        if not isinstance(n, int) or not 1 <= n <= MAX_ORDER:
            raise ValueError(f"The order of a table is a whole number from 1 to {MAX_ORDER}.")
        key = (_key(tokenizer), n)
        if key not in self._counts:
            c = Counter()
            for t in self._tokenize(tokenizer)["train"]:
                c.update(grams(t, n))
            _remember(self._counts, key, c, limit=8)
        return self._counts[key]

    def training_counts(self, tokenizer, n):
        """How often each n-gram of order n occurs in the training stories under this tokenizer: the counts the scorer
        uses, and you choose which of them a table keeps. The Counter is yours to change; the scorer keeps its own."""
        return Counter(self._training_counts(tokenizer, n))

    # -------------------------------------------------- the rules

    def check_design(self, design, need_weights=True, limits=True):
        """The rules the scorer applies to a whole design. Stops with the first problem. With limits=False the merge
        and count budgets are not applied, so a model built outside the challenge can still be scored for comparison."""
        if not isinstance(design, dict) or "tokenizer" not in design or "reader" not in design:
            raise ValueError('A design is a dict with two parts: {"tokenizer": {...}, "reader": {...}}.')
        check_tokenizer(design["tokenizer"], MAX_MERGES if limits else NO_LIMIT)
        reader = design["reader"]
        if not isinstance(reader, dict) or not isinstance(reader.get("components"), list):
            raise ValueError('The reader is a dict with a list of tables: {"components": [{"order": 2, ...}, ...]}.')
        comps = reader["components"]
        if not 1 <= len(comps) <= MAX_TABLES:
            raise ValueError(f"A reader has 1 to {MAX_TABLES} tables.")
        total = 0
        for i, c in enumerate(comps):
            n = c.get("order") if isinstance(c, dict) else None
            if not isinstance(n, int) or not 1 <= n <= MAX_ORDER:
                raise ValueError(f"Table {i}: the order must be a whole number from 1 to {MAX_ORDER}.")
            counts = self._training_counts(design["tokenizer"], n)
            if "ngrams" in c:
                if not isinstance(c["ngrams"], (list, tuple, set)):
                    raise ValueError(f'Table {i}: "ngrams" is a list of n-grams, each a list or tuple of tokens.')
                kept = set()
                for g in c["ngrams"]:
                    g = tuple(g) if isinstance(g, (list, tuple)) else g
                    if not isinstance(g, tuple) or len(g) != n or g not in counts:
                        raise ValueError(f"Table {i}: {g!r} is not an n-gram of order {n} in the training stories under this tokenizer.")
                    kept.add(g)
                total += len(kept)
            else:
                k = c.get("allocation")
                if not isinstance(k, int) or k < 0:
                    raise ValueError(f'Table {i}: give "ngrams" (a list) or "allocation" (how many of the most frequent to keep).')
                total += min(k, len(counts))
        if limits and total > MAX_COUNTS:
            raise ValueError(f"The tables keep {total:,} n-grams; the budget is {MAX_COUNTS:,}.")
        if need_weights:
            mix_of(reader)

    def compact(self, design, limits=True):
        """A plain copy of a valid design in the one form the leaderboard compares: an explicit n-gram list that keeps
        exactly the most frequent n-grams becomes an "allocation", and a table that keeps every n-gram it could gets
        all the budget the other tables leave. The scorer keeps the same n-grams in every form, so the score is the
        same; the file is smaller, and a reference built through select_counts is recognized as the reference."""
        self.check_design(design, need_weights=False, limits=limits)
        out = plain(design)
        comps, tokenizer = out["reader"]["components"], out["tokenizer"]
        counts = [self._training_counts(tokenizer, c["order"]) for c in comps]
        kept = []
        for c, cnt in zip(comps, counts):
            if "ngrams" in c:
                k = {tuple(g) for g in c["ngrams"]}
                if k == most_frequent(cnt, len(k)):
                    del c["ngrams"]
                    c["allocation"] = len(k)
                kept.append(len(k))
            else:
                kept.append(min(c["allocation"], len(cnt)))
        for i, (c, cnt) in enumerate(zip(comps, counts)):
            if "allocation" in c and kept[i] == len(cnt) and sum(kept) <= MAX_COUNTS:
                c["allocation"] = MAX_COUNTS - (sum(kept) - kept[i])
        return out

    # -------------------------------------------------- tables and scores (the scorer's own; you get copies)

    def _build(self, design, limits=True):
        self.check_design(design, need_weights=False, limits=limits)
        fn = self._sequence_bits()
        tokenizer = design["tokenizer"]
        toks = self._tokenize(tokenizer)
        out = []
        for c in design["reader"]["components"]:
            spec = {"order": c["order"], "ngrams": c["ngrams"]} if "ngrams" in c else {"order": c["order"], "allocation": c["allocation"]}
            key = (_key(tokenizer), _key(spec))
            if key not in self._tables:
                n = c["order"]
                counts = self._training_counts(tokenizer, n)
                kept = {tuple(g) for g in c["ngrams"]} if "ngrams" in c else most_frequent(counts, c["allocation"])
                t = Table(n, kept, counts, toks["V"], fn)
                valid = [g for tokens in toks["valid"] for g in grams(tokens, n)]
                t.lam = min(LAMBDAS, key=lambda lam: sum(t.bits(g, lam) for g in valid))
                _remember(self._tables, key, t, limit=24)
            out.append(self._tables[key])
        return toks, out

    def tables(self, design, limits=True):
        """The scorer's tables for a design (copies). Lambda is chosen for each table on its own, on story 11."""
        toks, ts = self._build(design, limits)
        return self.tokenize(design["tokenizer"]), copy.deepcopy(ts)

    def _token_table(self, design, story=11, limits=True):
        if story not in (11, 12):
            raise ValueError("story is 11 (for choosing) or 12 (for checking).")
        toks, ts = self._build(design, limits)
        key = (_key(design["tokenizer"]),
               _key([{k: v for k, v in c.items() if k != "weight"} for c in design["reader"]["components"]]), story)
        if key not in self._token_tables:
            docs = toks["valid"] if story == 11 else toks["dev"]
            probs, support = [[] for _ in ts], [[] for _ in ts]
            for tokens in docs:
                for k, t in enumerate(ts):
                    for g in grams(tokens, t.order):
                        probs[k].append(t.prob(g))
                        support[k].append(t.contexts.get(g[:-1], 0))
            chars = sum(len(d) for d in (self.valid_docs if story == 11 else self.dev_docs))
            _remember(self._token_tables, key, dict(probs=probs, support=support, chars=chars, story=story,
                                                    tokens=[z for d in docs for z in d]), limit=8)
        return self._token_tables[key]

    def token_table(self, design, story=11, limits=True):
        """For every token of story 11 (or 12): each table's probability for it, and the total of the kept counts in
        its history in each table. The weights in the design are not used. Try weights on it with score_weights."""
        return copy.deepcopy(self._token_table(design, story, limits))

    def evaluate(self, design, quiet=False, limits=True):
        """Score a design the way the leaderboard does: on story 11, where you choose, and on story 12, where you check."""
        started = time.perf_counter()
        self.check_design(design, limits=limits)
        toks, ts = self._build(design, limits)
        w, ad = _mix_args(design)
        dev, valid = self._token_table(design, 12, limits), self._token_table(design, 11, limits)
        bpc, valid_bpc = score_weights(dev, w, ad), score_weights(valid, w, ad)
        n_tok = len(dev["tokens"])
        result = dict(bpc=bpc, valid_bpc=valid_bpc, vocab_size=toks["V"], orders=[t.order for t in ts],
                      retained=[len(t.pairs) for t in ts], lams=[t.lam for t in ts], tokens_per_char=n_tok / dev["chars"],
                      bits_per_token=bpc * dev["chars"] / n_tok,
                      empty_history=[sum(1 for s in S if s == 0) / n_tok for S in dev["support"]],
                      seconds=time.perf_counter() - started)
        if not quiet:
            show(result)
        return result

    def score_weights(self, table, weights=None, adaptive=None):
        """Bits per character of a mix on the story in a token table (see the module function of the same name)."""
        return score_weights(table, weights, adaptive)

    def limits_broken(self, design, result=None):
        """The challenge limits a design breaks, in words; empty if it keeps to all of them."""
        r = result or self.evaluate(design, quiet=True, limits=False)
        out = []
        m = len(design["tokenizer"].get("merges", []))
        if m > MAX_MERGES:
            out.append(f"{m:,} merges (the limit is {MAX_MERGES})")
        if sum(r["retained"]) > MAX_COUNTS:
            out.append(f"{sum(r['retained']):,} counts kept (the limit is {MAX_COUNTS:,})")
        return out

    # -------------------------------------------------- diagnostics

    def _design(self, design):
        """A design, or the design of a recorded run (by number or name)."""
        if isinstance(design, str):
            run = self._find(design)
            return run["design"], run.get("eligible", True)
        return design, True

    def budget(self, design):
        """How each table spends its entries, and how often story 11 reaches a history the table kept nothing for.
        design is a design, or a recorded run's number or name."""
        design, limits = self._design(design)
        toks, ts = self._build(design, limits)
        valid = self._token_table(design, 11, limits)
        n_tok = len(valid["tokens"])
        print(f"{'table':>5}{'order':>7}{'kept':>9}{'histories':>11}{'lambda':>8}{'story-11 tokens, empty history':>32}")
        for k, t in enumerate(ts):
            empty = sum(1 for s in valid["support"][k] if s == 0) / n_tok
            print(f"{k:>5}{t.order:>7}{len(t.pairs):>9,}{len(t.contexts):>11,}{t.lam:>8g}{empty:>32.1%}")
        print(f"total kept {sum(len(t.pairs) for t in ts):,} of {MAX_COUNTS:,}")

    def errors(self, design, n=3, width=1200, story=11):
        """The stretches of a story that cost the most bits per character under a design, shown as tokens. design is a
        design, or a recorded run's number or name."""
        design, limits = self._design(design)
        self.check_design(design, limits=limits)
        w, ad = _mix_args(design)
        table = self._token_table(design, story, limits)
        bits = token_bits(table, w, ad)
        starts, pos = [], 0
        for z in table["tokens"]:
            starts.append(pos); pos += len(z)
        rows = []
        for start in range(0, pos - width // 2, width):
            idx = [i for i, s in enumerate(starts) if start <= s < start + width]
            chars = sum(len(table["tokens"][i]) for i in idx)
            rows.append((sum(bits[i] for i in idx) / chars, start, [table["tokens"][i] for i in idx]))
        rows.sort(reverse=True)
        print(f"story {story}, in stretches of {width:,} characters:")
        for cost, start, toks in rows[:n]:
            print(f"characters {start:,} to {start + width:,}: {cost:.3f} bits per character")
            print("  " + " | ".join(toks[:60]) + (" | ..." if len(toks) > 60 else ""))
        cheap = min(rows)
        print(f"cheapest stretch for comparison: {cheap[0]:.3f} bits per character, from character {cheap[1]:,}")

    # -------------------------------------------------- the experiment record

    def _new_id(self):
        used = {int(r["id"]) for r in self.runs if str(r.get("id", "")).isdigit()}
        return f"{max(used, default=0) + 1:02d}"

    def run(self, design, name, note="", kind="mine", quiet=False):
        """Score a design and keep it with a number and a name, and a copy of the design that later edits cannot change.

        design is a design, or a function with no arguments that returns one (the function is called here, so a
        challenge that is switched off never builds the design). kind is "mine" for your own experiments. The notebook
        records "my lab", "reference", "worked example" and "example" runs once each; recording one again replaces it
        and keeps its number. "my lab" is scored even when it breaks the challenge's limits, so you can compare with
        it; it cannot be submitted. A name may be used again: the number tells the runs apart."""
        if kind not in KINDS:
            raise ValueError(f"kind is one of {', '.join(KINDS)}.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Give the run a name.")
        if callable(design):
            design = design()
        if design is None:
            if not quiet:
                print(_MISSING.get(kind, "Nothing to record: there is no design."))
            return None
        limits = kind != "my lab"
        r = self.evaluate(design, quiet=True, limits=limits)
        broken = self.limits_broken(design, r)
        entry = dict(id=None, name=name.strip(), note=note, kind=kind, valid_bpc=r["valid_bpc"], bpc=r["bpc"],
                     vocab_size=r["vocab_size"], retained=sum(r["retained"]), orders=r["orders"],
                     merges=len(design["tokenizer"].get("merges", [])), eligible=not broken, broken=broken,
                     design=self.compact(design, limits=limits))
        same = next((x for x in self.runs if _same(x, entry)), None)
        if same is not None:                             # the same run recorded again, after a break, is kept once
            entry = same
        else:
            if kind != "mine":
                old = next((x for x in self.runs if x["kind"] == kind and x["name"] == entry["name"]), None)
                if old is not None:
                    entry["id"] = old["id"]
                    self.runs.remove(old)
            entry["id"] = entry["id"] or self._new_id()
            self.runs.append(entry)
        self._latest = entry["id"]
        self._autosave()
        if not quiet:
            show(r, label=f"run {entry['id']}, {entry['name']}")
            if broken:
                print("  over the challenge's limits: " + "; ".join(broken) + ". It is here to compare with; it "
                      "cannot be submitted.")
            ref = self._reference()
            if ref is not None and ref is not entry:
                print(f"  against {ref['name']}: {r['valid_bpc'] - ref['valid_bpc']:+.4f} on story 11")
        return r

    def _reference(self):
        return next((r for r in self.runs if r["kind"] == "reference"), None)

    def _find(self, key):
        """A recorded run by its number ("03") or by its name, if only one run has that name."""
        key = str(key).strip()
        hit = next((r for r in self.runs if r.get("id") == key or (key.isdigit() and r.get("id") == f"{int(key):02d}")), None)
        if hit is not None:
            return hit
        hits = [r for r in self.runs if r["name"] == key]
        if not hits:
            raise ValueError(f"No run numbered or named {key!r}. challenge.history() lists them.")
        if len(hits) > 1:
            raise ValueError(f"{len(hits)} runs are named {key!r}: numbers {', '.join(r['id'] for r in hits)}. "
                             "Use a number from challenge.history().")
        return hits[0]

    def latest(self):
        """The number of the run recorded most recently in this session."""
        if self._latest is None or not any(r.get("id") == self._latest for r in self.runs):
            raise ValueError("No run recorded yet in this session. Run Try your current design first.")
        return self._latest

    def get(self, key):
        """A copy of a recorded run, by its number ("03") or by its name if only one run has that name."""
        return copy.deepcopy(self._find(key))

    def history(self):
        """Every recorded run, best on story 11 first."""
        ref = self._reference()
        print(f"{'no.':>4}  {'run':34}{'story 11':>9}{'vs reference':>14}{'story 12':>10}{'vocab':>7}{'kept':>8}  note")
        for r in sorted(self.runs, key=lambda r: r["valid_bpc"]):
            vs = f"{r['valid_bpc'] - ref['valid_bpc']:>+14.4f}" if ref else f"{'':>14}"
            tag = ("" if r["kind"] == "mine" else f"[{r['kind']}] ") + ("" if r.get("eligible", True) else "[over the limits] ")
            print(f"{r.get('id', ''):>4}  {r['name'][:34]:34}{r['valid_bpc']:>9.4f}{vs}{r['bpc']:>10.4f}{r['vocab_size']:>7}"
                  f"{r['retained']:>8,}  {tag}{r['note']}")

    def best(self):
        """A copy of your own run with the lowest score on story 11, among those within the limits; None before your
        first."""
        mine = [r for r in self.runs if r["kind"] == "mine" and r.get("eligible", True)]
        return copy.deepcopy(min(mine, key=lambda r: r["valid_bpc"])) if mine else None

    def note_prediction(self, guess):
        """Keep your prediction from the start of the challenge with the record, so a later session still has it."""
        if isinstance(guess, str) and guess.strip() and guess.strip() != self.prediction:
            self.prediction = guess.strip()
            self._autosave()

    def summary(self, guess=""):
        """Your prediction, then the three records: your Lab 1 model, the reference and your best design."""
        self.note_prediction(guess)
        print("Your prediction: " + (self.prediction or "(none recorded)"))
        rows = [("your Lab 1 model", next((r for r in self.runs if r["kind"] == "my lab"), None)),
                ("the reference", self._reference()), ("your best design", self.best())]
        print(f"\n{'':20}{'no.':>5}{'story 11':>10}{'story 12':>10}{'merges':>8}{'counts':>9}")
        for label, r in rows:
            if r is None:
                print(f"{label:20}{'':>5}{'not recorded':>10}")
            else:
                flag = "  over the limits" if not r.get("eligible", True) else ""
                print(f"{label:20}{r.get('id', ''):>5}{r['valid_bpc']:>10.4f}{r['bpc']:>10.4f}{r.get('merges', 0):>8,}"
                      f"{r['retained']:>9,}{flag}")
        lab, best = rows[0][1], rows[2][1]
        if lab is not None and best is not None:
            d = best["valid_bpc"] - lab["valid_bpc"]
            print(f"\nYour best design is {abs(d):.4f} bits per character {'better' if d < 0 else 'worse'} than your Lab 1 "
                  f"model on story 11, with {best['merges']:,} merges and {best['retained']:,} counts against "
                  f"{lab['merges']:,} and {lab['retained']:,}.")

    def compare(self, a, b):
        """Two recorded runs side by side, by number or name, and what changed from the first to the second."""
        ra, rb = self._find(a), self._find(b)
        rows = (("story 11 (choose)", "valid_bpc", ".4f"), ("story 12 (check)", "bpc", ".4f"),
                ("vocabulary", "vocab_size", "d"), ("counts kept", "retained", ","))
        ta, tb = f"{ra['id']} {ra['name']}"[:24], f"{rb['id']} {rb['name']}"[:24]
        print(f"{'':20}{ta:>26}{tb:>26}{'change':>12}")
        for label, k, f in rows:
            d = rb[k] - ra[k]
            print(f"{label:20}{format(ra[k], f):>26}{format(rb[k], f):>26}{format(d, '+' + f):>12}")
        print(f"{'table orders':20}{str(ra['orders']):>26}{str(rb['orders']):>26}")

    def _doc(self):
        return dict(version=VERSION, release=RELEASE, prediction=self.prediction, runs=self.runs)

    def _autosave(self):
        if self.record:
            with open(self.record, "w") as f:
                json.dump(self._doc(), f)

    def save(self, path=None):
        """Write the record to a file (by default the one saved after every run). Download it from the Files panel to
        keep it after the session ends."""
        path = path or self.record or "language_model_history.json"
        with open(path, "w") as f:
            json.dump(self._doc(), f)
        print(f"saved {len(self.runs)} runs to {path}. Download it from the Files panel to keep it after the session ends.")

    def load(self, path=None):
        """Add the runs of a saved record to this one, with their numbers. A run already here is not added twice; a
        saved "my lab" run is kept, so your Lab 1 model stays on the record when Part II has not run this session."""
        path = path or self.record or "language_model_history.json"
        with open(path) as f:
            doc = json.load(f)
        runs = doc.get("runs") if isinstance(doc, dict) else None
        if not isinstance(runs, list) or doc.get("version") != VERSION:
            raise ValueError(f"{path} is not a saved record of this challenge ({VERSION}).")
        added = 0
        for r in runs:
            if any(_same(x, r) for x in self.runs):
                continue
            r = dict(r)
            if r.get("kind", "mine") != "mine":
                self.runs = [x for x in self.runs if not (x["kind"] == r["kind"] and x["name"] == r["name"])]
            if not r.get("id") or any(x.get("id") == r["id"] for x in self.runs):
                r["id"] = self._new_id()
            self.runs.append(r)
            added += 1
        if not self.prediction and isinstance(doc.get("prediction"), str):
            self.prediction = doc["prediction"]
        self._autosave()
        print(f"loaded {added} runs from {path}; the record holds {len(self.runs)}")

    # -------------------------------------------------- submission

    def submit(self, run, display_name, method_name, description, path="language_model_submission.json"):
        """Check a recorded run's design, show what will be sent, score it once more and write the file to upload.

        run is a recorded run's number ("03") or name, or a design."""
        if isinstance(run, str):
            entry = self._find(run)
            if not entry.get("eligible", True):
                raise ValueError(f"Run {entry['id']}, {entry['name']}, is over the challenge's limits "
                                 f"({'; '.join(entry['broken'])}), so it cannot be submitted. Submit one of your own runs.")
            design = entry["design"]
        else:
            entry, design = None, run
        self.check_design(design)
        for field, value in (("display_name", display_name), ("method_name", method_name), ("description", description)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Fill in {field}.")
        if len(display_name) > 40 or len(method_name) > 80 or len(description) > 2000:
            raise ValueError("Keep the display name under 40 characters, the method name under 80 and the description under 2,000.")
        r = self.evaluate(design, quiet=True)
        payload = self.compact(design)
        print(f"Selected: run {entry['id']}, {entry['name']}" if entry else "Selected: the design given")
        print(f"  tables of order {', '.join(map(str, r['orders']))}; vocabulary {r['vocab_size']}; "
              f"{sum(r['retained']):,} counts kept; {r['valid_bpc']:.4f} bits per character on story 11; within the limits")
        for other in self.runs:
            if other["kind"] in ("reference", "worked example") and payload == other["design"]:
                print(f"Note: this is {other['name']}, unchanged. The leaderboard lists it as a reference row.")
                break
        record = dict(challenge="language-model", version=VERSION, display_name=display_name.strip(),
                      method_name=method_name.strip(), description=description.strip(), payload=payload,
                      development=dict(bpc=r["bpc"], valid_bpc=r["valid_bpc"], vocab_size=r["vocab_size"],
                                       retained=sum(r["retained"])))
        with open(path, "w") as f:
            json.dump(record, f)
        size = os.path.getsize(path)
        size = f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} kB"
        print(f"Wrote {path} ({size}), method {method_name!r} by {display_name!r}.")
        print("The leaderboard rebuilds your model from this file and scores it on stories you have not seen.")
        return path


def show(r, label="score"):
    print(f"{label}: {r['valid_bpc']:.4f} bits per character on story 11, where you choose "
          f"(story 12, where you check: {r['bpc']:.4f})")
    tabs = ", ".join(f"order {n}: {k:,} kept, lambda {lam:g}" for n, k, lam in zip(r["orders"], r["retained"], r["lams"]))
    print(f"  vocabulary {r['vocab_size']}; {sum(r['retained']):,} of {MAX_COUNTS:,} counts kept ({tabs})")
    empty = ", ".join(f"order {n}: {e:.0%}" for n, e in zip(r["orders"], r["empty_history"]) if n > 1)
    print(f"  tokens per character {r['tokens_per_char']:.3f}, bits per token {r['bits_per_token']:.3f}"
          + (f"; story-12 tokens whose history the table has never kept: {empty}" if empty else ""))
