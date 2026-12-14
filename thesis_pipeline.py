"""
thesis_pipeline.py  --  tweet -> LOC/EVE spans -> coordinates -> impact radius + road network -> map

Built on top of code_tweetner7_roberta_tuned.ipynb (v3.1). v6: SentenceEncoder for the semantic
parts (Eq.2 context, r_sem, impact mode), non-spatial anchors + abstain, Wilson-bound thresholds. The decoding logic (15-label training,
Viterbi over the FULL label space, map-to-LOC/EVE at decode time, O-bias on the kept columns)
is reproduced exactly so the pipeline gives the same spans the notebook evaluated.

    Stage 1  Pipeline.extract_entities()  -> OUTPUT 1  entities   one row per predicted LOC/EVE span
    Stage 2  Pipeline.geoparse()          -> OUTPUT 2  locations  one row per UNIQUE resolved place
    Stage 3  Pipeline.derive_impacts()    -> OUTPUT 3  impacts    one row per (tweet, event, location)
                                                       roads      affected roads per record
                                                       edges      affected OSM edges (ST-GNN feature)
    Stage 4  build_map()                  -> OUTPUT 4  folium map (HTML)

Every backend is swappable so each stage can be evaluated in isolation:
    tagger   : NERTagger (fine-tuned model) | GoldTagger (oracle spans -> isolates stage-2/3 error)
    encoder  : TweetEncoder (fine-tuned encoder) | HashingEncoder (offline tests ONLY)
    geocoder : NominatimGeocoder | PhotonGeocoder (local, for real-time) | StubGeocoder (offline)
    roads    : OSMnxRoads | StubRoads (offline, synthetic grid)
"""
from __future__ import annotations

import html
import itertools
import json
import math
import re
import sqlite3
import time
import unicodedata
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

R_EARTH = 6371008.8
LOC, EVE = "LOC", "EVE"
_SHORT = {"location": LOC, "event": EVE}
KEEP_TAGS = ("B-event", "I-event", "B-location", "I-location")
BIN_EDGES = (158.0, 500.0, 2000.0, 10000.0)                     # metres, from notebook CFG
BIN_NAMES = ("R0_point", "R1_block", "R2_neighbourhood", "R3_district", "R4_regional")


# =============================================================================================
# 0 · configuration
# =============================================================================================
@dataclass
class PipelineConfig:
    # --- stage 2: geoparsing, Eq.(2) ---
    n_candidates: int = 5
    w_imp: float = 0.25
    w_str: float = 0.30
    w_ctx: float = 0.30
    w_coh: float = 0.15
    geo_temp: float = 0.10          # softmax temperature for geo_conf. Scores live in ~[0,1]; at
                                    # T=1 the top-1/top-2 margin is ~0.02 for every tweet (useless).
                                    # Tune on Tier-B gold coordinates (calibration curve).
    coh_scale_m: float = 50_000.0   # distance decay of spatial coherence
    local_amb_max_m: float = 20_000.0  # candidates closer than this = LOCAL ambiguity (inflates r_unc);
                                    # farther ones = WHICH-PLACE ambiguity (lowers confidence only)
    max_joint: int = 1000           # exhaustive joint assignment up to this many combinations, ICM above
    # --- stage 3: radius, Eq.(3) ---
    alpha: float = 0.5
    tau: float = 8.0
    knn_k: int = 5
    r_min: float = 50.0
    r_max: float = 200_000.0
    fusion: str = "paper"           # "paper" = Eq.(3) | "container" = ablation (see fuse_radius)
    pairing: str = "cross"          # "cross" = paper (all EVE x LOC) | "nearest" = ablation
    require_event: bool = True
    # --- v6: semantic matching of event spans to anchors ---
    anchor_center: bool = True      # mean-centre anchor embeddings. Needed for the anisotropic NER encoder
                                    # (v5); set False with SentenceEncoder (v6)
    min_event_sim: float = 0.0      # abstain: nearest-anchor cosine below this -> impact_mode "unmatched".
                                    # Pick it from the §14b probe, not by hand
    drop_non_spatial: bool = True   # drop records whose voted mode is "none" (no road footprint) or
                                    # "unmatched"; False = v5 behaviour (ablation row)
    # --- stage 3: road network ---
    roads_enabled: bool = True
    road_radius_max_m: float = 10_000.0   # above R3 the road list is meaningless (a whole city)
    road_query_max_m: float = 3_000.0     # Overpass/OSMnx query cap; larger radii are flagged truncated
    min_place_rank_for_roads: int = 16    # Nominatim rank: 4 country, 8 state, 12-16 city, 26 street
    min_edge_weight: float = 0.05
    use_road_class_weight: bool = True
    name_match_threshold: float = 85.0    # rapidfuzz token_set_ratio for "is this edge the named road"


def _pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# =============================================================================================
# 1 · text normalisation (identical to notebook §2b) and raw-tweet tokenisation
# =============================================================================================
HANDLE_RE = re.compile(r"^\{@(.+?)@\}$")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _segment_hashtag(body):
    if "_" in body:
        return " ".join(p for p in body.split("_") if p)
    return CAMEL_RE.sub(" ", body)


def normalize_token(tok, variant="v2"):
    """One token in, one token out (notebook §2b)."""
    if variant == "v0":
        return tok
    t = unicodedata.normalize("NFKC", tok)
    if t == "{{USERNAME}}":
        return "@user"
    if t == "{{URL}}":
        return "http"
    m = HANDLE_RE.match(t)
    if m:
        name = m.group(1).strip()
        return "@user" if variant == "v1" else "@" + name
    if variant == "v3" and t.startswith("#") and len(t) > 2:
        seg = _segment_hashtag(t[1:])
        if seg != t[1:]:
            return "# " + seg
    return t


_TOK_RE = re.compile(r"https?://\S+|www\.\S+|[@#]\w+|(?i:jl|jln|jend|st|ave|rd|no|dr)\.(?=\s)|"
                     r"\w+(?:[-'’.]\w+)*|[^\w\s]", re.UNICODE)


def tokenize_tweet(text):
    """TweetNER7-style tokenisation for NEW raw tweets (punctuation split, URLs -> {{URL}}).
    Keeps abbreviations like 'Jl.' as one token so the span text survives."""
    toks = []
    for t in _TOK_RE.findall(text):
        if t.startswith(("http://", "https://", "www.")):
            toks.append("{{URL}}")
        else:
            toks.append(t)
    return toks


_ABBR = [(r"\bjl\.?(?=\s|$)\s*", "Jalan "), (r"\bjln\.?(?=\s|$)\s*", "Jalan "),
         (r"\bjend\.?(?=\s|$)\s*", "Jenderal ")]


def norm_query(q):
    """Gazetteer query normalisation: masks, '#', CamelCase, Indonesian road abbreviations."""
    q = unicodedata.normalize("NFKC", str(q)).strip()
    q = re.sub(r"\{\{?@?|@?\}\}?", " ", q)
    q = re.sub(r"^[#@]\s*", "", q)
    q = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", q)
    for pat, rep in _ABBR:
        q = re.sub(pat, rep, q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip(" .,:;!?\"'")


def road_key(name):
    """Comparable key for road names: 'Jl. Jend. Gatot Subroto' ~ 'Jalan Gatot Subroto'."""
    k = norm_query(name).lower()
    k = re.sub(r"\b(jalan|jenderal|raya|road|rd|street|st|avenue|ave|highway|tol)\b", " ", k)
    k = re.sub(r"\(.*?\)|[^\w\s]", " ", k)
    return re.sub(r"\s+", " ", k).strip()


def _fuzz(a, b):
    try:
        from rapidfuzz import fuzz
        return float(fuzz.token_set_ratio(a, b))
    except ImportError:                                     # pragma: no cover
        from difflib import SequenceMatcher
        return 100.0 * SequenceMatcher(None, a, b).ratio()


def str_sim(a, b):
    return _fuzz(a.lower(), b.lower()) / 100.0


# =============================================================================================
# 2 · constrained decoding (notebook §4, numpy only)
# =============================================================================================
def build_transition_mask(tag_names):
    """M[i, j] = 0 if tag j may follow tag i, else -inf. Row n = sentence start."""
    n = len(tag_names)
    M = np.zeros((n + 1, n), dtype=float)
    for i in range(n + 1):
        prev = tag_names[i] if i < n else "START"
        for j, cur in enumerate(tag_names):
            if cur.startswith("I-") and prev not in (f"B-{cur[2:]}", f"I-{cur[2:]}"):
                M[i, j] = -np.inf
    return M


def viterbi(logprobs, trans):
    """O(T * K^2). K=15 for the full TweetNER7 space."""
    T, n = logprobs.shape
    if T == 0:
        return []
    dp = logprobs[0] + trans[n]
    bp = np.zeros((T, n), dtype=int)
    for t in range(1, T):
        sc = dp[:, None] + trans[:n] + logprobs[t][None, :]
        bp[t] = np.argmax(sc, axis=0)
        dp = np.max(sc, axis=0)
    path = [int(np.argmax(dp))]
    for t in range(T - 1, 0, -1):
        path.append(int(bp[t, path[-1]]))
    return path[::-1]


def bio_spans(tag_seq):
    """BIO -> [(type, start, end)]. A stray I- opens a new span (seqeval strict)."""
    spans, cur = [], None
    for i, t in enumerate(tag_seq):
        if t.startswith("B-"):
            if cur:
                spans.append(tuple(cur))
            cur = [t[2:], i, i + 1]
        elif t.startswith("I-"):
            typ = t[2:]
            if cur and cur[0] == typ:
                cur[2] = i + 1
            else:
                if cur:
                    spans.append(tuple(cur))
                cur = [typ, i, i + 1]
        else:
            if cur:
                spans.append(tuple(cur))
            cur = None
    if cur:
        spans.append(tuple(cur))
    return spans


class LabelSpace:
    def __init__(self, label_names):
        self.names = list(label_names)
        self.trans = build_transition_mask(self.names)
        self.keep_cols = [i for i, t in enumerate(self.names) if t in KEEP_TAGS]
        self.o_id = self.names.index("O")


def decode_word_probs(P, space, o_bias=0.0, use_viterbi=True):
    """[n_words, n_labels] -> list of {type, start, end, conf} for LOC/EVE only.
    Decoding happens in the FULL label space; person/org/... spans are produced and dropped,
    never silently folded into O (the v3 argmax-collapse fix)."""
    if len(P) == 0:
        return []
    lp = np.log(np.clip(P, 1e-12, None))
    if o_bias:
        lp = lp.copy()
        lp[:, space.keep_cols] -= o_bias
    path = viterbi(lp, space.trans) if use_viterbi else [int(x) for x in lp.argmax(1)]
    tags = [space.names[j] for j in path]
    out = []
    for typ, s, e in bio_spans(tags):
        if typ in _SHORT:
            conf = float(np.mean([P[i, path[i]] for i in range(s, e)]))
            out.append({"type": _SHORT[typ], "start": s, "end": e, "conf": conf})
    return out


# =============================================================================================
# 3 · taggers
# =============================================================================================
class NERTagger:
    """Wraps the fine-tuned token classifier. Build it from the training notebook's `ner`
    with NERTagger.from_trained(ner, o_bias=CFG.o_bias) and .save() it; load it here."""

    def __init__(self, model, tokenizer, label_names, max_len=96, o_bias=0.0, use_viterbi=True,
                 preprocess="v2", device=None, batch_size=32, pad_multiple=16,
                 type_thresholds=None, source_model=None):
        self.model, self.tokenizer = model, tokenizer
        self.space = LabelSpace(label_names)
        self.max_len, self.o_bias, self.use_viterbi = max_len, float(o_bias), use_viterbi
        self.preprocess, self.batch_size, self.pad_multiple = preprocess, batch_size, pad_multiple
        self.type_thresholds = dict(type_thresholds or {})
        self.source_model = source_model
        self.device = device or _pick_device()
        self.model.to(self.device).eval()

    # ---- persistence ----
    @classmethod
    def from_trained(cls, ner, o_bias=0.0, use_viterbi=True, preprocess="v2", **kw):
        return cls(ner.model, ner.tokenizer, list(ner.label_names), max_len=ner.max_len,
                   o_bias=o_bias, use_viterbi=use_viterbi, preprocess=preprocess,
                   source_model=ner.model_name, **kw)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "pipeline_ner.json").write_text(json.dumps({
            "label_names": self.space.names, "max_len": self.max_len, "o_bias": self.o_bias,
            "use_viterbi": self.use_viterbi, "preprocess": self.preprocess,
            "type_thresholds": self.type_thresholds, "source_model": self.source_model,
        }, indent=2))
        return path

    @classmethod
    def load(cls, path, device=None, **overrides):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        path = Path(path)
        meta = json.loads((path / "pipeline_ner.json").read_text())
        meta.update(overrides)
        model = AutoModelForTokenClassification.from_pretrained(path)
        tok = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
        return cls(model, tok, meta["label_names"], max_len=meta["max_len"],
                   o_bias=meta["o_bias"], use_viterbi=meta["use_viterbi"],
                   preprocess=meta["preprocess"], device=device,
                   type_thresholds=meta.get("type_thresholds"), source_model=meta.get("source_model"))

    # ---- inference ----
    def _encode(self, words):
        tok = self.tokenizer
        if tok.is_fast:
            e = tok(words, is_split_into_words=True, truncation=True, max_length=self.max_len)
            return e["input_ids"], e.word_ids()
        pieces, wids = [tok.cls_token], [None]           # slow tokenisers (BERTweet)
        for wi, w in enumerate(words):
            p = tok.tokenize(w) or [tok.unk_token]
            pieces += p
            wids += [wi] * len(p)
        pieces.append(tok.sep_token)
        wids.append(None)
        if len(pieces) > self.max_len:
            pieces = pieces[:self.max_len - 1] + [tok.sep_token]
            wids = wids[:self.max_len - 1] + [None]
        return tok.convert_tokens_to_ids(pieces), wids

    def predict_probs(self, token_lists):
        import torch
        n_lab = len(self.space.names)
        oh = np.zeros(n_lab)
        oh[self.space.o_id] = 1.0
        enc = [self._encode([normalize_token(t, self.preprocess) for t in toks]) for toks in token_lists]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
        out = [None] * len(enc)
        pad = self.tokenizer.pad_token_id
        with torch.no_grad():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                L = max(len(enc[i][0]) for i in idx)
                L = int(math.ceil(L / self.pad_multiple) * self.pad_multiple)   # few MPS shapes
                ids = torch.full((len(idx), L), pad, dtype=torch.long)
                att = torch.zeros((len(idx), L), dtype=torch.long)
                for b, i in enumerate(idx):
                    n = len(enc[i][0])
                    ids[b, :n] = torch.tensor(enc[i][0])
                    att[b, :n] = 1
                logits = self.model(input_ids=ids.to(self.device),
                                    attention_mask=att.to(self.device)).logits.float()
                probs = torch.softmax(logits, -1).cpu().numpy()
                for b, i in enumerate(idx):
                    rows = {}
                    for pos, w in enumerate(enc[i][1]):
                        if w is not None and w not in rows:          # first sub-word
                            rows[w] = probs[b, pos]
                    nw = len(token_lists[i])
                    out[i] = np.stack([rows.get(w, oh) for w in range(nw)]) if nw else np.zeros((0, n_lab))
        return out

    def tag(self, token_lists):
        res = []
        for toks, P in zip(token_lists, self.predict_probs(token_lists)):
            spans = decode_word_probs(P, self.space, self.o_bias, self.use_viterbi)
            for sp in spans:
                sp["text"] = " ".join(toks[sp["start"]:sp["end"]])
            res.append([sp for sp in spans if sp["conf"] >= self.type_thresholds.get(sp["type"], 0.0)])
        return res

    def tag_frame(self, frame):
        return self.tag(frame.tokens.tolist())


class GoldTagger:
    """Oracle tagger: returns the gold spans. Running the pipeline with this and with NERTagger
    separates NER error from geoparsing/radius error (error-propagation analysis)."""

    def tag_frame(self, frame):
        out = []
        for toks, spans in zip(frame.tokens, frame.gold_spans):
            out.append([{**s, "conf": 1.0, "text": " ".join(toks[s["start"]:s["end"]])} for s in spans])
        return out


def wilson_lower(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d


def tune_type_thresholds(tagger, dev_frame, target_p=0.90, min_pred=20,
                         grid=np.round(np.arange(0.30, 0.996, 0.01), 3), criterion="wilson"):
    """Per-type span-confidence threshold reaching precision >= target on dev, with max recall.
    P>=0.90 is an OPERATING POINT; if it is unreachable this says so instead of returning
    the best attainable value silently.
    criterion="wilson" (v6): accept a threshold only if the 95% Wilson LOWER bound of precision reaches
    the target. The v5 point-estimate rule picked LOC thr=0.90 at dev P=0.907 that fell to 0.827 on test."""
    saved = tagger.type_thresholds
    tagger.type_thresholds = {}
    pred = tagger.tag_frame(dev_frame)
    tagger.type_thresholds = saved
    rows, chosen = [], {}
    for typ in (LOC, EVE):
        gold = {(i, s["start"], s["end"]) for i, ss in enumerate(dev_frame.gold_spans)
                for s in ss if s["type"] == typ}
        allp = [(i, s["start"], s["end"], s["conf"]) for i, ss in enumerate(pred)
                for s in ss if s["type"] == typ]
        best = None
        for thr in grid:
            keep = [(i, a, b) for i, a, b, c in allp if c >= thr]
            if len(keep) < min_pred:
                break
            tp = sum(k in gold for k in keep)
            P, R = tp / len(keep), tp / max(len(gold), 1)
            wl = wilson_lower(tp, len(keep))
            rows.append({"type": typ, "thr": float(thr), "P": P, "R": R, "n_pred": len(keep),
                         "P_wilson_lo": wl})
            if best is None and ((wl >= target_p) if criterion == "wilson" else (P >= target_p)):
                best = (float(thr), P, R)
        if best:
            chosen[typ] = best[0]
            print(f"{typ}: thr={best[0]:.2f}  P={best[1]:.3f}  R={best[2]:.3f}  (criterion={criterion})")
        else:
            print(f"{typ}: P>={target_p} UNREACHABLE ({criterion}) with >= {min_pred} predictions on dev - report this")
    return chosen, pd.DataFrame(rows)


# =============================================================================================
# 4 · encoders (context embeddings for Eq.(2) and the open-vocabulary r_sem)
# =============================================================================================
class TweetEncoder:
    """Mean-pooled hidden states of the fine-tuned encoder, L2-normalised, cached per string."""

    def __init__(self, model, tokenizer, device, max_len=96, batch_size=32):
        self.enc, self.tok, self.device = model.base_model, tokenizer, device
        self.max_len, self.batch_size, self.cache = max_len, batch_size, {}

    @classmethod
    def from_tagger(cls, tagger):
        return cls(tagger.model, tagger.tokenizer, tagger.device, tagger.max_len)

    def encode(self, texts):
        import torch
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        with torch.no_grad():
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                e = self.tok(chunk, truncation=True, max_length=self.max_len, padding=True,
                             pad_to_multiple_of=16, return_tensors="pt")
                h = self.enc(input_ids=e["input_ids"].to(self.device),
                             attention_mask=e["attention_mask"].to(self.device)).last_hidden_state
                h = h.float().cpu().numpy()
                m = e["attention_mask"].numpy()[..., None]
                v = (h * m).sum(1) / np.clip(m.sum(1), 1, None)
                v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
                for t, vec in zip(chunk, v):
                    self.cache[t] = vec
        return np.vstack([self.cache[t] for t in texts]) if texts else np.zeros((0, 768))


class HashingEncoder:
    """Character-trigram hashing. OFFLINE TESTS ONLY - never report numbers produced with it."""

    def __init__(self, dim=512):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim))
        for r, t in enumerate(texts):
            s = f"  {t.lower()}  "
            for i in range(len(s) - 2):
                out[r, zlib.crc32(s[i:i + 3].encode()) % self.dim] += 1.0
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class SentenceEncoder:
    """Off-the-shelf sentence-embedding model (sentence-transformers), L2-normalised, cached per string.
    Used for every SEMANTIC comparison in the pipeline: the context term of Eq.(2), r_sem / impact mode
    (kNN over anchor phrases) and event clustering (G3). The fine-tuned NER encoder is kept for tagging
    only: mean-pooled token-classifier states are not a similarity space (v5 mapped 'Hurricane Ida' to
    'power outage' and 'New Years Eve' to 'music festival'). Multilingual -> also covers Indonesian."""

    def __init__(self, name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2", device=None,
                 batch_size=64):
        from sentence_transformers import SentenceTransformer
        self.name, self.batch_size, self.cache = name, batch_size, {}
        self.model = SentenceTransformer(name, device=device or _pick_device())
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts):
        texts = list(texts)
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            V = self.model.encode(todo, batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)
            for t, v in zip(todo, V):
                self.cache[t] = v
        return np.vstack([self.cache[t] for t in texts]) if texts else np.zeros((0, self.dim))


# =============================================================================================
# 5 · geocoders (candidate retrieval). Cache key includes the backend: the notebook's cache
#     keyed only on the query, so stub results / misses from CFG.offline=True runs were
#     returned forever once you switched to Nominatim. Delete artifacts/geocache.sqlite.
# =============================================================================================
class GeoCache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, payload TEXT, ts REAL)")
        self.db.commit()

    def get(self, k):
        r = self.db.execute("SELECT payload FROM cache WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k, payload):
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (k, json.dumps(payload), time.time()))
        self.db.commit()


class BaseGeocoder:
    name = "base"

    def __init__(self, cache_path=None, n=5):
        self.cache = GeoCache(cache_path) if cache_path else None
        self._mem, self.n, self.n_network = {}, n, 0

    def candidates(self, query):
        q = norm_query(query)
        if not q:
            return []
        k = f"{self.name}|{q.lower()}"
        if k in self._mem:
            return self._mem[k]
        hit = self.cache.get(k) if self.cache else None
        if hit is None:
            try:
                hit = self._lookup(q)
            except Exception as e:                       # network error: do NOT cache a miss
                print(f"  geocode failed for {q!r}: {e}")
                return []
            self.n_network += 1
            if self.cache:
                self.cache.put(k, hit)
        self._mem[k] = hit[:self.n]
        return self._mem[k]

    def _lookup(self, q):
        raise NotImplementedError


class NominatimGeocoder(BaseGeocoder):
    """Public Nominatim: 1 req/s, fine for a few hundred UNIQUE strings, never for real time."""
    name = "nominatim"

    def __init__(self, user_agent, cache_path="./artifacts/geocache_v5.sqlite", n=5, delay=1.1,
                 viewbox=None, bounded=False, country_codes=None, domain="nominatim.openstreetmap.org"):
        super().__init__(cache_path, n)
        from geopy.geocoders import Nominatim
        if "CHANGE" in user_agent:
            raise ValueError("set a real contact in user_agent (Nominatim usage policy)")
        self.geo = Nominatim(user_agent=user_agent, timeout=15, domain=domain,
                             scheme="http" if domain.startswith(("localhost", "127.")) else "https")
        self.delay, self.kw = delay, dict(viewbox=viewbox, bounded=bounded, country_codes=country_codes)

    def _lookup(self, q):
        time.sleep(self.delay)
        locs = self.geo.geocode(q, exactly_one=False, limit=self.n, addressdetails=True,
                                namedetails=True, **{k: v for k, v in self.kw.items() if v}) or []
        out = []
        for L in locs:
            r = L.raw
            bb = r.get("boundingbox")
            out.append({"lat": float(r["lat"]), "lon": float(r["lon"]),
                        "bbox": [float(x) for x in bb] if bb else None,          # [S, N, W, E]
                        "importance": float(r.get("importance", 0.0) or 0.0),
                        "place_rank": int(r.get("place_rank", 30) or 30),
                        "class": r.get("class") or r.get("category"), "type": r.get("type"),
                        "name": (r.get("namedetails") or {}).get("name") or r.get("name")
                                or r.get("display_name", "").split(",")[0],
                        "display_name": r.get("display_name", ""),
                        "osm_type": r.get("osm_type"), "osm_id": r.get("osm_id")})
        return out


class PhotonGeocoder(BaseGeocoder):
    """Local Photon over a Geofabrik extract: no rate limit -> the real-time path (Bab 3 scale-up).
    Photon has no `importance`; a rank prior by result position is used instead."""
    name = "photon"
    _RANK = {"country": 4, "state": 8, "county": 12, "city": 16, "district": 18, "locality": 20,
             "street": 26, "house": 30, "other": 28}

    def __init__(self, url="http://localhost:2322", cache_path="./artifacts/geocache_v5.sqlite", n=5,
                 bias_latlon=None):
        super().__init__(cache_path, n)
        self.url, self.bias = url.rstrip("/"), bias_latlon

    def _lookup(self, q):
        import requests
        params = {"q": q, "limit": self.n}
        if self.bias:
            params.update(lat=self.bias[0], lon=self.bias[1])
        js = requests.get(f"{self.url}/api", params=params, timeout=10).json()
        out = []
        for i, f in enumerate(js.get("features", [])):
            p, (lon, lat) = f["properties"], f["geometry"]["coordinates"]
            ext = p.get("extent")                                       # [minlon, maxlat, maxlon, minlat]
            out.append({"lat": lat, "lon": lon,
                        "bbox": [ext[3], ext[1], ext[0], ext[2]] if ext else None,
                        "importance": 0.6 * (1 - i / max(self.n, 1)),
                        "place_rank": self._RANK.get(p.get("type", "other"), 28),
                        "class": p.get("osm_key"), "type": p.get("osm_value"),
                        "name": p.get("name", q),
                        "display_name": ", ".join(str(p[k]) for k in ("name", "street", "city", "state", "country")
                                                  if p.get(k)),
                        "osm_type": p.get("osm_type"), "osm_id": p.get("osm_id")})
        return out


def _bb(lat, lon, half_m_lat, half_m_lon=None):
    half_m_lon = half_m_lon or half_m_lat
    dl = half_m_lat / 111_320
    dn = half_m_lon / (111_320 * math.cos(math.radians(lat)))
    return [lat - dl, lat + dl, lon - dn, lon + dn]


STUB_GAZETTEER = {
    # key: list of candidates (lat, lon, half-extent-m (lat, lon), importance, rank, class, type, display)
    "jalan gatot subroto": [(-6.206605, 106.79685, (60, 1800), .42, 26, "highway", "trunk",
                             "Jalan Jenderal Gatot Subroto, Jakarta, Indonesia"),
                            (-6.9147, 107.6098, (40, 1500), .30, 26, "highway", "primary",
                             "Jalan Gatot Subroto, Bandung, Indonesia")],
    "slipi": [(-6.2009, 106.7980, (900, 900), .40, 20, "place", "suburb", "Slipi, Palmerah, Jakarta Barat")],
    "palmerah": [(-6.2075, 106.7972, (1500, 1500), .42, 18, "place", "district", "Palmerah, Jakarta Barat")],
    "gbk": [(-6.2185, 106.8022, (300, 330), .50, 28, "leisure", "stadium", "Gelora Bung Karno Stadium, Jakarta")],
    "gelora bung karno": [(-6.2185, 106.8022, (300, 330), .55, 28, "leisure", "stadium",
                           "Gelora Bung Karno Stadium, Jakarta")],
    "senayan": [(-6.2275, 106.8000, (1200, 1200), .45, 20, "place", "suburb", "Senayan, Jakarta Selatan")],
    "kemang": [(-6.2607, 106.8133, (1100, 1000), .45, 20, "place", "suburb", "Kemang, Jakarta Selatan")],
    "semanggi": [(-6.2196, 106.8140, (250, 250), .40, 26, "highway", "trunk", "Simpang Susun Semanggi, Jakarta")],
    "monas": [(-6.1754, 106.8272, (450, 450), .60, 25, "tourism", "attraction", "Monumen Nasional, Jakarta")],
    "bundaran hi": [(-6.1950, 106.8230, (150, 150), .45, 26, "highway", "roundabout", "Bundaran HI, Jakarta")],
    "jakarta": [(-6.2088, 106.8456, (15000, 14000), .85, 12, "place", "city", "Jakarta, Indonesia")],
    "paris": [(48.8566, 2.3522, (8000, 11000), .90, 12, "place", "city", "Paris, France"),
              (33.6609, -95.5555, (5000, 6000), .45, 16, "place", "town", "Paris, Texas, USA")],
    "texas": [(31.0, -100.0, (600000, 600000), .85, 8, "boundary", "administrative", "Texas, USA")],
    "london": [(51.5074, -0.1278, (23000, 29000), .90, 12, "place", "city", "London, United Kingdom")],
}


class StubGeocoder(BaseGeocoder):
    """Offline gazetteer for tests and the demo map. Coordinates are approximate."""
    name = "stub"

    def __init__(self, table=None, n=5):
        super().__init__(None, n)
        self.table = table or STUB_GAZETTEER

    def _lookup(self, q):
        key = q.lower()
        hits = []
        for k, cands in self.table.items():
            if k == key or (len(key) > 3 and (k in key or key in k)):
                hits += cands
        return [{"lat": la, "lon": lo, "bbox": _bb(la, lo, *ext), "importance": imp, "place_rank": rk,
                 "class": cl, "type": ty, "name": dn.split(",")[0], "display_name": dn,
                 "osm_type": "stub", "osm_id": zlib.crc32(dn.encode())}
                for la, lo, ext, imp, rk, cl, ty, dn in hits]


# =============================================================================================
# 6 · stage 2 algorithm: context-aware candidate ranking + joint assignment, Eq.(2)
# =============================================================================================
def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R_EARTH * math.asin(math.sqrt(min(1.0, a)))


def _contains(bb, lat, lon):
    return bb is not None and bb[0] <= lat <= bb[1] and bb[2] <= lon <= bb[3]


def coherence(c1, c2, scale_m):
    """1 if one place contains the other (street in its city: the 'bounded by a co-mentioned
    administrative entity' rule of Bab 3), else distance decay."""
    if _contains(c1.get("bbox"), c2["lat"], c2["lon"]) or _contains(c2.get("bbox"), c1["lat"], c1["lon"]):
        return 1.0
    return math.exp(-haversine(c1["lat"], c1["lon"], c2["lat"], c2["lon"]) / scale_m)


def resolve_tweet(tweet_text, loc_texts, geocoder, encoder, cfg: PipelineConfig):
    """Returns one dict (or None) per location mention.

    Objective (maximised jointly over one candidate per mention):
        J(c_1..c_m) = sum_i u_i(c_i) + w_coh/(m-1) * sum_{i<k} coh(c_i, c_k)
        u_i(c)      = w_imp*imp(c) + w_str*sim(span_i, name(c)) + w_ctx*[cos(e_tweet, e_c) - mean_c' cos]
    Exhaustive search when prod |C_i| <= max_joint, iterated conditional modes otherwise.
    The ctx cosine is CENTRED within the candidate set: mean-pooled transformer embeddings are
    anisotropic (all cosines ~0.8-0.95), so the raw value barely moves the ranking.
    """
    cand_sets = [geocoder.candidates(t) for t in loc_texts]
    live = [i for i, c in enumerate(cand_sets) if c]
    if not live:
        return [None] * len(loc_texts)
    ctx = encoder.encode([tweet_text])[0]
    unary = {}
    for i in live:
        cands = cand_sets[i]
        cos = encoder.encode([c["display_name"] for c in cands]) @ ctx
        cos = cos - cos.mean()
        q = norm_query(loc_texts[i])
        unary[i] = np.array([cfg.w_imp * c["importance"]
                             + cfg.w_str * str_sim(q, c.get("name") or c["display_name"].split(",")[0])
                             + cfg.w_ctx * float(cos[j]) for j, c in enumerate(cands)])
    m = len(live)
    lam = cfg.w_coh / (m - 1) if m > 1 else 0.0
    coh = {}
    for a, b in itertools.combinations(live, 2):
        coh[(a, b)] = np.array([[coherence(x, y, cfg.coh_scale_m) for y in cand_sets[b]] for x in cand_sets[a]])

    def J(sel):
        s = sum(unary[i][sel[i]] for i in live)
        return s + lam * sum(M[sel[a], sel[b]] for (a, b), M in coh.items())

    def conditional(i, sel):
        s = unary[i].copy()
        for (a, b), M in coh.items():
            if a == i:
                s += lam * M[:, sel[b]]
            elif b == i:
                s += lam * M[sel[a], :]
        return s

    sel = {i: int(np.argmax(unary[i])) for i in live}
    if m > 1:
        n_comb = int(np.prod([len(cand_sets[i]) for i in live]))
        if n_comb <= cfg.max_joint:
            best = -1e18
            for combo in itertools.product(*[range(len(cand_sets[i])) for i in live]):
                cand = dict(zip(live, combo))
                v = J(cand)
                if v > best:
                    best, sel = v, cand
        else:                                                           # ICM: coordinate ascent
            for _ in range(20):
                changed = False
                for i in live:
                    j = int(np.argmax(conditional(i, sel)))
                    if j != sel[i]:
                        sel[i], changed = j, True
                if not changed:
                    break
    out = [None] * len(loc_texts)
    for i in live:
        s = conditional(i, sel) if m > 1 else unary[i]
        p = np.exp((s - s.max()) / cfg.geo_temp)
        p /= p.sum()
        j = sel[i]
        others = np.delete(p, j)
        c = dict(cand_sets[i][j])
        d = np.array([haversine(c["lat"], c["lon"], o["lat"], o["lon"]) for o in cand_sets[i]])
        near = d <= cfg.local_amb_max_m
        pn = p * near
        c.update({
            "geo_conf": float(max(0.0, p[j] - (others.max() if len(others) else 0.0))),
            "n_candidates": len(cand_sets[i]),
            "cand_spread_m": float(d.mean()) if len(d) > 1 else 0.0,
            # posterior RMS displacement, conditional on the local mode. Mass on far candidates is
            # NOT turned into radius (a 120 km circle around a street helps no ST-GNN); it is
            # reported as far_mass and already lowers geo_conf.
            "amb_rms_m": float(math.sqrt(float((pn * d ** 2).sum() / max(pn.sum(), 1e-12)))),
            "far_mass": float(p[~near].sum()),
            "query": loc_texts[i]})
        out[i] = c
    return out


# =============================================================================================
# 7 · stage 3 algorithm: impact radius, Eq.(3), and impact geometry mode
# =============================================================================================
# (phrase, radius_m, mode). Radii from notebook §8 - cite a source per row in Bab 3.
# mode: area = everything within r | venue = a site and its access roads |
#       corridor = along a road (slow-down) | closure = along a road (blocked)
ANCHORS = [
    ("traffic accident", 300, "corridor"), ("car crash", 300, "corridor"),
    ("vehicle collision", 350, "corridor"), ("traffic jam", 2000, "corridor"),
    ("road closure", 1200, "closure"), ("roadworks", 600, "closure"),
    ("road construction", 800, "closure"), ("protest march", 1500, "closure"),
    ("marathon", 6000, "closure"), ("parade", 2500, "closure"),
    ("demonstration", 1200, "venue"), ("concert", 800, "venue"), ("music festival", 1500, "venue"),
    ("football match", 900, "venue"), ("sports tournament", 1200, "venue"), ("conference", 300, "venue"),
    ("product launch", 200, "venue"), ("award ceremony", 400, "venue"),
    ("riot", 2500, "area"), ("building fire", 400, "area"), ("explosion", 800, "area"),
    ("power outage", 5000, "area"), ("flood", 4000, "area"), ("landslide", 1500, "area"),
    ("wildfire", 12000, "area"), ("storm", 30000, "area"), ("earthquake", 40000, "area"),
    ("hurricane", 150000, "area"), ("election", 20000, "area"), ("military conflict", 50000, "area"),
    # v6: crowd celebrations ARE spatial (they block roads around the venue)
    ("new year's eve celebration", 2000, "venue"), ("street festival", 1500, "venue"),
    # v6: NON-SPATIAL prototypes. An event span voting for mode "none" has no footprint on the road network
    # (a greeting, a stream, a league, a vote). Radii are placeholders: "none" anchors are excluded from r_sem.
    ("holiday greeting", 1000, "none"), ("birthday wishes", 1000, "none"),
    ("online livestream", 1000, "none"), ("tv show episode", 1000, "none"),
    ("fan voting for an award", 1000, "none"), ("sports league season", 1000, "none"),
    ("online petition", 1000, "none"), ("video game release", 1000, "none"),
]


class RadiusModel:
    """Open-vocabulary r_sem and impact mode by similarity-weighted kNN over anchor phrases.
    v6: (i) mode is voted over ALL anchors, including non-spatial ones (mode "none"); r_sem is regressed
    over SPATIAL anchors only, so placeholder radii never leak into it; (ii) abstain when the nearest
    anchor is less similar than cfg.min_event_sim; (iii) mean-centring only for anisotropic encoders."""

    def __init__(self, encoder, cfg: PipelineConfig, anchors=ANCHORS, center=None):
        self.enc, self.cfg = encoder, cfg
        self.center = cfg.anchor_center if center is None else center
        self.names = [a[0] for a in anchors]
        self.logr = np.log10([a[1] for a in anchors])
        self.modes = [a[2] for a in anchors]
        self.spatial = np.array([m != "none" for m in self.modes])
        A = encoder.encode(self.names)
        self.mu = A.mean(0) if self.center else np.zeros(A.shape[1])
        self.A = self._norm(A)
        self.cache = {}

    def _norm(self, X):
        X = X - self.mu
        return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)

    def semantic(self, event_text):
        key = norm_query(event_text).lower()
        if key in self.cache:
            return self.cache[key]
        v = self._norm(self.enc.encode([key])[0])
        sim = self.A @ v
        k, tau = self.cfg.knn_k, self.cfg.tau
        order = np.argsort(-sim)
        idx = order[:k]                                            # mode vote: all anchors
        w = np.exp(tau * (sim[idx] - sim[idx].max()))
        w /= w.sum()
        votes = Counter()
        for i, wi in zip(idx, w):
            votes[self.modes[i]] += wi
        mode, mshare = votes.most_common(1)[0]
        sp = [i for i in order if self.spatial[i]][:k]             # r_sem: spatial anchors only
        ws = np.exp(tau * (sim[sp] - sim[sp].max()))
        ws /= ws.sum()
        matched = bool(sim[idx[0]] >= self.cfg.min_event_sim)
        res = {"r_sem_m": float(10 ** np.dot(ws, self.logr[sp])),
               "event_type": self.names[idx[0]], "event_type_sim": float(sim[idx[0]]),
               "impact_mode": mode if matched else "unmatched", "mode_conf": float(mshare),
               "nearest_anchors": ", ".join(f"{self.names[i]} ({sim[i]:.2f})" for i in idx[:3])}
        self.cache[key] = res
        return res


def r_geom_from_bbox(bbox):
    if not bbox:
        return None
    s, n, w, e = bbox
    lat_m = abs(n - s) * math.pi / 180 * R_EARTH
    lon_m = abs(e - w) * math.pi / 180 * R_EARTH * math.cos(math.radians((n + s) / 2))
    return math.sqrt(max(lat_m, 1.0) * max(lon_m, 1.0) / math.pi)


def r_unc(place_rank, amb_rms_m, ner_conf_loc):
    """Localisation uncertainty: posterior RMS displacement between candidates, a precision floor by
    gazetteer rank, and a penalty for a shaky location span. Combined in quadrature."""
    rank = int(place_rank or 30)
    floor = 20000 if rank < 10 else 5000 if rank < 16 else 1500 if rank < 22 else 400 if rank < 27 else 100
    ner_pen = (1.0 - float(ner_conf_loc)) * 500.0
    return math.sqrt(amb_rms_m ** 2 + floor ** 2 + ner_pen ** 2)


def fuse_radius(rg, rs, ru, cfg: PipelineConfig, mode=None):
    """paper (Eq.3): r = sqrt( (10^(a log rg + (1-a) log rs))^2 + r_unc^2 ), clipped.
    container (ablation): when the place is bigger than the event (accident 'in Jakarta'), the
    place extent is localisation uncertainty, not event extent: a point uniform in a disc of
    radius R has RMS displacement R/sqrt(2). Eq.(3) counts the city's size twice (in r_geom
    and in the rank floor of r_unc); this variant counts it once."""
    if cfg.fusion == "container" and rs:
        if rg and rg > rs and mode != "venue":
            core, ru = rs, math.sqrt((ru or 0) ** 2 + rg ** 2 / 2)
        else:
            core = max(rs, rg or 0) if mode == "venue" else rs
    else:
        parts, wts = [], []
        if rg and rg > 0:
            parts.append(math.log10(rg)); wts.append(cfg.alpha)
        if rs and rs > 0:
            parts.append(math.log10(rs)); wts.append(1 - cfg.alpha)
        if not parts:
            return None
        core = 10 ** float(np.dot(np.array(wts) / sum(wts), parts))
    return float(min(max(math.sqrt(core ** 2 + (ru or 0.0) ** 2), cfg.r_min), cfg.r_max))


def radius_class(r):
    return int(np.searchsorted(np.array(BIN_EDGES), r, side="right"))


# =============================================================================================
# 8 · stage 3: road network association
# =============================================================================================
_EDGE_COLS = ["u", "v", "key", "osmid", "name", "highway", "length", "geometry"]


def _flat(x):
    if isinstance(x, (list, tuple, set)):
        x = [str(i) for i in x if i is not None and str(i) != "nan"]
        return " / ".join(x) if x else None
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)


class OSMnxRoads:
    """Drivable OSM edges around a point. One query per unique location (cached on disk by OSMnx
    and in memory here), never one per tweet."""

    def __init__(self, network_type="drive", cache_folder="./artifacts/osmnx_cache"):
        import osmnx as ox
        ox.settings.use_cache = True
        ox.settings.cache_folder = cache_folder
        ox.settings.requests_timeout = 60
        self.ox, self.network_type, self._mem, self.n_queries = ox, network_type, {}, 0

    def edges_around(self, lat, lon, dist_m):
        import geopandas as gpd
        k = (round(lat, 4), round(lon, 4), int(math.ceil(dist_m / 250) * 250))
        if k in self._mem:
            return self._mem[k]
        try:
            G = self.ox.graph_from_point((lat, lon), dist=k[2], network_type=self.network_type,
                                         simplify=True, truncate_by_edge=True)
            e = self.ox.graph_to_gdfs(G, nodes=False, fill_edge_geometry=True).reset_index()
            self.n_queries += 1
        except Exception as ex:                       # no roads / Overpass error
            print(f"  road query failed at {lat:.5f},{lon:.5f}: {type(ex).__name__}")
            e = gpd.GeoDataFrame(columns=_EDGE_COLS, geometry="geometry", crs="EPSG:4326")
        for c in _EDGE_COLS:
            if c not in e.columns:
                e[c] = None
        e = e[_EDGE_COLS].copy()
        e["name"] = e["name"].map(lambda x: _flat(x) if isinstance(x, (list, tuple)) else _flat(x))
        e["highway"] = e["highway"].map(lambda x: x[0] if isinstance(x, (list, tuple)) else x)
        e["osmid"] = e["osmid"].map(lambda x: x[0] if isinstance(x, (list, tuple)) else x)
        self._mem[k] = e
        return e


class StubRoads:
    """Synthetic road grid for OFFLINE tests: named lines on a lat/lon grid, crossings share nodes.
    Geometry is NOT real - only the algorithm is being exercised."""

    def __init__(self, origin=(-6.206605, 106.79685), half_m=3000, spacing_m=300, named=None):
        import geopandas as gpd
        from shapely.geometry import LineString
        named = named or {
            ("h", 0): ("Jalan Gatot Subroto", "trunk"), ("h", 2): ("Jalan Palmerah Barat", "secondary"),
            ("h", -3): ("Jalan Asia Afrika", "secondary"), ("h", 5): ("Jalan K.S. Tubun", "primary"),
            ("v", 0): ("Jalan Tentara Pelajar", "primary"), ("v", -5): ("Jalan S. Parman", "trunk"),
            ("v", 3): ("Jalan Pejompongan Raya", "tertiary"), ("v", 6): ("Jalan Jenderal Sudirman", "trunk"),
        }
        la0, lo0 = origin
        dlat, dlon = spacing_m / 111_320, spacing_m / (111_320 * math.cos(math.radians(la0)))
        n = int(half_m // spacing_m)
        lats = [la0 + i * dlat for i in range(-n, n + 1)]
        lons = [lo0 + j * dlon for j in range(-n, n + 1)]
        rows, nid = [], {}

        def node(la, lo):
            return nid.setdefault((round(la, 7), round(lo, 7)), len(nid))
        for i, la in zip(range(-n, n + 1), lats):
            nm, hw = named.get(("h", i), (None, "residential"))
            for a, b in zip(lons[:-1], lons[1:]):
                rows.append((node(la, a), node(la, b), 0, f"h{i}", nm, hw, spacing_m, LineString([(a, la), (b, la)])))
        for j, lo in zip(range(-n, n + 1), lons):
            nm, hw = named.get(("v", j), (None, "residential"))
            for a, b in zip(lats[:-1], lats[1:]):
                rows.append((node(a, lo), node(b, lo), 0, f"v{j}", nm, hw, spacing_m, LineString([(lo, a), (lo, b)])))
        self.all = gpd.GeoDataFrame(rows, columns=_EDGE_COLS, geometry="geometry", crs="EPSG:4326")
        self.n_queries = 0

    def edges_around(self, lat, lon, dist_m):
        from shapely.geometry import box
        self.n_queries += 1
        dl = dist_m / 111_320
        dn = dist_m / (111_320 * math.cos(math.radians(lat)))
        return self.all[self.all.intersects(box(lon - dn, lat - dl, lon + dn, lat + dl))].copy()


ROAD_CLASS_W = {"motorway": 1.0, "trunk": 1.0, "primary": 0.9, "secondary": 0.8, "tertiary": 0.65,
                "unclassified": 0.5, "residential": 0.4, "living_street": 0.3, "service": 0.2}
_ROAD_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"]
_ROLE_ORDER = ["closed_likely", "on_route", "crossing", "inside", "nearby", "influence"]


def road_class_w(hw):
    hw = str(hw or "")
    w = ROAD_CLASS_W.get(hw.replace("_link", ""), 0.3)
    return w * 0.9 if hw.endswith("_link") else w


def impact_level(w):
    return "high" if w >= 0.7 else "medium" if w >= 0.4 else "low" if w >= 0.15 else "minimal"


_ROADLIKE = re.compile(r"^(jalan|jl|jln|tol|road|street|avenue|highway|flyover|simpang|bundaran)\b|"
                       r"\b(road|street|st|avenue|ave|highway|hwy|tol|flyover|interchange)$", re.I)


def project_edges(edges, lat, lon):
    """-> (projected edges with distance d [m] to the location point, projected point)."""
    import geopandas as gpd
    from shapely.geometry import Point
    crs = edges.estimate_utm_crs()
    E = edges.to_crs(crs)
    c = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(crs).iloc[0]
    E["d"] = E.distance(c).values
    return E, c


def road_impact(E, r, mode, loc_rec, cfg: PipelineConfig):
    """Per-edge impact weight for one event record.

    area/venue : w = exp(-d^2 / 2 sigma^2), sigma = r/2, truncated at 2r (same kernel as X_ext)
    corridor/closure : the event follows a road. Route = edges of the named road (if the LOC is a
        road) or of the highest-class road the point snaps to. Route edges decay with sigma = r
        (an incident queue spreads ALONG the road); edges sharing a node with the route are
        crossings (x0.6); the rest of the disc is x0.3.
    All modes multiply by a road-class weight (arterials carry the traffic the ST-GNN predicts).
    """
    E = E[E.d <= 2 * r].copy()
    if E.empty:
        return E.assign(weight=[], role=[])
    sig = r / 2.0
    prox = np.exp(-(E.d.values ** 2) / (2 * sig ** 2))
    cls = E.highway.map(road_class_w).values if cfg.use_road_class_weight else np.ones(len(E))
    role = np.where(E.d.values <= r, "inside", "influence").astype(object)
    w = prox * cls
    if mode in ("corridor", "closure"):
        loc_name = loc_rec.get("name") or ""
        is_road = (loc_rec.get("class") == "highway") or bool(_ROADLIKE.search(loc_rec.get("query", "")))
        keys = E.name.fillna("").map(road_key)
        route = np.zeros(len(E), bool)
        if is_road:
            targets = {road_key(loc_name), road_key(loc_rec.get("query", ""))} - {""}
            route = keys.map(lambda k: bool(k) and max(_fuzz(k, t) for t in targets) >= cfg.name_match_threshold
                             ).values if targets else route
        if not route.any():                                     # snap to the dominant nearby road
            near = E[E.d <= max(150.0, 0.25 * r)]
            if len(near):
                rk = near.highway.map(lambda h: _ROAD_RANK.index(h.replace("_link", ""))
                                      if str(h).replace("_link", "") in _ROAD_RANK else 99)
                top = near[rk == rk.min()]
                nm = top.sort_values("d").name.iloc[0]
                route = (E.name == nm).values if nm else E.index.isin(top.index)
        if route.any():
            nodes = set(E.u[route]) | set(E.v[route])
            cross = (~route) & (E.u.isin(nodes) | E.v.isin(nodes)).values & (E.d.values <= r)
            along = np.exp(-(E.d.values ** 2) / (2 * r ** 2))
            w = np.where(route, along * np.maximum(cls, 0.8),
                         np.where(cross, 0.6 * prox * cls, 0.3 * prox * cls))
            role = np.where(route, "closed_likely" if mode == "closure" else "on_route",
                            np.where(cross, "crossing", np.where(E.d.values <= r, "nearby", "influence")))
    E["weight"], E["role"] = w, role
    return E[E.weight >= cfg.min_edge_weight]


def summarise_roads(Ew):
    if Ew.empty:
        return pd.DataFrame(columns=["road", "highway", "role", "impact_level", "max_w",
                                     "length_m", "min_dist_m", "n_edges"])
    g = Ew.assign(road=Ew.name.fillna("(unnamed " + Ew.highway.astype(str) + ")"),
                  length_m=Ew.geometry.length)
    rows = []
    for road, d in g.groupby("road"):
        role = min(d.role, key=lambda x: _ROLE_ORDER.index(x))
        rows.append({"road": road, "highway": d.highway.mode().iloc[0], "role": role,
                     "impact_level": impact_level(d.weight.max()), "max_w": float(d.weight.max()),
                     "length_m": float(d.length_m.sum()), "min_dist_m": float(d.d.min()), "n_edges": len(d)})
    return pd.DataFrame(rows).sort_values(["max_w", "length_m"], ascending=False)


# =============================================================================================
# 9 · orchestration
# =============================================================================================
def load_tweetner7(data_dir, year="2021", split="test"):
    data_dir = Path(data_dir)
    label2id = json.loads((data_dir / "label.json").read_text())
    id2label = {v: k for k, v in label2id.items()}
    rows = []
    with (data_dir / f"{year}.{split}.json").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tags = [id2label[t] for t in r["tags"]]
                rows.append({"id": r["id"], "date": r.get("date"), "tokens": r["tokens"],
                             "gold_spans": [{"type": _SHORT[t], "start": s, "end": e}
                                            for t, s, e in bio_spans(tags) if t in _SHORT]})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def frame_from_texts(texts, timestamps=None, ids=None, gold=None):
    """Raw tweets -> pipeline frame. gold: optional list of [(type, surface text), ...] per tweet."""
    toks = [tokenize_tweet(t) for t in texts]
    df = pd.DataFrame({"id": ids or [f"t{i}" for i in range(len(texts))], "tokens": toks,
                       "date": pd.to_datetime(timestamps) if timestamps is not None else pd.NaT})
    gs = []
    for i, tk in enumerate(toks):
        spans = []
        for typ, surf in (gold[i] if gold else []):
            st = tokenize_tweet(surf)
            for s in range(len(tk) - len(st) + 1):
                if tk[s:s + len(st)] == st:
                    spans.append({"type": typ, "start": s, "end": s + len(st)})
                    break
        gs.append(spans)
    df["gold_spans"] = gs
    return df


@dataclass
class PipelineResult:
    entities: pd.DataFrame
    locations: pd.DataFrame
    impacts: pd.DataFrame
    roads: pd.DataFrame
    edges: object                # GeoDataFrame
    mentions: pd.DataFrame
    timings: dict

    def export(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.entities.to_csv(out / "output1_entities.csv", index=False)
        self.locations.to_csv(out / "output2_locations.csv", index=False)
        self.impacts.to_csv(out / "output3_event_impacts.csv", index=False)
        self.roads.to_csv(out / "output3_affected_roads.csv", index=False)
        if len(self.edges):
            pd.DataFrame(self.edges.drop(columns="geometry")).to_csv(out / "output3_affected_edges.csv", index=False)
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
                  "properties": {k: (None if pd.isna(v) else v) if not isinstance(v, (list, dict)) else v
                                 for k, v in r._asdict().items()
                                 if k not in ("Index", "lat", "lon", "tweet_text")}}
                 for r in self.impacts.itertuples()]
        if len(self.edges):
            ej = json.loads(self.edges[["record_id", "road", "role", "weight", "impact_level",
                                        "geometry"]].to_json())
            feats += ej["features"]
        (out / "events.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                                       default=str))
        (out / "timings.json").write_text(json.dumps(self.timings, indent=2))
        return out


class Pipeline:
    def __init__(self, tagger, encoder, geocoder, roads=None, cfg: Optional[PipelineConfig] = None,
                 anchors=ANCHORS):
        self.tagger, self.encoder, self.geocoder, self.roads = tagger, encoder, geocoder, roads
        self.cfg = cfg or PipelineConfig()
        self.radius = RadiusModel(encoder, self.cfg, anchors)

    # ---------------- stage 1 ----------------
    def extract_entities(self, frame):
        spans = self.tagger.tag_frame(frame)
        rows = []
        has_gold = "gold_spans" in frame.columns
        for r, ss in zip(frame.itertuples(), spans):
            gold = {(g["type"], g["start"], g["end"]) for g in r.gold_spans} if has_gold else None
            for s in ss:
                rows.append({"tweet_id": r.id, "timestamp": r.date, "type": s["type"], "text": s["text"],
                             "norm_text": norm_query(s["text"]), "start": s["start"], "end": s["end"],
                             "ner_conf": s["conf"],
                             "gold_match": None if gold is None else (s["type"], s["start"], s["end"]) in gold,
                             "tweet_text": " ".join(r.tokens)})
        return pd.DataFrame(rows, columns=["tweet_id", "timestamp", "type", "text", "norm_text", "start",
                                           "end", "ner_conf", "gold_match", "tweet_text"])

    # ---------------- stage 2 ----------------
    def geoparse(self, frame, entities, progress=True):
        locs = entities[entities.type == LOC]
        uniq = sorted(set(locs.norm_text.str.lower()) - {""})
        it = uniq
        if progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(uniq, desc="gazetteer (unique LOC strings)")
            except ImportError:
                pass
        for q in it:                                   # retrieval deduplicated on the STRING ...
            self.geocoder.candidates(q)
        text_of = dict(zip(frame.id, (" ".join(normalize_token(t) for t in tk) for tk in frame.tokens)))
        rows = []
        for tid, g in locs.groupby("tweet_id", sort=False):
            res = resolve_tweet(text_of[tid], g.text.tolist(), self.geocoder, self.encoder, self.cfg)
            for (_, e), c in zip(g.iterrows(), res):  # ... but selection is per MENTION, in context
                base = {"tweet_id": tid, "loc_text": e.text, "norm_text": e.norm_text, "start": e.start,
                        "end": e.end, "ner_conf_loc": e.ner_conf}
                if c is None:
                    rows.append({**base, "status": "no_candidates"})
                    continue
                key = f"{c.get('osm_type')}/{c.get('osm_id')}" if c.get("osm_id") else f"{c['lat']:.5f},{c['lon']:.5f}"
                rows.append({**base, "status": "resolved", "location_key": key,
                             **{k: c.get(k) for k in ("lat", "lon", "bbox", "name", "display_name", "class",
                                                      "type", "place_rank", "importance", "geo_conf",
                                                      "n_candidates", "cand_spread_m", "amb_rms_m",
                                                      "far_mass", "query")}})
        mentions = pd.DataFrame(rows)
        if mentions.empty or "location_key" not in mentions:
            return mentions, pd.DataFrame()
        res = mentions[mentions.status == "resolved"]
        # same string resolved to different places in different tweets -> keep both, flag it
        n_places = res.groupby(res.norm_text.str.lower()).location_key.nunique()
        multi = set(n_places[n_places > 1].index)
        loc_rows = []
        for key, g in res.groupby("location_key"):           # drop duplicates on the RESOLVED place
            f = g.iloc[0]
            loc_rows.append({"location_key": key, "loc_text": g.loc_text.mode().iloc[0],
                             "surface_forms": " | ".join(sorted(set(g.loc_text))),
                             "lat": f.lat, "lon": f.lon, "display_name": f.display_name,
                             "osm_class": f["class"], "osm_type": f["type"], "place_rank": f.place_rank,
                             "r_geom_m": r_geom_from_bbox(f.bbox), "geo_conf_mean": g.geo_conf.mean(),
                             "geo_conf_min": g.geo_conf.min(), "n_mentions": len(g),
                             "n_tweets": g.tweet_id.nunique(),
                             "string_is_ambiguous": bool(set(g.norm_text.str.lower()) & multi)})
        locations = pd.DataFrame(loc_rows).sort_values("n_mentions", ascending=False).reset_index(drop=True)
        return mentions, locations

    # ---------------- stage 3 ----------------
    def _pairs(self, evs, locs):
        if self.cfg.pairing == "cross" or len(locs) <= 1:
            return [(e, l) for e in evs for l in locs]
        out = []
        for e in evs:
            gap = [max(0, max(e["start"], l["start"]) - min(e["end"], l["end"])) for l in locs]
            out += [(e, l) for l, g in zip(locs, gap) if g == min(gap)]
        return out

    def derive_impacts(self, frame, entities, mentions):
        cfg = self.cfg
        self.n_dropped_non_spatial = 0
        res = mentions[mentions.status == "resolved"] if len(mentions) else mentions
        by_tweet_loc = {tid: g.to_dict("records") for tid, g in res.groupby("tweet_id")} if len(res) else {}
        evs_by = {tid: g.to_dict("records") for tid, g in entities[entities.type == EVE].groupby("tweet_id")}
        meta = frame.set_index("id")
        recs = []
        for tid, locs in by_tweet_loc.items():
            evs = evs_by.get(tid, [])
            if not evs and cfg.require_event:
                continue
            for e, l in self._pairs(evs, locs):
                sem = self.radius.semantic(e["text"])
                if cfg.drop_non_spatial and sem["impact_mode"] in ("none", "unmatched"):
                    self.n_dropped_non_spatial += 1          # no road footprint -> not an ST-GNN feature
                    continue
                rg = r_geom_from_bbox(l["bbox"])
                ru = r_unc(l["place_rank"], l["amb_rms_m"], l["ner_conf_loc"])
                rad = fuse_radius(rg, sem["r_sem_m"], ru, cfg, sem["impact_mode"])
                ner_conf = math.sqrt(e["ner_conf"] * l["ner_conf_loc"])     # both spans must be right
                recs.append({"record_id": f"{tid}|{e['start']}-{e['end']}|{l['start']}-{l['end']}",
                             "tweet_id": tid, "timestamp": meta.loc[tid, "date"],
                             "event_span": e["text"], **sem, "location_text": l["loc_text"],
                             "location_key": l["location_key"], "display_name": l["display_name"],
                             "osm_class": l["class"], "place_rank": l["place_rank"],
                             "lat": l["lat"], "lon": l["lon"], "r_geom_m": rg, "r_unc_m": ru, "radius_m": rad,
                             "radius_class": radius_class(rad), "radius_class_name": BIN_NAMES[radius_class(rad)],
                             "ner_conf": ner_conf, "geo_conf": l["geo_conf"], "far_mass": l["far_mass"],
                             "confidence": ner_conf * l["geo_conf"],
                             "_loc": l, "tweet_text": entities.loc[entities.tweet_id == tid, "tweet_text"].iloc[0]})
        impacts = pd.DataFrame(recs)
        road_rows, edge_frames = [], []
        if len(impacts):
            impacts["road_status"] = "disabled"
            impacts["top_roads"] = ""
            impacts["route_roads"] = ""
        if len(impacts) and cfg.roads_enabled and self.roads is not None:
            for key, g in impacts.groupby("location_key"):
                f = g.iloc[0]
                ok = g[(g.radius_m <= cfg.road_radius_max_m) & (int(f.place_rank or 0) >= cfg.min_place_rank_for_roads)]
                impacts.loc[g.index, "road_status"] = "skipped: place too coarse / radius > R3"
                if ok.empty:
                    continue
                dist = min(2 * ok.radius_m.max(), cfg.road_query_max_m)
                edges = self.roads.edges_around(f.lat, f.lon, dist)
                if edges is None or len(edges) == 0:
                    impacts.loc[ok.index, "road_status"] = "no roads returned"
                    continue
                E, _ = project_edges(edges, f.lat, f.lon)
                for idx, rec in ok.iterrows():
                    Ew = road_impact(E, rec.radius_m, rec.impact_mode, rec._loc, cfg)
                    summ = summarise_roads(Ew)
                    trunc = 2 * rec.radius_m > cfg.road_query_max_m
                    impacts.at[idx, "road_status"] = "ok (truncated at query cap)" if trunc else "ok"
                    impacts.at[idx, "top_roads"] = "; ".join(f"{r.road} [{r.impact_level}]"
                                                             for r in summ.head(5).itertuples())
                    impacts.at[idx, "route_roads"] = "; ".join(summ[summ.role.isin(["on_route", "closed_likely"])].road)
                    if len(summ):
                        road_rows.append(summ.assign(record_id=rec.record_id))
                    if len(Ew):
                        Ew = Ew.assign(record_id=rec.record_id, impact_level=Ew.weight.map(impact_level),
                                       road=Ew.name.fillna("(unnamed " + Ew.highway.astype(str) + ")"))
                        edge_frames.append(Ew.to_crs("EPSG:4326"))
        roads = pd.concat(road_rows, ignore_index=True) if road_rows else pd.DataFrame()
        if roads.shape[0]:
            roads = roads[["record_id"] + [c for c in roads.columns if c != "record_id"]]
        try:
            import geopandas as gpd
            edges = (gpd.GeoDataFrame(pd.concat(edge_frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
                     [["record_id", "u", "v", "key", "osmid", "road", "highway", "role", "weight", "impact_level",
                       "d", "geometry"]] if edge_frames else gpd.GeoDataFrame(columns=["record_id", "geometry"],
                                                                                geometry="geometry", crs="EPSG:4326"))
        except ImportError:
            edges = pd.DataFrame()
        if len(impacts):
            impacts = impacts.drop(columns="_loc")
        return impacts, roads, edges

    # ---------------- all stages ----------------
    def run(self, frame, progress=True):
        n = len(frame)
        t = {"n_tweets": n}
        t0 = time.perf_counter()
        ents = self.extract_entities(frame)
        t["stage1_ner_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        ment, locs = self.geoparse(frame, ents, progress)
        t["stage2_geoparse_s"] = time.perf_counter() - t1
        t["geocoder_network_calls"] = getattr(self.geocoder, "n_network", None)
        t2 = time.perf_counter()
        imp, roads, edges = self.derive_impacts(frame, ents, ment)
        t["stage3_radius_roads_s"] = time.perf_counter() - t2
        t["road_queries"] = getattr(self.roads, "n_queries", None)
        t["dropped_non_spatial"] = getattr(self, "n_dropped_non_spatial", 0)
        t["total_s"] = time.perf_counter() - t0
        t["tweets_per_s"] = n / max(t["total_s"], 1e-9)
        t["tweets_per_s_ner_only"] = n / max(t["stage1_ner_s"], 1e-9)
        if len(locs):
            ev_keys = set(imp.location_key) if len(imp) else set()
            locs["has_event"] = locs.location_key.isin(ev_keys)
        return PipelineResult(ents, locs, imp, roads, edges, ment, t)


# =============================================================================================
# 10 · stage 4: map
# =============================================================================================
CLASS_COLOURS = ["#7b2cbf", "#d62828", "#f77f00", "#2a9d8f", "#457b9d"]     # R0..R4
LEVEL_COLOURS = {"high": "#c1121f", "medium": "#f77f00", "low": "#e9c46a", "minimal": "#adb5bd"}


_MASKS = [(re.compile(r"\{\{URL\}\}"), "[url]"), (re.compile(r"\{\{USERNAME\}\}"), "@user"),
          (re.compile(r"\{@(.+?)@\}"), r"@\1")]


def _esc(x, n=None):
    """Make ANY user-derived string safe for folium. folium re-parses rendered popup/tooltip/GeoJSON
    output as a Jinja2 template, so raw TweetNER7 tokens ({{USERNAME}}, {{URL}}, {@Name@}) either
    vanish silently or crash map.save() with TemplateSyntaxError ('unexpected /') - e.g. when a
    truncated tweet ends in '{{USERN' and the next character is '</i>'.
    Order matters: readable masks -> truncate -> HTML-escape -> neutralise every brace."""
    s = "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    for pat, rep in _MASKS:
        s = pat.sub(rep, s)
    if n:
        s = s[:n]
    return html.escape(s).replace("{", "&#123;").replace("}", "&#125;")


def _plain(x):
    """Brace-free plain text for GeoJSON properties (rendered by Leaflet, not as HTML entities)."""
    s = "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    for pat, rep in _MASKS:
        s = pat.sub(rep, s)
    return s.replace("{", "(").replace("}", ")").replace("%", " pct")


def _popup_html(g):
    f = g.iloc[0]
    parts = [f"<div style='font-family:Arial;font-size:12.5px;line-height:1.35;max-width:380px'>"
             f"<b>location :</b> {_esc(f.location_text)}<br>"
             f"<span style='color:#555'>{_esc(f.display_name, 110)}</span><br>"
             f"<b>coordinate :</b> {f.lat:.6f}, {f.lon:.6f}<br>"
             f"<b>events here :</b> {len(g)}<hr style='margin:4px 0'>"]
    for r in g.sort_values("confidence", ascending=False).head(8).itertuples():
        ts = "" if pd.isna(r.timestamp) else str(r.timestamp)[:16]
        parts.append(
            f"<b>event_type :</b> {_esc(r.event_type)} "
            f"<span style='color:#777'>(mode: {_esc(r.impact_mode)})</span><br>"
            f"<b>event :</b> {_esc(r.event_span)}<br>"
            f"<b>time :</b> {ts or '-'}<br>"
            f"<b>radius :</b> {r.radius_m:,.0f} m ({r.radius_class_name})"
            f"<span style='color:#777'> &nbsp;geom {0 if pd.isna(r.r_geom_m) else r.r_geom_m:,.0f}"
            f" · sem {r.r_sem_m:,.0f} · unc {r.r_unc_m:,.0f}</span><br>"
            f"<b>confidence :</b> {r.confidence:.2f} (ner {r.ner_conf:.2f} × geo {r.geo_conf:.2f})<br>"
            + (f"<b>route roads :</b> {_esc(r.route_roads)}<br>" if r.route_roads else "")
            + (f"<b>affected roads :</b> {_esc(r.top_roads)}<br>" if r.top_roads
               else f"<span style='color:#777'>roads: {_esc(r.road_status)}</span><br>")
            + f"<i style='color:#444'>{_esc(r.tweet_text, 160)}</i><hr style='margin:4px 0'>")
    return "".join(parts) + "</div>"


def build_map(result: PipelineResult, show_locations_without_event=True, banner=None, max_markers=2000,
              tiles="OpenStreetMap"):
    import folium
    imp, locs = result.impacts, result.locations
    pts = imp[["lat", "lon"]] if len(imp) else (locs[["lat", "lon"]] if len(locs) else pd.DataFrame(
        {"lat": [0.0], "lon": [0.0]}))
    m = folium.Map(location=[pts.lat.mean(), pts.lon.mean()], zoom_start=13, tiles=tiles, control_scale=True)
    fg_roads = folium.FeatureGroup("affected roads (output 3)", show=True)
    fg_rad = folium.FeatureGroup("impact radius r (Eq. 3)", show=True)
    fg_unc = folium.FeatureGroup("localisation uncertainty r_unc", show=False)
    fg_ev = folium.FeatureGroup("LOC with EVE (pins)", show=True)
    fg_loc = folium.FeatureGroup("LOC without EVE", show=False)

    if len(result.edges):
        E = result.edges.copy()
        E["weight"] = E.weight.round(3)
        E["d"] = E.d.round(0)
        for c in ("record_id", "road", "highway", "role", "impact_level"):
            E[c] = E[c].map(_plain)
        folium.GeoJson(
            E[["record_id", "road", "highway", "role", "impact_level", "weight", "d", "geometry"]].to_json(),
            style_function=lambda ft: {"color": LEVEL_COLOURS.get(ft["properties"]["impact_level"], "#999"),
                                       "weight": 6 if ft["properties"]["role"] in ("on_route", "closed_likely") else 3.5,
                                       "opacity": 0.85,
                                       "dashArray": "6 4" if ft["properties"]["role"] == "closed_likely" else None},
            tooltip=folium.GeoJsonTooltip(["road", "highway", "role", "impact_level", "weight", "d"],
                                          aliases=["road", "class", "role", "impact", "w", "dist (m)"]),
        ).add_to(fg_roads)

    if len(imp):
        for r in imp.itertuples():
            col = CLASS_COLOURS[r.radius_class]
            folium.Circle([r.lat, r.lon], radius=r.radius_m, color=col, weight=2,
                          fill=True, fill_opacity=0.06 + 0.25 * float(r.confidence),
                          tooltip=_esc(f"{r.event_span} → {r.radius_m:,.0f} m ({r.radius_class_name})")).add_to(fg_rad)
            folium.Circle([r.lat, r.lon], radius=r.r_unc_m, color="#555", weight=1, dash_array="4 4",
                          fill=False, tooltip=f"r_unc {r.r_unc_m:,.0f} m").add_to(fg_unc)
        for key, g in list(imp.groupby("location_key"))[:max_markers]:
            f = g.iloc[0]
            folium.Marker([f.lat, f.lon], icon=folium.Icon(color="red", icon="info-sign"),
                          tooltip=_esc(f"{f.location_text}: {', '.join(g.event_span.unique()[:3])}"),
                          popup=folium.Popup(_popup_html(g), max_width=400)).add_to(fg_ev)
    if show_locations_without_event and len(locs):
        for r in locs[~locs.get("has_event", False)].head(max_markers).itertuples():
            folium.Marker([r.lat, r.lon], icon=folium.Icon(color="blue", icon="info-sign"),
                          tooltip=_esc(f"{r.loc_text} (no event) · {r.n_mentions} mention(s)")).add_to(fg_loc)
    for fg in (fg_roads, fg_rad, fg_unc, fg_ev, fg_loc):
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    legend = ("<div style='position:fixed;bottom:18px;left:18px;z-index:9999;background:white;padding:8px 10px;"
              "border:1px solid #bbb;border-radius:4px;font:12px Arial'>"
              "<b>radius class</b><br>" + "".join(
                  f"<span style='color:{c}'>&#9679;</span> {n}<br>" for c, n in zip(CLASS_COLOURS, BIN_NAMES))
              + "<b>road impact</b><br>" + "".join(
                  f"<span style='color:{c}'>&#9644;</span> {k}<br>" for k, c in LEVEL_COLOURS.items())
              + "thick = on route · dashed = closed (likely)</div>")
    m.get_root().html.add_child(folium.Element(legend))
    if banner:
        m.get_root().html.add_child(folium.Element(
            f"<div style='position:fixed;top:10px;left:60px;z-index:9999;background:#fff3cd;padding:6px 10px;"
            f"border:1px solid #e0c36b;border-radius:4px;font:12px Arial'>{_esc(banner)}</div>"))
    if len(pts) > 1:
        m.fit_bounds([[pts.lat.min(), pts.lon.min()], [pts.lat.max(), pts.lon.max()]], padding=(30, 30))
    return m
