"""E2E NLG v1.0.0: download, verify, preprocess, split, leakage-filter, tokenize.

Implements docs/experimental_methodology.md sections 1.4, 2 and 3.

CLI::

    python -m src.data.e2e --prepare

Outputs (``data/`` is gitignored and never committed):

* ``data/raw/e2e/{trainset,devset,testset_w_refs}.csv`` (pinned commit, SHA-256 verified)
* ``data/processed/e2e/{train,val_select,val_eval,test}.jsonl``: one JSON object per
  (MR, ref) row with fields ``mr``, ``ref``, ``mr_key``, ``split``, in hash order
  (groups sorted by salted SHA-1 of the canonical MR key; file order within a group)
* ``data/processed/e2e/tokenizer.json``
* ``experiments/reports/leakage_e2e.json`` and ``experiments/reports/e2e_splits.json``

Length rule (D9.3): S_max = T_max = 64 BPE tokens. Training rows whose source or
target exceeds 64 tokens are dropped from ``train.jsonl`` only (counts logged).
Evaluation references are never dropped; the fraction longer than 64 is reported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.data.minhash import MinHasher, near_duplicates
from src.data.tokenizer import (
    E2ETokenizer, SPECIAL_TOKENS, VOCAB_SIZE, file_sha256, normalize_text, train_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "e2e"
PROC_DIR = REPO_ROOT / "data" / "processed" / "e2e"
REPORT_DIR = REPO_ROOT / "experiments" / "reports"

COMMIT = "ab0d967dd5729ce455ef14ba9ffafc456a335264"
BASE_URL = f"https://raw.githubusercontent.com/tuetschek/e2e-dataset/{COMMIT}/"
# SHA-256 recorded at first download (2026-12-30) from the pinned commit; checked on every load.
RAW_FILES = OrderedDict([
    ("train", ("trainset.csv", "f27d48df45815288ab15619d47a79028c300fbb7f42e373668aba0b98c1d57c6")),
    ("dev", ("devset.csv", "fc26b78cdb849c80545f513b223d1e051138b43882eeb79e3eb153e689c864f9")),
    ("test", ("testset_w_refs.csv", "edc8db685e39bb9824d5bd70c18b1c9b0412d14b527aa960e2d1c8251ee15ccd")),
])

SALT = "cepr-e2e-v1.1-20261230"
N_VAL_SELECT = 200
S_MAX = 64
T_MAX = 64
SPLITS = ("train", "val_select", "val_eval", "test")
EVAL_SPLITS = ("val_select", "val_eval", "test")

MINHASH_NUM_PERM = 128
MINHASH_NGRAM = 5
MINHASH_SEED = 0
MINHASH_BANDS = 16
NEAR_DUP_THRESHOLD = 0.9

_SLOT_RE = re.compile(r"([^\[\],]+)\[([^\]]*)\]")


# --------------------------------------------------------------------------- pure functions
def canonical_mr_key(mr: str) -> str:
    """Parse ``slot[value]`` pairs, lowercase, strip, sort by slot name, join ``slot=value;...``."""
    pairs = [(normalize_text(s).lower(), normalize_text(v).lower()) for s, v in _SLOT_RE.findall(mr)]
    if not pairs:
        raise ValueError(f"unparseable MR: {mr!r}")
    pairs.sort()
    return ";".join(f"{s}={v}" for s, v in pairs)


def delex_key(key: str) -> str:
    """Canonical key with ``name`` and ``near`` values replaced by placeholders."""
    out = []
    for item in key.split(";"):
        slot, _, val = item.partition("=")
        if slot in ("name", "near"):
            val = f"<{slot}>"
        out.append(f"{slot}={val}")
    return ";".join(out)


def salted_hash(key: str, salt: str = SALT) -> int:
    return int(hashlib.sha1(f"{salt}|{key}".encode("utf-8")).hexdigest(), 16)


def preprocess_rows(rows):
    """Normalize, drop empty MR/ref and exact duplicate (MR, ref) rows. Returns (rows, stats)."""
    out, seen = [], set()
    n_empty = n_dup = 0
    for mr, ref in rows:
        mr, ref = normalize_text(mr), normalize_text(ref)
        if not mr or not ref:
            n_empty += 1
            continue
        if (mr, ref) in seen:
            n_dup += 1
            continue
        seen.add((mr, ref))
        out.append({"mr": mr, "ref": ref, "mr_key": canonical_mr_key(mr)})
    return out, {"raw_rows": len(out) + n_empty + n_dup, "dropped_empty": n_empty, "dropped_duplicate": n_dup}


def hash_order(rows):
    """Sort rows by salted hash of mr_key (stable, so file order is kept within a group)."""
    hcache: dict[str, int] = {}
    for r in rows:
        if r["mr_key"] not in hcache:
            hcache[r["mr_key"]] = salted_hash(r["mr_key"])
    return sorted(rows, key=lambda r: hcache[r["mr_key"]])


def split_dev(dev_rows, n_select: int = N_VAL_SELECT):
    """val_select = the n_select dev MR keys with smallest salted hash; val_eval = the rest."""
    keys = sorted({r["mr_key"] for r in dev_rows}, key=salted_hash)
    sel = set(keys[:n_select])
    vs = [dict(r, split="val_select") for r in dev_rows if r["mr_key"] in sel]
    ve = [dict(r, split="val_eval") for r in dev_rows if r["mr_key"] not in sel]
    return hash_order(vs), hash_order(ve)


def length_filter(rows, src_lens, tgt_lens, s_max: int = S_MAX, t_max: int = T_MAX):
    """Training-only length rule. Returns (kept_rows, counts)."""
    kept = []
    c = {"src_gt_max": 0, "tgt_gt_max": 0, "both_gt_max": 0, "tgt_empty": 0, "dropped_total": 0}
    for r, ls, lt in zip(rows, src_lens, tgt_lens):
        bad_s, bad_t, empty = ls > s_max, lt > t_max, lt == 0
        c["src_gt_max"] += bad_s
        c["tgt_gt_max"] += bad_t
        c["both_gt_max"] += bad_s and bad_t
        c["tgt_empty"] += empty
        if bad_s or bad_t or empty:
            c["dropped_total"] += 1
        else:
            kept.append(r)
    return kept, c


# --------------------------------------------------------------------------- I/O
def download(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for _, (fname, sha) in RAW_FILES.items():
        p = RAW_DIR / fname
        if p.exists() and not force and file_sha256(p) == sha:
            continue
        print(f"downloading {fname}", flush=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + fname, tmp)
        tmp.replace(p)
    verify_raw()


def verify_raw() -> dict:
    out = {}
    for split, (fname, sha) in RAW_FILES.items():
        p = RAW_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `python -m src.data.e2e --prepare`")
        got = file_sha256(p)
        if got != sha:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: {got} != {sha}")
        out[fname] = got
    return out


def read_raw(split: str):
    fname, _ = RAW_FILES[split]
    with open(RAW_DIR / fname, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        return [(r["mr"], r["ref"]) for r in rd]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"mr": r["mr"], "ref": r["ref"], "mr_key": r["mr_key"], "split": r["split"]},
                               ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def processed_path(split: str) -> Path:
    return PROC_DIR / f"{split}.jsonl"


def tokenizer_path() -> Path:
    return PROC_DIR / "tokenizer.json"


def verify_processed(manifest_path: Path = REPORT_DIR / "e2e_splits.json") -> None:
    """Check processed files and tokenizer against the SHA-256 recorded in the manifest."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    verify_raw()
    for name, sha in man["processed_sha256"].items():
        got = file_sha256(PROC_DIR / name)
        if got != sha:
            raise RuntimeError(f"processed file {name} changed: {got} != {sha}")


# --------------------------------------------------------------------------- leakage
def _groups(rows):
    return {r["mr_key"] for r in rows}


def leakage_filter(train, evals: dict, hasher: MinHasher):
    """Returns (filtered_train, report). ``evals`` maps split name -> rows."""
    rep: dict = {"config": {"salt": SALT, "minhash_num_perm": MINHASH_NUM_PERM, "ngram": MINHASH_NGRAM,
                            "seed": MINHASH_SEED, "lsh_bands": MINHASH_BANDS, "threshold": NEAR_DUP_THRESHOLD,
                            "shingle_hash": "zlib.crc32 mod (2^31-1)",
                            "permutations": "(a x + b) mod (2^31-1), a,b ~ numpy default_rng(seed)",
                            "removal_rule": "every LSH candidate pair with exact char-5gram Jaccard >= 0.9 "
                                            "(superset of minhash-estimate>=0.9 AND exact>=0.9)"}}
    all_splits = {"train": train, **evals}
    # 1. exact canonical-MR overlap, all pairs
    names = list(all_splits)
    gk = {n: _groups(all_splits[n]) for n in names}
    exact = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            exact[f"{a}~{b}"] = len(gk[a] & gk[b])
    eval_keys = set().union(*(gk[n] for n in evals))
    leak_keys = gk["train"] & eval_keys
    train1 = [r for r in train if r["mr_key"] not in leak_keys]
    rep["exact_mr_overlap"] = {"pairwise_group_overlap": exact,
                               "train_groups_removed": len(leak_keys),
                               "train_rows_removed": len(train) - len(train1)}
    # 2. delexicalized overlap (report only)
    dk = {n: {delex_key(k) for k in gk[n]} for n in names}
    delex = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = dk[a] & dk[b]
            delex[f"{a}~{b}"] = {"delex_groups_shared": len(inter),
                                 f"frac_of_{b}_delex_groups": round(len(inter) / max(1, len(dk[b])), 4)}
    rep["delex_mr_overlap_report_only"] = delex
    # 3. near-duplicates, four field combinations x three eval splits
    tr_mrs = sorted({r["mr"] for r in train1})
    tr_refs = sorted({r["ref"] for r in train1})
    sig_cache: dict[str, np.ndarray] = {}

    def sigs(name, strings):
        if name not in sig_cache:
            sig_cache[name] = hasher.signatures(strings)
        return sig_cache[name]

    flagged_mrs: set[str] = set()
    flagged_refs: set[str] = set()
    strict_mrs: set[str] = set()  # literal rule: minhash estimate >= thr AND exact >= thr
    strict_refs: set[str] = set()
    near: dict = {}
    for en, erows in evals.items():
        e_mrs = sorted({r["mr"] for r in erows})
        e_refs = sorted({r["ref"] for r in erows})
        combos = {"trainMR_vs_evalMR": (tr_mrs, "trmr", e_mrs, f"{en}mr", flagged_mrs),
                  "trainMR_vs_evalREF": (tr_mrs, "trmr", e_refs, f"{en}ref", flagged_mrs),
                  "trainREF_vs_evalMR": (tr_refs, "trref", e_mrs, f"{en}mr", flagged_refs),
                  "trainREF_vs_evalREF": (tr_refs, "trref", e_refs, f"{en}ref", flagged_refs)}
        near[en] = {}
        for cname, (q, qn, ix, ixn, sink) in combos.items():
            hits = near_duplicates(q, ix, hasher, NEAR_DUP_THRESHOLD, MINHASH_BANDS,
                                   query_sigs=sigs(qn, q), index_sigs=sigs(ixn, ix))
            qset = {q[h["q"]] for h in hits}
            sink |= qset
            (strict_mrs if qn == "trmr" else strict_refs).update(
                q[h["q"]] for h in hits if h["est"] >= NEAR_DUP_THRESHOLD)
            rows_hit = sum(1 for r in train1 if (r["mr"] if qn == "trmr" else r["ref"]) in qset)
            near[en][cname] = {
                "pairs_confirmed": len(hits),
                "pairs_with_minhash_est_ge_thr": sum(h["est"] >= NEAR_DUP_THRESHOLD for h in hits),
                "train_strings_flagged": len(qset),
                "train_rows_flagged": rows_hit,
                "examples": [{"train": q[h["q"]], "eval": ix[h["i"]], "est": round(h["est"], 4),
                              "exact": round(h["exact"], 4)} for h in hits[:5]],
            }
            print(f"  near-dup {en}/{cname}: {len(hits)} pairs, {rows_hit} train rows", flush=True)
    train2 = [r for r in train1 if r["mr"] not in flagged_mrs and r["ref"] not in flagged_refs]
    rep["near_duplicates"] = near
    rep["near_duplicate_removal"] = {"train_rows_before": len(train1), "train_rows_removed": len(train1) - len(train2),
                                     "train_groups_before": len(_groups(train1)),
                                     "train_groups_after": len(_groups(train2)),
                                     "train_rows_removed_under_strict_est_and_exact_rule": sum(
                                         1 for r in train1 if r["mr"] in strict_mrs or r["ref"] in strict_refs)}
    return train2, rep


# --------------------------------------------------------------------------- pipeline
def _stats(xs):
    a = np.asarray(xs)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": int(a.max()),
            "min": int(a.min())}


def prepare(force_download: bool = False) -> dict:
    t0 = time.time()
    download(force_download)
    raw_sha = verify_raw()
    pre = {}
    data = {}
    for split in RAW_FILES:
        rows, st = preprocess_rows(read_raw(split))
        pre[split] = st
        data[split] = rows
        print(f"{split}: {len(rows)} rows, {len(_groups(rows))} MRs, {st}", flush=True)
    train = hash_order([dict(r, split="train") for r in data["train"]])
    vs, ve = split_dev(data["dev"])
    test = hash_order([dict(r, split="test") for r in data["test"]])
    evals = {"val_select": vs, "val_eval": ve, "test": test}

    hasher = MinHasher(MINHASH_NUM_PERM, MINHASH_NGRAM, MINHASH_SEED)
    train_f, leak = leakage_filter(train, evals, hasher)
    leak["raw_sha256"] = raw_sha

    # tokenizer: post-filter train MRs (once per group) + refs, in hash order
    def corpus():
        seen_mr: set[str] = set()
        for r in train_f:
            if r["mr"] not in seen_mr:
                seen_mr.add(r["mr"])
                yield r["mr"]
            yield r["ref"]

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    bpe = train_tokenizer(corpus())
    bpe.save(str(tokenizer_path()))
    tok = E2ETokenizer.from_file(tokenizer_path())
    v_real = tok.vocab_size
    if v_real < VOCAB_SIZE:
        print(f"!!! V_real = {v_real} < {VOCAB_SIZE} (accepted per methodology section 3; "
              f"parameter reference must be recomputed before Stage 5)", flush=True)

    # lengths
    def lens(rows):
        return [len(tok.encode_src(r["mr"])) for r in rows], [len(tok.encode_tgt(r["ref"])) for r in rows]

    s_tr, t_tr = lens(train_f)
    train_final, drop = length_filter(train_f, s_tr, t_tr)
    s_fin, t_fin = lens(train_final)
    length_report = {"S_max": S_MAX, "T_max": T_MAX, "train_drops": drop,
                     "train_src_len": _stats(s_fin), "train_tgt_len": _stats(t_fin),
                     "train_tgt_len_before_filter": _stats(t_tr)}
    for en, rows in evals.items():
        s, t = lens(rows)
        length_report[f"{en}_src_len"] = _stats(s)
        length_report[f"{en}_ref_len"] = _stats(t)
        length_report[f"{en}_ref_gt_{T_MAX}"] = {"count": int(sum(x > T_MAX for x in t)),
                                                 "fraction": round(sum(x > T_MAX for x in t) / len(t), 6)}
        length_report[f"{en}_src_gt_{S_MAX}"] = int(sum(x > S_MAX for x in s))
    all_eval_t = [len(tok.encode_tgt(r["ref"])) for en in evals for r in evals[en]]
    length_report["all_eval_ref_gt_64"] = {"count": int(sum(x > T_MAX for x in all_eval_t)),
                                           "fraction": round(sum(x > T_MAX for x in all_eval_t) / len(all_eval_t), 6)}

    final = {"train": train_final, **evals}
    for split, rows in final.items():
        write_jsonl(processed_path(split), rows)
    proc_sha = {f"{s}.jsonl": file_sha256(processed_path(s)) for s in SPLITS}
    proc_sha["tokenizer.json"] = file_sha256(tokenizer_path())

    # invariant: groups never cross splits
    gk = {s: _groups(rows) for s, rows in final.items()}
    cross = {f"{a}~{b}": len(gk[a] & gk[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if cross["train~val_select"] or cross["train~val_eval"] or cross["train~test"] or cross["val_select~val_eval"]:
        raise AssertionError(f"group crossing splits: {cross}")

    manifest = {
        "dataset": "E2E NLG v1.0.0 (Novikova et al. 2017), CC BY-SA 4.0",
        "source_commit": COMMIT, "raw_sha256": raw_sha, "salt": SALT,
        "preprocess": pre,
        "counts": {s: {"rows": len(rows), "mrs": len(gk[s])} for s, rows in final.items()},
        "group_overlap_final": cross,
        "leakage_removed": {"exact_mr_rows": leak["exact_mr_overlap"]["train_rows_removed"],
                            "exact_mr_groups": leak["exact_mr_overlap"]["train_groups_removed"],
                            "near_dup_rows": leak["near_duplicate_removal"]["train_rows_removed"]},
        "length": length_report,
        "tokenizer": {"type": "byte-level BPE", "library": "tokenizers 0.19.1", "vocab_size_target": VOCAB_SIZE,
                      "V_real": v_real, "min_frequency": 2, "add_prefix_space": True,
                      "specials": {t: i for i, t in enumerate(SPECIAL_TOKENS)},
                      "training_corpus": "post-leakage-filter train (before length filter): each distinct MR "
                                         "once (at its first row) followed by refs, in hash order",
                      "path": "data/processed/e2e/tokenizer.json"},
        "processed_sha256": proc_sha,
        "prepare_seconds": round(time.time() - t0, 1),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "leakage_e2e.json").write_text(json.dumps(leak, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORT_DIR / "e2e_splits.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "leakage_removed")}, indent=1))
    print(f"V_real={v_real}; train drops={drop}; eval>64={length_report['all_eval_ref_gt_64']}")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prepare", action="store_true", help="download, verify, split, filter, tokenize")
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--verify", action="store_true", help="verify raw and processed SHA-256")
    a = ap.parse_args(argv)
    if a.prepare:
        prepare(a.force_download)
    elif a.verify:
        verify_processed()
        print("ok")
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
