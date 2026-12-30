"""Data-pipeline tests. Pure-function tests always run; E2E-file tests skip if data is absent."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.data import e2e
from src.data.dataset import PairDataset, collate
from src.data.minhash import MinHasher, estimate_jaccard, exact_jaccard, near_duplicates, shingles
from src.data.synthetic import (
    MAX_LEN, MIN_LEN, SIZES, SYMBOL_IDS, TASKS, SyntheticDataset, generate, target_for,
)
from src.data.tokenizer import SPECIAL_TOKENS, E2ETokenizer, normalize_text, train_tokenizer

HAVE_PROCESSED = all(e2e.processed_path(s).exists() for s in e2e.SPLITS) and e2e.tokenizer_path().exists()
# Stage-3 review m10: with REQUIRE_DATA=1 (used for every recorded stage run) missing data is a FAILURE.
import os  # noqa: E402
if os.environ.get("REQUIRE_DATA") == "1" and not HAVE_PROCESSED:
    raise RuntimeError("REQUIRE_DATA=1 but processed E2E data is missing; run `python -m src.data.e2e --prepare`")
needs_data = pytest.mark.skipif(
    not HAVE_PROCESSED,
    reason="E2E processed data not present (data/ is gitignored); run `python -m src.data.e2e --prepare`",
)


# ----------------------------------------------------------------- normalisation / keys / hashing
def test_normalize_text():
    assert normalize_text("  a\t\tb \n c  ") == "a b c"
    assert normalize_text("ﬁ Café") == "fi Café"  # NFKC ligature, case/accents kept
    assert normalize_text("Hello, World!") == "Hello, World!"


def test_canonical_key_order_case_whitespace_invariant():
    a = "name[The Eagle], eatType[coffee shop], food[French]"
    b = "food[ french ],  name[The  Eagle],eatType[Coffee Shop]"
    assert e2e.canonical_mr_key(a) == e2e.canonical_mr_key(b) == "eattype=coffee shop;food=french;name=the eagle"


def test_canonical_key_values_with_symbols():
    k = e2e.canonical_mr_key("name[Zizzi], priceRange[£20-25], customer rating[3 out of 5]")
    assert k == "customer rating=3 out of 5;name=zizzi;pricerange=£20-25"
    with pytest.raises(ValueError):
        e2e.canonical_mr_key("no slots here")


def test_delex_key():
    k = e2e.canonical_mr_key("name[Zizzi], near[The Bakers], food[Thai]")
    assert e2e.delex_key(k) == "food=thai;name=<name>;near=<near>"


def test_salted_hash_deterministic_and_salted():
    k = "food=thai;name=zizzi"
    h = e2e.salted_hash(k)
    assert h == e2e.salted_hash(k)
    import hashlib
    assert h == int(hashlib.sha1(f"cepr-e2e-v1.1-20261230|{k}".encode()).hexdigest(), 16)
    assert h != e2e.salted_hash(k, salt="other")


def test_preprocess_drops_empty_and_duplicates():
    rows = [("name[A]", "x  y"), ("name[A]", "x y"), ("name[A]", "   "), ("", "z"), ("name[B]", "w")]
    out, st = e2e.preprocess_rows(rows)
    assert [(r["mr"], r["ref"]) for r in out] == [("name[A]", "x y"), ("name[B]", "w")]
    assert st == {"raw_rows": 5, "dropped_empty": 2, "dropped_duplicate": 1}


def test_split_dev_groups_never_cross_and_sizes():
    rows = []
    for i in range(30):
        for j in range(3):
            rows.append({"mr": f"name[R{i}]", "ref": f"ref {j}", "mr_key": f"name=r{i}"})
    vs, ve = e2e.split_dev(rows, n_select=10)
    ks, ke = {r["mr_key"] for r in vs}, {r["mr_key"] for r in ve}
    assert len(ks) == 10 and len(ke) == 20 and not ks & ke
    assert len(vs) == 30 and len(ve) == 60
    # val_select = the 10 smallest hashes
    assert max(e2e.salted_hash(k) for k in ks) < min(e2e.salted_hash(k) for k in ke)
    # hash order: groups are contiguous and sorted by hash
    hs = [e2e.salted_hash(r["mr_key"]) for r in ve]
    assert hs == sorted(hs)


def test_length_filter_rule():
    rows = [{"i": i} for i in range(5)]
    src = [10, 65, 64, 3, 70]
    tgt = [64, 10, 65, 0, 80]
    kept, c = e2e.length_filter(rows, src, tgt, 64, 64)
    assert [r["i"] for r in kept] == [0]  # exactly 64 is kept
    assert c == {"src_gt_max": 2, "tgt_gt_max": 2, "both_gt_max": 1, "tgt_empty": 1, "dropped_total": 4}


# ----------------------------------------------------------------- MinHash
def test_minhash_identical_and_disjoint():
    h = MinHasher(128, 5, seed=0)
    s = "Fitzbillies is a coffee shop in the city centre."
    assert estimate_jaccard(h.signature(s), h.signature(s)) == 1.0
    a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa abcdefghij"
    b = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz 0123456789"
    assert exact_jaccard(shingles(a), shingles(b)) == 0.0
    assert estimate_jaccard(h.signature(a), h.signature(b)) < 0.05


def test_minhash_deterministic_and_estimate_close():
    s1 = "The Eagle is a pub near Burger King with a customer rating of 5 out of 5 in riverside."
    s2 = "The Eagle is a pub near Burger King with a customer rating of 3 out of 5 in riverside."
    h1, h2 = MinHasher(128, 5, seed=0), MinHasher(128, 5, seed=0)
    assert np.array_equal(h1.signature(s1), h2.signature(s1))
    ex = exact_jaccard(shingles(s1), shingles(s2))
    assert abs(estimate_jaccard(h1.signature(s1), h1.signature(s2)) - ex) < 0.15


def test_near_duplicates_finds_exact_copy_only():
    h = MinHasher(128, 5, seed=0)
    idx = ["The Eagle is a pub near Burger King.", "Zizzi serves cheap Thai food by the river."]
    q = ["Completely unrelated sentence about weather today.", "The Eagle is a pub near Burger King."]
    hits = near_duplicates(q, idx, h, 0.9, 16)
    assert [(x["q"], x["i"]) for x in hits] == [(1, 0)] and hits[0]["exact"] == 1.0


def test_shingles_short_string():
    assert shingles("abc") == frozenset({"abc"})
    assert len(shingles("abcdef")) == 2


# ----------------------------------------------------------------- tokenizer (pure: tiny corpus)
def test_tokenizer_specials_ids_and_roundtrip():
    corpus = ["name[The Eagle], eatType[pub]", "The Eagle is a pub.", "Zizzi is a pub near The Eagle."] * 5
    bpe = train_tokenizer(iter(corpus), vocab_size=400)
    for i, t in enumerate(SPECIAL_TOKENS):
        assert bpe.token_to_id(t) == i
    tok = E2ETokenizer(bpe._tokenizer)
    ids = tok.encode_tgt("The Eagle is a pub.")
    assert all(i >= 6 for i in ids)  # no BOS/EOS/specials added
    assert tok.decode([2] + ids + [3, 0, 0]) == "The Eagle is a pub."


# ----------------------------------------------------------------- collate
def test_collate_shapes_padding_masks():
    batch = [
        {"src_ids": [7, 8, 9], "tgt_ids": [10], "mr_key": "a"},
        {"src_ids": [7], "tgt_ids": [11, 12, 13, 14], "mr_key": "b"},
    ]
    b = collate(batch)
    assert b["src"].shape == (2, 3) and b["tgt"].shape == (2, 4)
    assert b["src"].dtype == torch.long and b["src_pad"].dtype == torch.bool
    assert b["src"].tolist() == [[7, 8, 9], [7, 0, 0]]
    assert b["src_pad"].tolist() == [[False, False, False], [False, True, True]]
    assert b["tgt"].tolist() == [[10, 0, 0, 0], [11, 12, 13, 14]]
    assert b["tgt_len"].tolist() == [1, 4]
    assert b["tgt_pad"].tolist() == [[False, True, True, True], [False] * 4]
    assert b["mr_key"] == ["a", "b"]
    b64 = collate(batch, pad_tgt_to=64)
    assert b64["tgt"].shape == (2, 64) and int(b64["tgt_pad"].sum()) == 128 - 5
    with pytest.raises(ValueError):
        collate([{"src_ids": [7], "tgt_ids": [], "mr_key": "c"}])


# ----------------------------------------------------------------- synthetic
def test_target_semantics():
    s = [9, 6, 40, 6]
    assert target_for("copy", s) == s
    assert target_for("reverse", s) == [6, 40, 6, 9]
    assert target_for("sort", s) == [6, 6, 9, 40]


@pytest.mark.parametrize("task", TASKS)
def test_synthetic_generators(task):
    sizes = {"train": 2000, "val": 200, "test": 200}
    d = generate(task, seed=0, sizes=sizes)
    assert {k: len(v) for k, v in d.items()} == sizes
    train_set = {tuple(x["src_ids"]) for x in d["train"]}
    val_set = {tuple(x["src_ids"]) for x in d["val"]}
    assert not (val_set & train_set) and not ({tuple(x["src_ids"]) for x in d["test"]} & (train_set | val_set))
    for split in d.values():
        for it in split:
            s, t = it["src_ids"], it["tgt_ids"]
            assert MIN_LEN <= len(s) <= MAX_LEN and len(t) == len(s)
            assert min(s) >= 6 and max(s) <= 69 and set(s) <= set(SYMBOL_IDS)
            if task == "copy":
                assert t == s
            elif task == "reverse":
                assert t == s[::-1]
            else:
                assert t == sorted(s)
    # determinism
    assert generate(task, seed=0, sizes=sizes)["val"] == d["val"]
    assert generate(task, seed=1, sizes=sizes)["val"] != d["val"]


def test_synthetic_default_sizes_and_collate():
    ds = SyntheticDataset("reverse", "val")
    assert len(ds) == SIZES["val"] == 1000
    b = collate([ds[i] for i in range(8)])
    assert b["src"].shape[0] == 8 and torch.equal(b["src_pad"], b["src"] == 0)
    assert (b["tgt_len"] >= MIN_LEN).all()
    assert len(ds.subset(10, seed=0)) == 10


# ----------------------------------------------------------------- E2E files
@pytest.fixture(scope="module")
def manifest():
    return json.loads((e2e.REPORT_DIR / "e2e_splits.json").read_text(encoding="utf-8"))


@needs_data
def test_raw_and_processed_sha256(manifest):
    e2e.verify_processed()
    assert manifest["raw_sha256"] == {f: s for f, s in e2e.RAW_FILES.values()}


@needs_data
def test_e2e_tokenizer_specials():
    tok = E2ETokenizer.from_file(e2e.tokenizer_path())
    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i
    assert tok.vocab_size <= 4096


@needs_data
def test_e2e_splits_groups_disjoint_and_sizes(manifest):
    keys = {}
    for s in e2e.SPLITS:
        rows = e2e.read_jsonl(e2e.processed_path(s))
        assert all(r["split"] == s and set(r) == {"mr", "ref", "mr_key", "split"} for r in rows)
        assert all(e2e.canonical_mr_key(r["mr"]) == r["mr_key"] for r in rows)
        keys[s] = {r["mr_key"] for r in rows}
        assert manifest["counts"][s] == {"rows": len(rows), "mrs": len(keys[s])}
    for i, a in enumerate(e2e.SPLITS):
        for b in e2e.SPLITS[i + 1:]:
            assert not keys[a] & keys[b], (a, b)
    assert len(keys["val_select"]) == 200 and len(keys["test"]) == 630
    assert len(keys["val_select"]) + len(keys["val_eval"]) == 547
    assert max(map(e2e.salted_hash, keys["val_select"])) < min(map(e2e.salted_hash, keys["val_eval"]))


@needs_data
def test_e2e_dataset_length_rule_and_views():
    from src.data.dataset import E2EDataset

    tr = E2EDataset("train")
    lt = [len(x["tgt_ids"]) for x in tr.items]
    ls = [len(x["src_ids"]) for x in tr.items]
    assert max(lt) <= 64 and max(ls) <= 64 and min(lt) >= 1
    sub = tr.subset(32, seed=0)
    assert [x["ref"] for x in sub.items] == [x["ref"] for x in tr.subset(32, seed=0).items]
    b = collate(sub.items)
    assert b["src"].shape[0] == 32 and torch.equal(b["src_pad"], b["src"] == 0)
    ev = E2EDataset("val_select", tokenizer=tr.tok)
    view = ev.eval_view()
    assert len(view) == 200 and sum(len(g["refs"]) for g in view) == len(ev)
    assert max(len(x["tgt_ids"]) for x in ev.items) > 0  # eval refs never dropped (may exceed 64)
