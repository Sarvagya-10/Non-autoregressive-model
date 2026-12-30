from src.evaluation.error_labels import multiref_error_labels, positional_error_labels


def test_exact_match_any_reference_is_all_correct():
    out = multiref_error_labels([1, 2, 3], [[9, 9], [1, 2, 3]])
    assert out["z"] == [0, 0, 0] and out["best_ref"] == 1 and out["edits"] == 0


def test_shift_by_one_insertion_only_marks_inserted_token():
    # hyp has an extra token at the front: positional marks everything wrong, alignment only 1
    hyp, ref = [7, 1, 2, 3, 4], [1, 2, 3, 4]
    assert positional_error_labels(hyp, ref) == [1, 1, 1, 1, 1]
    assert multiref_error_labels(hyp, [ref])["z"] == [1, 0, 0, 0, 0]


def test_substitution_and_deletion():
    out = multiref_error_labels([1, 5, 3], [[1, 2, 3, 4]])
    assert out["z"] == [0, 1, 0] and out["edits"] == 2          # sub 2->5, delete 4
    assert abs(out["ter_noshift"] - 0.5) < 1e-12


def test_picks_closest_reference_and_tie_breaks_to_lowest_index():
    out = multiref_error_labels([1, 2], [[1, 3], [1, 4], [1, 2, 9, 9, 9]])
    assert out["best_ref"] == 0 and out["z"] == [0, 1]


def test_empty_hypothesis_and_reorder_limitation():
    assert multiref_error_labels([], [[1, 2]])["z"] == []
    # phrase reorder: no shifts, so the moved block is (partly) labelled error -- documented limitation
    z = multiref_error_labels([3, 4, 1, 2], [[1, 2, 3, 4]])["z"]
    assert sum(z) == 2


def test_equal_distance_references_tie_break_to_more_matches():
    # Stage-4 review m5: both refs need 2 edits; ref 1 allows 2 exact matches, ref 0 only 1
    hyp = [1, 2, 3]
    out = multiref_error_labels(hyp, [[1, 8, 9], [1, 2, 3, 4, 5]])
    assert out["edits"] == 2 and out["best_ref"] == 1 and out["z"] == [0, 0, 0]
