from experiments.pilot.refine_passages import find_passage


def test_matches_unicode_and_case_without_fabrication():
    assert find_passage("The number is 42.", ["４２"])[1] == "normalized_exact"
    assert find_passage("This is PARIS.", ["paris"])[1] == "case_insensitive"
    assert find_passage("Nothing here.", ["unknown"])[0] is None
