from hallucination_detector.text import clean_claim, is_meta, lexical_features, rank_evidence, split_sentences


def texts(value):
    return [s.text for s in split_sentences(value)]


def test_splits_and_keeps_offsets():
    answer = 'Dr. Smith paid $1.50. "Really?" she asked. It closed at 5 p.m. on Monday.\n\n1. First item\n2. Second item.'
    spans = split_sentences(answer)
    assert [s.text for s in spans] == [
        "Dr. Smith paid $1.50.", '"Really?" she asked.', "It closed at 5 p.m. on Monday.", "1. First item", "2. Second item.",
    ]
    assert all(answer[s.start : s.end] == s.text for s in spans)


def test_empty_and_symbol_only_text_has_no_sentences():
    assert texts("") == [] and texts(" \n -- \n") == []


def test_numbers_match_with_or_without_separators():
    assert lexical_features("It cost 1,200 dollars.", "The price was 1200 dollars.")["missing_numbers"] == 0
    assert lexical_features("It cost 1,300 dollars.", "The price was 1200 dollars.")["missing_numbers"] == 1


def test_missing_words_ignores_endings_and_stopwords():
    found = lexical_features("The bikes were charging.", "A bike charges overnight.")
    assert found["missing_words"] == 0
    assert lexical_features("The zoo opened.", "A bike charges overnight.")["missing_words"] == 1


def test_lead_in_is_removed():
    assert clean_claim("Based on the given passages, the hall seats 120.") == "The hall seats 120."
    assert clean_claim("2. passage 3 states that dogs are allowed.") == "Dogs are allowed."


def test_meta_sentences():
    assert is_meta("Unable to answer based on given passages.")
    assert is_meta("The passages do not mention parking.")
    assert not is_meta("Parking is free.")


def test_evidence_is_the_closest_sentence():
    passages = ["Dogs are allowed. Cats are not.", "The hall seats 120 people."]
    assert rank_evidence("The hall seats 90 people.", passages, 1) == [(1, "The hall seats 120 people.")]
