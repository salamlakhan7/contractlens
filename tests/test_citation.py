from contractlens.generation.citation_check import CITE, parse_reply, quote_tier


def test_fullwidth_and_square_citations_are_parsed():
    assert CITE.findall("see \u30102\u3011 and [3]") == ["2", "3"]


def test_exact_quote_with_nonbreaking_hyphen_is_tier_1():
    passages = ["a non-exclusive license here"]
    assert quote_tier('"non\u2011exclusive license" [1]', passages) == 1


def test_ellipsis_joined_fragments_are_tier_2():
    passages = ["first part of the text and then second part ends"]
    assert quote_tier('"first part ... second part" [1]', passages) == 2


def test_invented_quote_and_none_are_tier_3():
    passages = ["the real passage"]
    assert quote_tier('"a sentence that is not there" [1]', passages) == 3
    assert quote_tier("none", passages) == 3


def test_parse_reply_found_and_not_found():
    raw = 'VERDICT: FOUND\nANSWER: yes [2]\nQUOTE: "x" [2]'
    assert parse_reply(raw, 5) == ("FOUND", [2])
    assert parse_reply("VERDICT: NOT_FOUND\nANSWER: no", 5) == ("NOT_FOUND", [])
    assert parse_reply("no verdict here", 5)[0] == "UNPARSED"