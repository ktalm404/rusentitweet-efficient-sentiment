from src.text import normalize_tweet


def test_normalize_preserves_hashtag_and_replaces_identifiers():
    value = normalize_tweet(" @user Это ужас! #провал https://example.org/x ")
    assert "__USER__" in value
    assert "__URL__" in value
    assert "#провал" in value
    assert "ужас" in value
