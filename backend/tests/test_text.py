from app.text import estimate_tokens, sentence_spans, tokenize


def test_tokenize_keeps_latin_words_whole_and_uses_cjk_bigrams():
    assert tokenize("星岚X3耳机很好") == ["星岚", "x3", "耳机", "机很", "很好"]
    assert tokenize("GLM-5.4 is fast, v1.5") == ["glm-5.4", "is", "fast", "v1.5"]
    assert tokenize("猫") == ["猫"]


def test_estimate_tokens_counts_cjk_chars_and_latin_words():
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("") == 0


def test_sentence_spans_cover_the_text_without_gaps():
    for text in ["你好。世界！", "3.5 米长的线。\n第二行内容", "A. B. C", "无标点的一段文字", "  ", ""]:
        spans = sentence_spans(text)
        assert all(a < b for a, b in spans)
        assert "".join(text[a:b] for a, b in spans) == text


def test_sentence_spans_cut_after_cjk_punctuation_and_lines():
    assert sentence_spans("你好。世界！") == [(0, 3), (3, 6)]
    assert sentence_spans("3.5 米") == [(0, 5)]
    assert sentence_spans("第一行\n第二行") == [(0, 4), (4, 7)]
