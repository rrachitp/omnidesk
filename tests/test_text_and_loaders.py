import numpy as np
from PIL import Image

from omnidesk.core.audio import fmt_time, parse_transcript, windows
from omnidesk.core.engine import expand, modality_of
from omnidesk.core.images import color_name, describe, dominant_colors
from omnidesk.core.text import BM25, HashingEmbedder, best_sentences, chunk_text, stem, terms


def test_stem_and_terms():
    assert stem("receipts") == "receipt" and stem("batteries") == "battery" and stem("glass") == "glass"
    assert "the" not in terms("The meetings")
    assert "meeting" in terms("The meetings")


def test_bm25_ranks_the_matching_doc_first():
    bm = BM25(["the cat sat on the mat", "flour prices rise next year", "a dog in the park"])
    assert int(np.argmax(bm.scores("flour price"))) == 1


def test_hashing_embedder_is_normalised_and_fuzzy():
    e = HashingEmbedder()
    v = e.embed(["temperature sensor", "temperature sensors", "summer festival"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_chunk_text_respects_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, size=500, overlap=80)
    assert len(chunks) > 3 and all(len(c) < 800 for c in chunks)


def test_best_sentences():
    t = "The rent is $2,850. The roof is the landlord's job. Pets are allowed."
    assert "2,850" in best_sentences(t, "how much is the rent", 1)


def test_parse_vtt_with_speakers_and_srt_with_prefix():
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:04.500\n<v Maya>Hello there.\n\n00:01:02.000 --> 00:01:05.000\n<v Tom>Hi!\n"
    segs = parse_transcript(vtt)
    assert [(s.speaker, s.text) for s in segs] == [("Maya", "Hello there."), ("Tom", "Hi!")]
    assert segs[1].start == 62.0
    srt = "1\n00:00:01,000 --> 00:00:02,000\nRaj: Prices go up.\n\n2\n00:00:03,000 --> 00:00:04,000\nNo speaker here\n"
    s2 = parse_transcript(srt)
    assert s2[0].speaker == "Raj" and s2[1].speaker == "" and s2[0].text == "Prices go up."
    w = windows(segs, seconds=30)
    assert len(w) == 2 and "Maya: Hello there." in w[0][2]
    assert fmt_time(62) == "01:02" and fmt_time(3725) == "1:02:05"


def test_colours():
    assert color_name((220, 30, 30)) == "red"
    assert color_name((30, 90, 220)) == "blue"
    assert color_name((250, 250, 250)) == "white"
    assert color_name((128, 128, 128)) == "gray"
    img = Image.new("RGB", (50, 50), (30, 160, 60))
    assert dominant_colors(img)[0][0] == "green"


def test_describe_uses_sidecar_caption(tmp_path):
    p = tmp_path / "pic.png"
    Image.new("RGB", (40, 20), (250, 140, 20)).save(p)
    (tmp_path / "pic.png.txt").write_text("Sunset over the lake", encoding="utf-8")
    text, meta = describe(p, use_ocr=False)
    assert "Sunset over the lake" in text and meta["orientation"] == "landscape"
    assert "orange" in text


def test_expand_skips_sidecars(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "a.png.txt").write_text("caption")
    (tmp_path / "call.mp3").write_bytes(b"x")
    (tmp_path / "call.vtt").write_text("WEBVTT")
    (tmp_path / "notes.txt").write_text("hello")
    names = sorted(p.name for p in expand([tmp_path]))
    assert names == ["a.png", "call.mp3", "notes.txt"]
    assert modality_of(tmp_path / "x.vtt") == "audio" and modality_of(tmp_path / "x.zip") is None
