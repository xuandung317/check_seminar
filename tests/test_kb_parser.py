"""Test tách cây Điều → Khoản → Điểm (`src/kb/parser.py`) trên các Điều thật trong `tests/fixtures/kb_samples.json`.

Kỳ vọng ghi tường minh, đọc bằng mắt từ nguyên văn (legal-context #1).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.kb.config import load_kb_config
from src.kb.parser import LineKind, classify_line, make_chunk_id, parse_article
from src.kb.schemas import LawMeta

FIXTURE = Path(__file__).parent / "fixtures" / "kb_samples.json"


@pytest.fixture(scope="module")
def samples() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _article(samples: dict, law_id: str, article_id: str) -> dict:
    for law in samples["corpus"]:
        if law["law_id"] == law_id:
            for art in law["articles"]:
                if art["article_id"] == article_id:
                    return art
    raise AssertionError(f"Fixture thiếu {law_id} Điều {article_id}")


def _meta(samples: dict, law_id: str) -> LawMeta:
    row = next(r for r in samples["legend"] if r["title"] == law_id)
    doc_type = None if row["doc_type"] == "<unk>" else row["doc_type"]
    return LawMeta(year=int(row["year"]), doc_type=doc_type, dept=[row["dept"].strip("[]'")])


def _parse(samples: dict, law_id: str, article_id: str):
    return parse_article(law_id, _article(samples, law_id, article_id), _meta(samples, law_id))


def _shape(chunks) -> list[tuple]:
    return [(c.kind, c.clause_no, c.point_label) for c in chunks]


def _all_articles(samples: dict):
    for law in samples["corpus"]:
        for art in law["articles"]:
            yield law["law_id"], art


# ---------- classify_line ----------

@pytest.mark.parametrize("line, kind, label", [
    ("1. Phạt tiền từ 500.000 đồng", LineKind.CLAUSE, "1"),
    ("12. Biện pháp khắc phục hậu quả:", LineKind.CLAUSE, "12"),
    ("a) Tịch thu tang vật", LineKind.POINT, "a"),
    ("đ) Trục xuất", LineKind.POINT, "đ"),
    ("“Điều 15. Điều kiện kinh doanh phân bón", LineKind.QUOTE, None),
    ('"Điều 3. Nguyên tắc', LineKind.QUOTE, None),
    ("", LineKind.BLANK, None),
    ("   ", LineKind.BLANK, None),
    ("- Khởi động chung.", LineKind.SUB, None),
    ("+ Thả lỏng", LineKind.SUB, None),
    ("b.1) Hóa đơn thương mại", LineKind.SUB, None),
    ("1.1. Quy định chung", LineKind.SUB, None),
    ("Việc khai giá chính thức thực hiện theo quy định", LineKind.OTHER, None),
    ("2017. năm", LineKind.OTHER, None),
    ("1.Thông tin, số liệu trên chứng từ kế toán", LineKind.CLAUSE, "1"),  # D3: thiếu dấu cách
    ("2.", LineKind.CLAUSE, "2"),                                         # D3: dòng chỉ có số Khoản
    ("3.000.000 đồng đối với cá nhân", LineKind.OTHER, None),
])
def test_classify_line(line: str, kind: LineKind, label: str | None) -> None:
    assert classify_line(line) == (kind, label)


# ---------- parse_article: kỳ vọng từng Điều mẫu ----------

def test_clause_with_points_96_2020_d10(samples) -> None:
    chunks = _parse(samples, "96/2020/nđ-cp", "10")
    assert _shape(chunks) == (
        [("clause", n, None) for n in range(1, 9)]
        + [("point", 8, "a"), ("point", 8, "b"), ("clause", 9, None)]
    )
    by_id = {c.chunk_id: c for c in chunks}
    pa = by_id["96/2020/nđ-cp::d10::k8::pa"]
    assert pa.parent_id == "96/2020/nđ-cp::d10::k8"
    assert by_id["96/2020/nđ-cp::d10::k8"].text == "8. Hình thức xử phạt bổ sung:"
    assert by_id["96/2020/nđ-cp::d10::k1"].parent_id is None
    assert "500.000 đồng đến 1.000.000 đồng" in by_id["96/2020/nđ-cp::d10::k1"].text
    assert [c.order for c in chunks] == list(range(11))
    assert {c.article_n_chunks for c in chunks} == {11}


def test_article_lead_not_a_clause_01_2010_d4(samples) -> None:
    chunks = _parse(samples, "01/2010/tt-bng", "4")
    assert _shape(chunks) == [("article_lead", None, None)] + [("clause", n, None) for n in range(1, 5)]
    lead = chunks[0]
    assert lead.chunk_id == "01/2010/tt-bng::d4"
    assert lead.text.startswith("Cơ quan đại diện sử dụng biểu tượng quốc gia")
    assert lead.text.endswith("các nguyên tắc sau đây:")
    assert all(c.parent_id == "01/2010/tt-bng::d4" for c in chunks[1:])
    assert chunks[1].text.startswith("1. Phù hợp với chức năng")


def test_plain_clauses_100_2019_d78(samples) -> None:
    chunks = _parse(samples, "100/2019/nđ-cp", "78")
    assert _shape(chunks) == [("clause", 1, None), ("clause", 2, None), ("clause", 3, None)]
    assert "gấp 02 lần" in chunks[1].text


def test_article_without_clause_04_2015_d5(samples) -> None:
    art = _article(samples, "04/2015/tt-bxd", "5")
    chunks = _parse(samples, "04/2015/tt-bxd", "5")
    assert _shape(chunks) == [("article_lead", None, None)]
    assert chunks[0].text == art["text"]
    assert chunks[0].parent_id is None


def test_sub_points_and_trailing_prose_69_2016_d41(samples) -> None:
    chunks = _parse(samples, "69/2016/tt-btc", "41")
    assert _shape(chunks) == [("clause", 1, None), ("clause", 2, None), ("point", 2, "a"), ("point", 2, "b")]
    pa, pb = chunks[2], chunks[3]
    assert pa.text.splitlines()[1].startswith("Việc khai giá chính thức")
    assert pb.text.splitlines()[1].startswith("b.1) Hóa đơn thương mại")
    assert pb.text.splitlines()[2].startswith("b.2) Thông báo kết quả giám định")
    assert pa.parent_id == pb.parent_id == "69/2016/tt-btc::d41::k2"


def test_dash_lines_stay_in_point_53_2008_d15(samples) -> None:
    chunks = _parse(samples, "53/2008/qđ-bgdđt", "15")
    assert _shape(chunks) == [
        ("article_lead", None, None), ("clause", 1, None), ("clause", 2, None),
        ("point", 2, "a"), ("point", 2, "b"),
    ]
    pb = chunks[4]
    assert [ln[:2] for ln in pb.text.splitlines()[1:]] == ["- ", "- ", "- "]
    assert chunks[2].parent_id == "53/2008/qđ-bgdđt::d15"


def test_quote_line_never_opens_chunk_77_2016_d18(samples) -> None:
    chunks = _parse(samples, "77/2016/nđ-cp", "18")
    assert _shape(chunks) == [("article_lead", None, None), ("clause", 8, None)]
    assert chunks[0].text.startswith("“Điều 15. Điều kiện kinh doanh phân bón")


def test_irregular_numbering_58_2010_d42(samples) -> None:
    chunks = _parse(samples, "58/2010/qh12", "42")
    assert _shape(chunks) == [("clause", 1, None), ("clause", 1, None), ("clause", 2, None),
                              ("clause", 3, None), ("clause", 4, None)]
    assert [c.chunk_id for c in chunks] == [
        "58/2010/qh12::d42::k1::o0", "58/2010/qh12::d42::k1::o1",
        "58/2010/qh12::d42::k2", "58/2010/qh12::d42::k3", "58/2010/qh12::d42::k4",
    ]
    assert all(c.doc_type is None for c in chunks)  # legend ghi <unk> (Q10)


def test_point_without_clause_111_2017_d1(samples) -> None:
    chunks = _parse(samples, "111/2017/tt-btc", "1")
    assert _shape(chunks) == [("point", None, "c")]
    assert chunks[0].chunk_id == "111/2017/tt-btc::d1::pc"
    assert chunks[0].parent_id is None


def test_empty_article_has_no_chunk(samples) -> None:
    assert _parse(samples, "01/2014/tt-bgdđt", "1") == []


# ---------- D3: Khoản viết thiếu dấu cách hoặc số Khoản nằm riêng một dòng (nguyên văn corpus) ----------

_META_D3 = LawMeta(year=2003, doc_type=None, dept=[])


def test_clause_without_space_03_2003_d22() -> None:
    art = {"article_id": "22", "title": "Điều 22. Quản lý, sử dụng chứng từ kế toán",
           "text": "1.Thông tin, số liệu trên chứng từ kế toán là căn cứ để ghi sổ kế toán.\n"
                   "2. Chứng từ kế toán phải được sắp xếp theo nội dung kinh tế, theo trình tự thời gian "
                   "và bảo quản an toàn theo quy định của pháp luật."}
    chunks = parse_article("03/2003/qh11", art, _META_D3)
    assert [c.chunk_id for c in chunks] == ["03/2003/qh11::d22::k1", "03/2003/qh11::d22::k2"]
    assert chunks[0].kind == "clause" and chunks[0].text.startswith("1.Thông tin")


def test_bare_clause_number_line_08_2019_d6() -> None:
    art = {"article_id": "6", "title": "Điều 6. Định mức cho hoạt động trực tiếp",
           "text": "1. Định mức cho hoạt động trực tiếp lập quy hoạch tổng thể quốc gia được quy định "
                   "tại Phụ lục III của Thông tư này.\n2.\nĐịnh mức cho hoạt động trực tiếp lập quy hoạch "
                   "không gian biển quốc gia được quy định tại Phụ lục IV của Thông tư này.\n"
                   "3. Định mức cho hoạt động trực tiếp lập quy hoạch sử dụng đất quốc gia được quy định "
                   "tại Phụ lục V của Thông tư này."}
    by_id = {c.chunk_id: c for c in parse_article("08/2019/tt-bkhđt", art, _META_D3)}
    assert list(by_id) == ["08/2019/tt-bkhđt::d6::k1", "08/2019/tt-bkhđt::d6::k2", "08/2019/tt-bkhđt::d6::k3"]
    assert "Phụ lục IV" not in by_id["08/2019/tt-bkhđt::d6::k1"].text
    assert by_id["08/2019/tt-bkhđt::d6::k2"].text.startswith("2.\nĐịnh mức")
    assert "Phụ lục IV" in by_id["08/2019/tt-bkhđt::d6::k2"].text


# ---------- bất biến trên mọi mẫu ----------

def test_roundtrip_equals_source_for_all_samples(samples) -> None:
    for law_id, art in _all_articles(samples):
        chunks = parse_article(law_id, art, _meta(samples, law_id))
        joined = "\n".join(c.text for c in sorted(chunks, key=lambda c: c.order))
        expected = "\n".join(ln.strip() for ln in art["text"].split("\n")).strip()
        assert joined == expected, f"{law_id} Điều {art['article_id']}"


def test_chunk_ids_unique_and_counts_correct(samples) -> None:
    ids: list[str] = []
    for law_id, art in _all_articles(samples):
        chunks = parse_article(law_id, art, _meta(samples, law_id))
        ids += [c.chunk_id for c in chunks]
        assert all(c.article_n_chunks == len(chunks) for c in chunks)
        assert all(c.article_title == art["title"] for c in chunks)
    assert len(ids) == len(set(ids))


def test_parse_article_rejects_missing_fields(samples) -> None:
    from src.kb.schemas import KBError

    meta = _meta(samples, "96/2020/nđ-cp")
    with pytest.raises(KBError):
        parse_article("96/2020/nđ-cp", {"title": "x", "text": "1. a"}, meta)
    with pytest.raises(KBError):
        parse_article("96/2020/nđ-cp", {"article_id": "1", "title": "x"}, meta)


def test_make_chunk_id() -> None:
    assert make_chunk_id("100/2019/nđ-cp", "5", 1, "a", order=2, collide=False) == "100/2019/nđ-cp::d5::k1::pa"
    assert make_chunk_id("100/2019/nđ-cp", "5", None, None, order=0, collide=False) == "100/2019/nđ-cp::d5"
    assert make_chunk_id("100/2019/nđ-cp", "5", 1, None, order=3, collide=True) == "100/2019/nđ-cp::d5::k1::o3"


# ---------- load_kb_config ----------

def _write_cfg(tmp_path: Path, kb: dict) -> Path:
    import yaml

    p = tmp_path / "kb.yaml"
    p.write_text(yaml.safe_dump({"kb": kb}, allow_unicode=True), encoding="utf-8")
    return p


def _valid_kb(tmp_path: Path) -> dict:
    for name in ("corpus.json", "legend.csv"):
        (tmp_path / name).write_text("[]", encoding="utf-8")
    return {"kb_version": "kb_test", "source_json": str(tmp_path / "corpus.json"),
            "legend_csv": str(tmp_path / "legend.csv"), "header_fields": ["law_id", "article_title"]}


def test_load_kb_config_ok(tmp_path: Path) -> None:
    cfg = load_kb_config(_write_cfg(tmp_path, _valid_kb(tmp_path)))
    assert cfg.kb_version == "kb_test"
    assert cfg.source_json == tmp_path / "corpus.json"
    assert cfg.header_fields == ["law_id", "article_title"]


def test_load_kb_config_missing_key(tmp_path: Path) -> None:
    kb = _valid_kb(tmp_path)
    del kb["kb_version"]
    with pytest.raises(KeyError, match="kb_version"):
        load_kb_config(_write_cfg(tmp_path, kb))


def test_load_kb_config_bad_path(tmp_path: Path) -> None:
    kb = _valid_kb(tmp_path)
    kb["source_json"] = str(tmp_path / "khong_co.json")
    with pytest.raises(FileNotFoundError, match="khong_co.json"):
        load_kb_config(_write_cfg(tmp_path, kb))


def test_repo_config_loads() -> None:
    cfg = load_kb_config(Path(__file__).resolve().parents[1] / "configs" / "kb_v3.yaml")
    assert cfg.kb_version == "kb_v3"
