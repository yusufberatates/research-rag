import json

import pytest

from research_rag import pipeline
from research_rag.classifier import relevance, taxonomy
from research_rag.indexing import add_paper_to_index, indexed_paths, retag_paper
from research_rag.storage import write_json

OLD, NEW = ("optics", "lenses", "general"), ("radar", "arrays", "general")


def quiet(*_):
    pass


def leaf(descriptor="d", ids=()):
    return {"descriptor": descriptor, "paper_ids": list(ids)}


def tree(**leaves):
    """tree(optics={"lenses": {"general": [...]}}) with every descriptor set."""
    return {"fields": {f: {"descriptor": "d", "subfields": {
        s: {"descriptor": "d", "subsubfields": {ss: leaf(ids=ids) for ss, ids in sss.items()}}
        for s, sss in subs.items()}} for f, subs in leaves.items()}}


def make_pdf(path, text="Hello optics world, this page has real text."):
    import fitz

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_rerunning_extract_keeps_the_classification(lib):
    make_pdf(lib.papers_dir / "t" / "raw" / "p1.pdf")
    assert pipeline.extract_topic("t", quiet) == 1
    path = lib.papers_dir / "t" / "extracted" / "p1.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**record, "field": "optics", "summary": "s"})
    assert pipeline.extract_topic("t", quiet) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["field"] == "optics"


def test_damaged_pdf_does_not_stop_the_topic(lib):
    bad = lib.papers_dir / "t" / "raw" / "a_bad.pdf"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"%PDF-garbage")
    make_pdf(lib.papers_dir / "t" / "raw" / "b_good.pdf")
    assert pipeline.extract_topic("t", quiet) == 1


def test_reclassified_paper_leaves_its_old_leaf(lib, add_record, monkeypatch):
    write_json(lib.taxonomy_path, tree(optics={"lenses": {"general": ["p1"]}},
                                       radar={"arrays": {"general": []}}))
    replies = iter(["radar", "arrays", "general"])
    monkeypatch.setattr(taxonomy, "generate", lambda *a, **k: next(replies))
    result = taxonomy.classify_paper(add_record("p1"), "summary")
    assert (result["field"], result["tier"]) == ("radar", 2)
    assert taxonomy.paper_paths() == {"p1": NEW}


def test_main_field_choice_sees_the_sorting_rule(lib, add_record, monkeypatch):
    """It stands at the end of each seeded descriptor; without it phi4-mini did much worse."""
    from research_rag.classifier.seed_taxonomy import SEED_FIELDS

    fields = {name: {"descriptor": text, "subfields": {}} for name, text in SEED_FIELDS.items()}
    write_json(lib.taxonomy_path, {"fields": fields})
    prompts = []
    monkeypatch.setattr(taxonomy, "generate", lambda p, **k: prompts.append(p) or "quantum_lidar")
    taxonomy.classify_paper(add_record("p1"), "summary")
    for text in SEED_FIELDS.values():
        assert " ".join(text.split()) in " ".join(prompts[0].split())


def test_main_fields_are_never_merged(lib, monkeypatch):
    write_json(lib.taxonomy_path, tree(optics={"lenses": {"general": ["p1"]}},
                                       radar={"arrays": {"general": ["p2"]}}))
    monkeypatch.setattr(taxonomy, "generate", lambda *a, **k: "group: optics, radar")
    taxonomy.consolidate_taxonomy()
    assert set(taxonomy.load_taxonomy()["fields"]) == {"optics", "radar"}


def test_fetching_never_moves_papers_filed_earlier(lib, monkeypatch):
    """One new paper once moved 61 others: the model re-judged the whole tree."""
    before = {"lenses": {"general": ["p1"]}, "mirrors": {"general": ["p2"]}}
    write_json(lib.taxonomy_path, tree(optics=before))
    known = taxonomy.node_paths()
    monkeypatch.setattr(taxonomy, "generate", lambda *a, **k: pytest.fail("nothing new to check"))
    taxonomy.consolidate_taxonomy(known)

    write_json(lib.taxonomy_path, tree(optics={**before, "lens_design": {"general": ["p3"]}}))
    monkeypatch.setattr(taxonomy, "generate", lambda *a, **k: "group: lens_design, mirrors, lenses")
    taxonomy.consolidate_taxonomy(known)
    paths = taxonomy.paper_paths()
    assert paths["p1"] == ("optics", "lenses", "general")
    assert paths["p2"] == ("optics", "mirrors", "general")
    assert paths["p3"] in (paths["p1"], paths["p2"])


def test_punctuation_is_not_a_field_name(lib, monkeypatch):
    monkeypatch.setattr(relevance, "generate", lambda *a, **k: "RELEVANT: yes\nFIELD: **")
    assert relevance.judge_relevance("t", "a") == (True, None)


def test_long_author_list_can_be_indexed(store, add_record):
    record = add_record("p1", authors=[f"Firstname{i} Lastname{i}" for i in range(900)])
    add_paper_to_index(record, *OLD)
    assert indexed_paths() == {"p1": {OLD}}


def test_retag_moves_chunks_for_filters_and_for_citations(store, add_record):
    from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

    from research_rag.indexing import get_index

    record = add_record("p1")
    add_paper_to_index(record, *OLD)
    add_paper_to_index(add_record("p2"), *OLD)
    assert retag_paper(record, *NEW) >= 1
    assert indexed_paths() == {"p1": {NEW}, "p2": {OLD}}
    hits = get_index().as_retriever(filters=MetadataFilters(
        filters=[ExactMatchFilter(key="field", value="radar")])).retrieve("q")
    assert {(h.node.metadata["paper_id"], h.node.metadata["subfield"]) for h in hits} == {("p1", "arrays")}
    assert retag_paper({"paper_id": "absent"}, *NEW) == 0


def test_sync_repairs_tree_and_index(store, lib, add_record):
    write_json(lib.taxonomy_path, tree(optics={"lenses": {"general": ["p1", "p2"]}},
                                       radar={"arrays": {"general": ["p1"]}}))
    add_paper_to_index(add_record("p1", path=NEW), *OLD)
    add_paper_to_index(add_record("p2", path=OLD), *OLD)
    first = pipeline.sync_with_records(quiet)
    assert (first["papers"], first["tree_fixed"], first["index_fixed"]) == (2, 1, 1)
    assert taxonomy.paper_paths() == {"p1": NEW, "p2": OLD}
    assert indexed_paths() == {"p1": {NEW}, "p2": {OLD}}
    again = pipeline.sync_with_records(quiet)
    assert (again["tree_fixed"], again["index_fixed"]) == (0, 0)


def test_index_stage_moves_stale_chunks_and_skips_unclassified(store, add_record):
    add_paper_to_index(add_record("p1", path=NEW), *OLD)
    add_record("p2", field=None)
    assert pipeline.index_topic("t", quiet) == 0
    assert indexed_paths() == {"p1": {NEW}}


def test_consolidation_updates_records_and_index(store, lib, add_record, monkeypatch):
    write_json(lib.taxonomy_path, tree(
        optics={"lenses": {"general": ["p1"]}, "lens_design": {"general": ["p2"]}}))
    add_paper_to_index(add_record("p1", path=("optics", "lenses", "general")), "optics", "lenses", "general")
    add_paper_to_index(add_record("p2", path=("optics", "lens_design", "general")), "optics", "lens_design", "general")
    monkeypatch.setattr(taxonomy, "generate", lambda p, **k: "group: lenses, lens_design")
    assert pipeline.consolidate_and_retag(quiet)["retagged"] == 1
    assert len({p for paths in indexed_paths().values() for p in paths}) == 1


def test_interrupted_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "taxonomy.json"
    write_json(path, {"ok": 1})
    with pytest.raises(TypeError):
        write_json(path, {"bad": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": 1}
