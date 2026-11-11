import app as decode_app


def test_glossary_finds_relevant_term(fresh_collection):
    context = decode_app.retrieve_context(
        "sign in with Google without sharing my password", n_results=2
    )
    assert "[OAuth]" in context


def test_uploads_are_isolated(fresh_collection):
    doc_a = decode_app.add_document_chunks(
        ["Our deployment tool is called ZEBRAFLUX and it pushes builds to production."],
        source="a.pdf",
    )
    doc_b = decode_app.add_document_chunks(
        ["The deployment tool pushes builds to production every night.",
         "Builds are tested before they are deployed."],
        source="b.pdf",
    )

    context = decode_app.retrieve_context(
        "What is the deployment tool called? ZEBRAFLUX", doc_chunks_ids=doc_b, n_results=5
    )

    assert "ZEBRAFLUX" not in context
    assert "deployment tool" in context  # B's own chunks were found
    assert doc_a  # sanity: A really was stored in the same collection


def test_retrieval_finds_fact_in_uploaded_doc(fresh_collection):
    paragraphs = [
        "Our office is open Monday to Friday and the cafeteria serves lunch at noon.",
        "The marketing team publishes a newsletter every month with product highlights.",
        "When a request to the payment service fails, the client waits and tries again. "
        "The retry limit is 7 attempts, after which the error is shown to the user.",
        "Employees can book meeting rooms through the internal calendar system.",
        "The company picnic is held every summer in the park near headquarters.",
    ]
    ids = decode_app.add_document_chunks(paragraphs, source="handbook.pdf")

    context = decode_app.retrieve_context(
        "How many times will the client retry a failed request?", doc_chunks_ids=ids, n_results=1
    )

    assert "7 attempts" in context


def test_chunk_text_overlap_and_edges():
    assert decode_app.chunk_text("") == []
    assert len(decode_app.chunk_text("just a few words here")) == 1

    words = [f"w{i}" for i in range(500)]
    chunks = decode_app.chunk_text(" ".join(words), chunk_size=200, overlap=40)

    assert len(chunks) > 1
    for first, second in zip(chunks, chunks[1:]):
        assert first.split()[-40:] == second.split()[:40]  # exactly 40 shared words...
        assert first.split()[-41:] != second.split()[:41]  # ...not more
    assert chunks[-1].split()[-1] == "w499"  # nothing lost at the end


def test_retrieve_with_no_matches_returns_empty(fresh_collection):
    assert decode_app.retrieve_context("anything", doc_chunks_ids=["does_not_exist"]) == ""
    assert decode_app.retrieve_context("anything", doc_chunks_ids=[]) == ""
