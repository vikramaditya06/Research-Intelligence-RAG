import re

from app.ingestion.chunker import chunk_pages


def test_child_chunks_keep_page_ranges_and_parents():
    pages = [
        {"page": 1, "text": "INTRODUCTION\nThis is the first sentence. This is the second sentence."},
        {"page": 2, "text": "This is the third sentence. This is the fourth sentence."},
    ]
    parents, children = chunk_pages(pages, parent_size=1000, child_size=70, overlap=10)
    assert parents
    assert children
    assert all(c.parent_id in {p.id for p in parents} for c in children)
    assert all(c.page_start <= c.page_end for c in children)
    assert any(c.page_start == 2 or c.page_end == 2 for c in children)


def test_sentence_chunking_has_real_overlap_when_boundary_allows_it():
    pages = [{"page": 1, "text": "METHODS\n" + "First sentence with enough useful words. " + "Second sentence with enough useful words. " + "Third sentence with enough useful words. " + "Fourth sentence with enough useful words."}]
    _, children = chunk_pages(pages, parent_size=1000, child_size=90, overlap=20)
    assert len(children) >= 2
    texts = [c.text for c in children]
    for a, b in zip(texts, texts[1:]):
        shared = set(a.split()) & set(b.split())
        assert len(shared) >= 4


def test_long_sentences_split_on_word_boundaries():
    pages = [{"page": 1, "text": "METHODS\n" + ("word " * 500) + "."}]
    parents, children = chunk_pages(pages, parent_size=300, child_size=150, overlap=20)
    assert parents and children
    assert all(len(c.text) <= 150 or " " not in c.text for c in children)
    assert all(c.text == c.text.strip() for c in children)


def test_numbered_qa_records_are_split_into_individual_question_answer_chunks():
    answer = (
        "This answer explains the concept with a concrete example and describes "
        "why it matters in an object-oriented program."
    )
    text = " ".join(
        f"Question {number}: What is concept {number}? Answer: {answer}"
        for number in range(41, 45)
    )
    parents, children = chunk_pages(
        [{"page": 6, "text": text}], parent_size=1800, child_size=900, overlap=80
    )

    assert len(parents) == 4
    assert len(children) == 4
    assert [c.metadata["question_number"] for c in children] == [41, 42, 43, 44]
    assert all(c.metadata["chunking_strategy"] == "question_answer" for c in children)
    assert all(len(re.findall(r"Question\s+\d+", c.text)) == 1 for c in children)
    assert all(c.page_start == 6 and c.page_end == 6 for c in children)


def test_qa_chunk_page_ranges_remain_correct_across_pages():
    pages = [
        {"page": 1, "text": "Question 1: What is encapsulation? Answer: Encapsulation groups data."},
        {"page": 2, "text": "Question 2: What is inheritance? Answer: Inheritance reuses behavior."},
    ]
    parents, children = chunk_pages(pages, parent_size=1000, child_size=900, overlap=50)
    by_question = {c.metadata["question_number"]: c for c in children}

    assert by_question[1].page_start == 1
    assert by_question[1].page_end == 1
    assert by_question[2].page_start == 2
    assert by_question[2].page_end == 2
    assert all(c.parent_id in {p.id for p in parents} for c in children)


def test_repeated_placeholder_answer_template_stays_one_question_per_chunk():
    template = (
        "Detailed explanation of concept, examples, and purpose relevant to OOP interview, "
        "such as encapsulation, inheritance, abstraction, or polymorphism, providing clarity "
        "on how it works and its real-world importance. Each answer is roughly 80 words, "
        "summarizing key points concisely for quick revision during interviews."
    )
    source = " ".join(
        f"Question {number} Answer for question {number}. {template}"
        for number in range(42, 47)
    )
    _parents, children = chunk_pages(
        [{"page": 6, "text": source}], parent_size=1800, child_size=900, overlap=120
    )
    assert len(children) == 5
    assert [child.metadata["question_number"] for child in children] == list(range(42, 47))
    assert all(len(re.findall(r"Question\s+\d+", child.text)) == 1 for child in children)


def test_non_qa_research_text_keeps_section_aware_fallback():
    pages = [{"page": 1, "text": "METHODS\nFirst sentence. Second sentence. Third sentence."}]
    _parents, children = chunk_pages(pages, parent_size=1000, child_size=100, overlap=10)
    assert children
    assert all(c.metadata["chunking_strategy"] == "section_aware" for c in children)


def test_missing_question_heading_uses_answer_label_as_boundary_and_trims_dangling_marker():
    answer = "This is a distinct answer with enough explanatory detail to stay together."
    text = (
        f"Question 7 Answer for question 7. {answer} Question &\n"
        f"Answer for question 8. {answer} Question 9 Answer for question 9. {answer}"
    )
    parents, children = chunk_pages(
        [{"page": 1, "text": text}], parent_size=1800, child_size=900, overlap=80
    )

    assert [parent.metadata["question_number"] for parent in parents] == [7, 8, 9]
    assert [child.metadata["question_number"] for child in children] == [7, 8, 9]
    assert "Answer for question 8" not in children[0].text
    assert "Question &" not in children[0].text
    assert "Answer for question 8" in children[1].text


def test_75_question_sequence_survives_one_corrupted_heading_and_missing_final_heading():
    answer = "This is a different answer body for this numbered question."
    records = []
    for number in range(1, 76):
        if number == 8:
            records.append(f"Question & Answer for question {number}. {answer}")
        elif number == 75:
            records.append(f"Answer for question {number}. {answer}")
        else:
            records.append(f"Question {number} Answer for question {number}. {answer}")
    text = "\n".join(records)
    parents, children = chunk_pages(
        [{"page": 1, "text": text}], parent_size=1800, child_size=900, overlap=80
    )

    expected = list(range(1, 76))
    assert [parent.metadata["question_number"] for parent in parents] == expected
    child_numbers = [child.metadata["question_number"] for child in children]
    assert child_numbers == expected
    assert all("Answer for question" in child.text for child in children)
