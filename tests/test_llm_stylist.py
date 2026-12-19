import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from src.agents.stylist import LLMStylist, format_evidence, parse_answer
from src.knowledge_graph.retriever import EvidencePath

EVIDENCE = [
    EvidencePath("R01", "COMPLEMENTS", "Colour:navy", "Colour:white",
                 ("Colour:navy", "Colour:white"), 1, 0.9, "none", "Navy and white.", "itten"),
    EvidencePath("R04", "CLASHES_WITH", "Colour:navy", "Colour:black",
                 ("Colour:navy", "Colour:black"), 1, 0.7, "none", "Not with black.", "dress_code"),
]


def reply(suggestions):
    return json.dumps({"summary": "Navy ideas.", "suggestions": suggestions})


def test_evidence_is_listed_with_ids_and_relations():
    text = format_evidence(EVIDENCE)
    assert "R01: navy goes with white. Navy and white." in text
    assert "R04: navy clashes with black." in text


def test_llm_answer_is_parsed_into_cited_suggestions():
    llm = FakeListChatModel(responses=[reply([{"text": "Wear white.", "rule_ids": ["R01"]}])])
    answer = LLMStylist(llm, "fake").write("navy?", EVIDENCE)
    assert answer.summary == "Navy ideas."
    assert answer.suggestions[0].rule_ids == ["R01"]
    assert answer.stylist == "fake"


def test_feedback_is_sent_back_to_the_model():
    class Recorder:
        def __init__(self):
            self.seen = []

        def invoke(self, messages):
            self.seen.append(messages)
            return AIMessage(content=reply([]))

    llm = Recorder()
    LLMStylist(llm, "fake").write("navy?", EVIDENCE, feedback="cite only ['R01']")
    assert "previous answer was rejected: cite only ['R01']" in llm.seen[0][1][1]


def test_unreadable_output_becomes_an_empty_answer():
    assert parse_answer("Sure! Navy is great.", "fake").suggestions == []
    assert parse_answer("{not json", "fake").suggestions == []


def test_json_inside_prose_is_still_read_and_capped():
    rows = [{"text": f"tip {i}", "rule_ids": ["R01"]} for i in range(6)]
    answer = parse_answer("Here you go:\n" + reply(rows) + "\nEnjoy", "fake")
    assert len(answer.suggestions) == 4


def test_ollama_stylist_caps_output_and_time():
    from src.agents.stylist import MAX_OUTPUT_TOKENS, ollama_stylist

    stylist = ollama_stylist("some-model")
    assert stylist.name == "ollama:some-model"
    assert stylist.llm.num_predict == MAX_OUTPUT_TOKENS
    assert stylist.llm.format == "json"
