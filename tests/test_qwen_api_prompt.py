"""Pure-string tests for the official one-shot prompt construction. No network."""

from src.data.schema import Chunk
from src.generation.qwen_api import QwenAPIGenerator, _build_passage


def test_build_passage_numbers_sentences():
    ctx = "Hello world. Foo bar. Baz quux."
    out = _build_passage(ctx)
    assert "<C0>" in out
    assert "<C1>" in out
    assert "<C2>" in out
    # No content lost
    assert "Hello world" in out
    assert "Baz quux" in out


def test_build_prompt_contains_official_template_markers():
    g = QwenAPIGenerator()
    prompt = g.build_prompt("What is X?", "Sentence A. Sentence B.")
    # Five canonical sections from one_shot_prompt.txt
    for marker in (
        "[Document Start]",
        "[Document End]",
        "[Question]",
        "[Remind]",
        "[Answer with Citations]",
    ):
        assert marker in prompt, f"missing {marker}"
    # In-context demo signature
    assert "PSR B1620 b" in prompt
    # Question substituted
    assert "What is X?" in prompt
    # Context numbered
    assert "<C0>" in prompt


def test_generate_substitutes_chunks_as_context(monkeypatch):
    """Capture the outgoing prompt to verify chunks are concatenated as ctx."""
    captured = {}

    class _FakeResp:
        class _Choice:
            class _Msg:
                content = "<statement>ok<cite>[0-0]</cite></statement>"

            message = _Msg()

        choices = [_Choice()]
        usage = None

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        class chat:  # noqa: N801
            class completions:  # noqa: N801
                @staticmethod
                def create(model, messages, temperature, max_tokens):
                    captured["prompt"] = messages[0]["content"]
                    captured["model"] = model
                    captured["temperature"] = temperature
                    captured["max_tokens"] = max_tokens
                    return _FakeResp()

    monkeypatch.setenv("YUNWU_API_KEY", "dummy")
    monkeypatch.setattr("openai.OpenAI", _FakeClient)

    g = QwenAPIGenerator()
    out = g.generate(
        "Question?",
        [
            Chunk(chunk_id="a", doc_id="d", text="Alpha sent. "),
            Chunk(chunk_id="b", doc_id="d", text="Beta sent."),
        ],
    )
    assert out.startswith("<statement>")
    assert "Alpha sent" in captured["prompt"]
    assert "Beta sent" in captured["prompt"]
    assert "Question?" in captured["prompt"]
    assert captured["temperature"] == 1.0
    assert captured["max_tokens"] == 1024
