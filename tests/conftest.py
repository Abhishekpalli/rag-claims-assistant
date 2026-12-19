from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

ROOT = Path(__file__).resolve().parents[1]


class StructuredFake(GenericFakeChatModel):
    """Fake model whose with_structured_output returns queued Pydantic objects in order."""
    outputs: list = []

    def with_structured_output(self, schema, **kw):
        outs = self.outputs

        class _S:
            def invoke(self, _):
                return outs.pop(0)
        return _S()


@pytest.fixture
def fake_llm():
    def make(*outputs):
        m = StructuredFake(messages=iter([]))
        m.outputs = list(outputs)
        return m
    return make


@pytest.fixture(scope="session")
def index():
    from app.rag.index import Index
    return Index.build(ROOT / "docs")
