__all__ = ["LLM", "OpenAILLM"]


def __getattr__(name):
	if name in __all__:
		from .llm import LLM, OpenAILLM

		return {"LLM": LLM, "OpenAILLM": OpenAILLM}[name]
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")