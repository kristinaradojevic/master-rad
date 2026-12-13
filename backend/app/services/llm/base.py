from abc import ABC, abstractmethod

from ...schemas import VerdictInput


class LLMProvider(ABC):
    """Common interface so models from different vendors can be swapped
    and compared side-by-side in the thesis experiments."""

    provider_name: str

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate the verdict text for the given prompts."""
        raise NotImplementedError

    def generate_verdict(
        self, data: VerdictInput, system_prompt: str, user_prompt: str
    ) -> str:
        """A whole verdict for one case. By default one call writes all of
        it; providers that assemble parts from the input override this."""
        return self.generate(system_prompt, user_prompt)
