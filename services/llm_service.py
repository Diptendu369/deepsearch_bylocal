from llama_cpp import Llama

class LLMService:
    def __init__(self, model_path: str = "models/7B/llama-7b.ggmlv3.q4_0.bin"):
        self.llm = Llama(model_path=model_path)

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        response = self.llm(
            prompt,
            max_tokens=max_tokens,
            stop=["</s>"]
        )
        return response["choices"][0]["text"].strip()
