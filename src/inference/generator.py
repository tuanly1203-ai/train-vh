"""RAG-enhanced generation for style-trained model."""

from typing import Optional

import torch


class StyleGenerator:
    """Generate text in a specific author's style using RAG-enhanced prompting."""

    def __init__(
        self,
        model_path: str,
        base_model: str,
        data_dir: str,
        author_id: str,
        embedding_model: str = "BAAI/bge-m3",
    ):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        from ..style.rag import StyleRAG

        self.author_id = author_id

        # Load model
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        base.resize_token_embeddings(len(self.tokenizer))
        self.model = PeftModel.from_pretrained(base, model_path)
        self.model.eval()

        # Load RAG
        print("Loading style RAG...")
        self.rag = StyleRAG(data_dir, embedding_model=embedding_model)
        print("Ready.")

    def generate(
        self,
        prompt: str,
        n_exemplars: int = 3,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        use_rag: bool = True,
    ) -> str:
        """
        Generate text in the author's style.

        Args:
            prompt: The writing prompt or beginning of text.
            n_exemplars: Number of RAG exemplars to include.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            use_rag: Whether to use RAG exemplars.
        """
        # Build context
        parts = [f"<style={self.author_id}>"]

        if use_rag and n_exemplars > 0:
            exemplars = self.rag.retrieve(prompt, top_k=n_exemplars)
            if exemplars:
                system = (
                    f"Bạn là nhà văn viết theo phong cách {self.author_id}.\n\n"
                    f"Dưới đây là các đoạn văn mẫu của tác giả:\n\n"
                    + "\n---\n".join(exemplars)
                    + "\n\nHãy viết theo đúng phong cách này."
                )
                parts.append(system)

        parts.append(prompt)
        full_prompt = "\n\n".join(parts)

        # Generate
        inputs = self.tokenizer(
            full_prompt, return_tensors="pt", truncation=True, max_length=2048
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return generated.strip()

    def generate_continuation(
        self,
        text_beginning: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """Generate a natural continuation of the given text."""
        return self.generate(
            text_beginning,
            n_exemplars=3,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_rag=True,
        )
