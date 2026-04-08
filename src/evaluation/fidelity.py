"""Stage 5: Style Fidelity Evaluation Metrics."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np


def generate_eval_samples(
    model,
    tokenizer,
    prompts: List[str],
    author_id: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
) -> List[str]:
    """Generate sample outputs from the trained model for evaluation."""
    import torch

    samples = []
    style_prefix = f"<style={author_id}>\n"

    for prompt in prompts:
        input_text = style_prefix + prompt
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        samples.append(generated.strip())

    return samples


def metric_cosine_similarity(
    samples: List[str],
    style_centroid: np.ndarray,
    embedding_model_name: str = "BAAI/bge-m3",
) -> Dict[str, float]:
    """
    Metric 1: Embedding cosine similarity with style centroid.
    Target: avg > 0.72
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding_model_name)
    embeddings = model.encode(samples, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    similarities = embeddings @ style_centroid
    return {
        "mean": float(similarities.mean()),
        "std": float(similarities.std()),
        "min": float(similarities.min()),
        "max": float(similarities.max()),
        "median": float(np.median(similarities)),
    }


def metric_authorship_attribution(
    samples: List[str],
    corpus_chunks: List[str],
    negative_chunks: List[str],
    embedding_model_name: str = "BAAI/bge-m3",
) -> Dict[str, float]:
    """
    Metric 2: Authorship attribution test.
    Train a classifier on corpus vs other authors, test on model outputs.
    Target: > 70% accuracy
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    model = SentenceTransformer(embedding_model_name)

    # Encode training data
    pos_emb = model.encode(corpus_chunks[:200], normalize_embeddings=True)
    neg_emb = model.encode(negative_chunks[:200], normalize_embeddings=True)

    X_train = np.vstack([pos_emb, neg_emb])
    y_train = np.array([1] * len(pos_emb) + [0] * len(neg_emb))

    # Train classifier
    clf = LogisticRegression(max_iter=1000, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5)
    clf.fit(X_train, y_train)

    # Test on generated samples
    sample_emb = model.encode(samples, normalize_embeddings=True)
    predictions = clf.predict(sample_emb)
    attribution_rate = float(predictions.mean())

    return {
        "attribution_rate": attribution_rate,
        "classifier_cv_accuracy": float(cv_scores.mean()),
        "classifier_cv_std": float(cv_scores.std()),
    }


def metric_lexical_overlap(
    samples: List[str],
    corpus_chunks: List[str],
    top_n: int = 200,
) -> Dict[str, float]:
    """
    Metric 3: Lexical signature overlap.
    Check if model outputs use the author's characteristic vocabulary.
    Target: > 60% overlap
    """
    # Build author vocabulary (top-N distinctive words)
    author_words = Counter()
    for chunk in corpus_chunks:
        words = re.findall(r"\b\w+\b", chunk.lower())
        author_words.update(words)

    # Get top distinctive words (filter common stop words heuristically)
    common_words = {
        "và", "là", "của", "có", "được", "cho", "này", "với", "không",
        "một", "những", "các", "đã", "trong", "đến", "từ", "cũng",
        "như", "nhưng", "hay", "khi", "để", "thì", "người", "nào",
        "rất", "mà", "còn", "đó", "lại", "ra", "về", "lên",
        "the", "a", "an", "is", "are", "was", "were", "and", "or",
        "but", "in", "on", "at", "to", "for", "of", "with",
    }
    filtered = {
        w: c for w, c in author_words.items()
        if w not in common_words and len(w) > 2 and c >= 3
    }
    top_words = set(w for w, _ in Counter(filtered).most_common(top_n))

    # Check overlap in generated samples
    sample_words = set()
    for sample in samples:
        words = re.findall(r"\b\w+\b", sample.lower())
        sample_words.update(words)

    overlap = top_words & sample_words
    overlap_rate = len(overlap) / len(top_words) if top_words else 0

    return {
        "overlap_rate": overlap_rate,
        "top_words_count": len(top_words),
        "matched_words": len(overlap),
        "sample_top_matches": sorted(list(overlap))[:20],
    }


def metric_verbatim_check(
    samples: List[str],
    corpus_chunks: List[str],
    ngram_size: int = 10,
    max_overlap: float = 0.05,
) -> Dict[str, float]:
    """
    Check that model outputs don't reproduce verbatim from corpus.
    Target: < 5% n-gram overlap with threshold >= 10-gram.
    """
    # Build corpus n-gram set
    corpus_ngrams = set()
    for chunk in corpus_chunks:
        words = chunk.split()
        for i in range(len(words) - ngram_size + 1):
            ngram = " ".join(words[i : i + ngram_size])
            corpus_ngrams.add(ngram)

    # Check samples
    total_ngrams = 0
    matched_ngrams = 0
    for sample in samples:
        words = sample.split()
        for i in range(len(words) - ngram_size + 1):
            ngram = " ".join(words[i : i + ngram_size])
            total_ngrams += 1
            if ngram in corpus_ngrams:
                matched_ngrams += 1

    overlap_rate = matched_ngrams / total_ngrams if total_ngrams > 0 else 0

    return {
        "verbatim_overlap_rate": overlap_rate,
        "total_ngrams_checked": total_ngrams,
        "matched_ngrams": matched_ngrams,
        "passed": overlap_rate < max_overlap,
    }


def run_fidelity_evaluation(
    model,
    tokenizer,
    data_dir: str,
    author_id: str,
    embedding_model: str = "BAAI/bge-m3",
    n_samples: int = 50,
    cosine_target: float = 0.72,
    attribution_target: float = 0.70,
    lexical_target: float = 0.60,
    ngram_threshold: int = 10,
    verbatim_max: float = 0.05,
) -> Dict[str, Any]:
    """
    Full Stage 5a: Style Fidelity Evaluation.
    """
    from ..training.dpo_data_gen import extract_prompts_from_corpus

    print("=" * 60)
    print("STAGE 5: Evaluation — Style Fidelity")
    print("=" * 60)

    data_path = Path(data_dir)

    # Load corpus chunks for comparison
    raw_file = data_path / "chunks_raw.jsonl"
    corpus_chunks = []
    with open(raw_file, "r", encoding="utf-8") as f:
        for line in f:
            corpus_chunks.append(json.loads(line)["raw_text"])

    # Load style centroid
    style_centroid = np.load(str(data_path / "style_centroid.npy"))

    # Extract eval prompts
    print("\n[1/5] Extracting evaluation prompts...")
    prompts = extract_prompts_from_corpus(data_dir, n_prompts=n_samples)
    print(f"  Using {len(prompts)} prompts")

    # Generate samples
    print("\n[2/5] Generating evaluation samples...")
    samples = generate_eval_samples(model, tokenizer, prompts, author_id)
    print(f"  Generated {len(samples)} samples")

    # Metric 1: Cosine similarity
    print("\n[3/5] Computing cosine similarity...")
    cosine_results = metric_cosine_similarity(samples, style_centroid, embedding_model)
    cosine_pass = cosine_results["mean"] >= cosine_target
    print(f"  Cosine sim: {cosine_results['mean']:.4f} (target: {cosine_target}) {'PASS' if cosine_pass else 'FAIL'}")

    # Metric 2: Authorship attribution (use corpus chunks as negative placeholder)
    # In real use, provide chunks from other authors
    print("\n[4/5] Running authorship attribution...")
    # Create pseudo-negative by shuffling words (simplified; real usage needs other author corpus)
    import random
    random.seed(42)
    negatives = []
    for chunk in corpus_chunks[:200]:
        words = chunk.split()
        random.shuffle(words)
        negatives.append(" ".join(words))

    attribution_results = metric_authorship_attribution(
        samples, corpus_chunks, negatives, embedding_model
    )
    attr_pass = attribution_results["attribution_rate"] >= attribution_target
    print(f"  Attribution: {attribution_results['attribution_rate']:.4f} (target: {attribution_target}) {'PASS' if attr_pass else 'FAIL'}")

    # Metric 3: Lexical overlap
    print("\n[5/5] Computing lexical signature overlap...")
    lexical_results = metric_lexical_overlap(samples, corpus_chunks)
    lexical_pass = lexical_results["overlap_rate"] >= lexical_target
    print(f"  Lexical overlap: {lexical_results['overlap_rate']:.4f} (target: {lexical_target}) {'PASS' if lexical_pass else 'FAIL'}")

    # Verbatim check
    verbatim_results = metric_verbatim_check(
        samples, corpus_chunks, ngram_size=ngram_threshold, max_overlap=verbatim_max
    )
    print(f"  Verbatim overlap: {verbatim_results['verbatim_overlap_rate']:.4f} {'PASS' if verbatim_results['passed'] else 'FAIL'}")

    # Compile report
    report = {
        "cosine_similarity": {**cosine_results, "target": cosine_target, "passed": cosine_pass},
        "authorship_attribution": {**attribution_results, "target": attribution_target, "passed": attr_pass},
        "lexical_overlap": {**lexical_results, "target": lexical_target, "passed": lexical_pass},
        "verbatim_check": {**verbatim_results, "ngram_size": ngram_threshold},
        "overall_passed": cosine_pass and attr_pass and lexical_pass and verbatim_results["passed"],
    }

    # Save report
    eval_dir = Path("evaluation")
    eval_dir.mkdir(exist_ok=True)
    with open(eval_dir / "fidelity_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Save sample outputs
    with open(eval_dir / "sample_outputs.md", "w", encoding="utf-8") as f:
        f.write(f"# Sample Outputs — {author_id}\n\n")
        for i, (prompt, sample) in enumerate(zip(prompts[:20], samples[:20])):
            f.write(f"## Sample {i+1}\n\n")
            f.write(f"**Prompt:** {prompt[:200]}\n\n")
            f.write(f"**Output:**\n\n{sample}\n\n---\n\n")

    all_passed = report["overall_passed"]
    print(f"\n  Overall: {'ALL PASSED' if all_passed else 'SOME METRICS FAILED'}")
    return report
