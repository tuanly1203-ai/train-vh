# PRD: AI Author Style Training Pipeline
**Product Requirements Document**
**Phiên bản:** 1.0
**Ngày:** 08/04/2026
**Tác giả:** AI Research Assistant
**Trạng thái:** Draft

---

## 1. Tổng quan dự án

### 1.1. Mô tả

Dự án này xây dựng một pipeline hoàn chỉnh để huấn luyện mô hình ngôn ngữ lớn (LLM) theo phong cách viết đặc trưng của một tác giả cụ thể — bao gồm giọng điệu, nhịp câu, từ vựng, cấu trúc lập luận và các "dấu ấn" ngôn ngữ độc đáo. Toàn bộ pipeline được thiết kế để tự động hóa hoàn toàn từ nguồn raw corpus (10–50 tác phẩm), không yêu cầu can thiệp thủ công, chạy trên Google Colab H100 (80GB VRAM).

### 1.2. Mục tiêu

- **Primary:** Tạo ra một mô hình AI có thể tạo nội dung mới theo đúng phong cách viết của một tác giả đã cấp phép, đủ để đánh lừa người đọc quen thuộc với tác phẩm gốc.
- **Secondary:** Pipeline có thể tái sử dụng và scale cho nhiều tác giả khác nhau mà không cần viết lại code.

### 1.3. Phạm vi

| Thuộc phạm vi | Ngoài phạm vi |
|---|---|
| Training pipeline từ raw text | Giao diện người dùng cuối |
| Style embedding + RAG indexing | Thương mại hóa / monetization |
| SFT + DPO/ORPO automated | Multi-language localization |
| Inference server (local, H100) | Mobile deployment |
| Evaluation & quality benchmark | Real-time collaboration |

---

## 2. Yêu cầu người dùng

### 2.1. Người dùng mục tiêu

**Primary:** AI engineer / nhà nghiên cứu muốn fine-tune mô hình theo phong cách tác giả cụ thể có bản quyền.

**Secondary:** Nhà xuất bản, nhà văn muốn tạo trợ lý viết theo đúng giọng văn của mình.

### 2.2. Pain points

- Không có pipeline tự động: hiện tại cần can thiệp thủ công nhiều (tạo cặp prompt-output, sửa dữ liệu…).
- Fine-tune thuần túy chỉ bắt chước được surface-level style, không giữ được đặc trưng sâu (nhịp câu dài hơi, logic lập luận…).
- Khó đánh giá "mức độ giống tác giả" một cách khách quan và tự động.
- Cần tối ưu cho H100 80GB (không phải GPU consumer).

---

## 3. Yêu cầu hệ thống

### 3.1. Môi trường hạ tầng

| Thành phần | Yêu cầu |
|---|---|
| GPU | NVIDIA H100 80GB (SXM hoặc PCIe) |
| VRAM target | 60–75GB khi training 70B + LoRA 8-bit |
| RAM hệ thống | ≥ 80GB (Colab Pro+ cung cấp ~83GB) |
| Storage | ≥ 50GB Google Drive (lưu model checkpoint) |
| Framework chính | PyTorch ≥ 2.3, CUDA 12.x |
| Colab runtime | Google Colab Pro+ hoặc Colab Enterprise |

### 3.2. Thư viện & dependencies

```
transformers >= 4.47
trl >= 0.13
peft >= 0.14
unsloth >= 2025.3
bitsandbytes >= 0.43
accelerate >= 0.30
datasets >= 2.20
sentence-transformers >= 3.0
faiss-gpu >= 1.8
langchain >= 0.3
vllm >= 0.4 (inference)
deepspeed >= 0.15 (optional, ZeRO-3)
```

---

## 4. Kiến trúc pipeline tổng thể

Pipeline gồm 5 giai đoạn tuần tự, tất cả tự động hóa hoàn toàn:

```
[Raw Corpus]
     │
     ▼
┌─────────────────────────────┐
│  STAGE 1: Data Ingestion    │  Raw text → JSONL chunks (300–800 tokens)
│  & Preprocessing            │  Tự động: OCR, clean, chunk, style tag
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STAGE 2: Style Profiling   │  Style embedding vector
│  & Indexing                 │  Vector DB (FAISS) cho RAG
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STAGE 3: SFT Training      │  LoRA fine-tune trên corpus
│  (Tầng 1)                   │  Objective: next-token prediction với style prefix
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STAGE 4: Auto DPO/ORPO     │  Tự sinh cặp chosen/rejected
│  (Tầng 2)                   │  LLM critic tự động chấm điểm
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STAGE 5: Evaluation        │  Style fidelity score
│  & Benchmark                │  Human-eval proxy benchmark
└─────────────────────────────┘
```

---

## 5. Chi tiết từng giai đoạn

### Stage 1: Data Ingestion & Preprocessing

#### 5.1.1. Input
- 10–50 tác phẩm dạng `.txt`, `.pdf`, `.docx`, `.epub`
- Không giả định chất lượng format: có thể có header, footnote, số trang, annotation

#### 5.1.2. Xử lý tự động

**Bước 1 – Convert to plain text:**
```python
# Dùng pypdf2 + python-docx + ebooklib
# Loại bỏ: metadata, TOC, footnotes, page numbers, ISBN/copyright blocks
# Output: List[str] – mỗi phần tử là 1 tác phẩm đã sạch
```

**Bước 2 – Quality filter:**
- Loại đoạn < 50 tokens (headings, captions)
- Loại đoạn > 1200 tokens không có dấu câu (likely OCR error)
- Loại đoạn có density chữ số / ký tự đặc biệt > 20% (bảng biểu, index)

**Bước 3 – Chunking với sliding window:**
- Chunk size: 512 tokens (target), max 768 tokens
- Overlap: 25% (128 tokens) để giữ mạch văn
- Boundary detection: ưu tiên cắt tại paragraph break, sau đó sentence break
- Không cắt giữa câu thoại (heuristic: nếu đoạn kết thúc trong dấu `"`)

**Bước 4 – Style tagging:**
```jsonl
{"text": "<style=author_id>\n{chunk}", "book_id": "...", "chunk_id": 0, "token_count": 512}
```
- Token đặc biệt `<style=author_id>` được thêm vào tokenizer vocabulary
- `author_id` là slug: `nguyen_nhat_anh`, `nam_quoc_son`, v.v.

#### 5.1.3. Output
- `data/chunks.jsonl`: toàn bộ chunks đã clean
- `data/stats.json`: số lượng chunks, token count, distribution per book
- **Chỉ số acceptance:** ≥ 500 chunks sau filter (nếu < 500 → cảnh báo, pipeline tiếp tục với cấu hình batch nhỏ hơn)

---

### Stage 2: Style Profiling & Vector Indexing

#### 5.2.1. Mục tiêu
Tạo ra hai artifact:
1. **Style embedding vector** – đại diện cho "fingerprint" phong cách tác giả
2. **FAISS index** – để retrieve exemplars khi inference (RAG)

#### 5.2.2. Embedding model
- Sử dụng `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` hoặc `BAAI/bge-m3` (hỗ trợ tiếng Việt)
- Encode từng chunk → vector 768/1024 dim
- **Style centroid** = mean pooling của tất cả chunk embeddings → đây là "style fingerprint"

#### 5.2.3. Outlier removal (tự động)
- Tính cosine distance từng chunk tới style centroid
- Loại bỏ chunks có distance > μ + 2σ (statistical outlier)
- Lý do: loại đoạn lời tựa, bài giới thiệu viết bởi người khác

#### 5.2.4. FAISS indexing
```python
import faiss
index = faiss.IndexFlatIP(embedding_dim)  # Inner product (cosine với normalized vectors)
index.add(chunk_embeddings_normalized)
faiss.write_index(index, "data/style_index.faiss")
```
- Index này phục vụ RAG inference: khi cần viết mới → retrieve top-5 exemplars gần nhất theo topic/semantic

#### 5.2.5. Output
- `data/style_index.faiss`: FAISS index
- `data/chunk_embeddings.npy`: numpy array embeddings
- `data/style_centroid.npy`: vector đại diện phong cách
- `data/outlier_report.json`: danh sách chunks bị loại kèm lý do

---

### Stage 3: SFT Training (Tầng 1 – Style Imprinting)

#### 5.3.1. Chiến lược

**Mục tiêu không phải là instruction-following**, mà là học phân phối ngôn ngữ (next-token prediction) của tác giả, gắn với style token `<style=author_id>`. Đây là cách team Softescu đã dùng thành công để fine-tune LLaMA theo phong cách Eminescu.

#### 5.3.2. Model base

| Lựa chọn | VRAM khi 8-bit LoRA | Ghi chú |
|---|---|---|
| `meta-llama/Meta-Llama-3.1-70B-Instruct` | ~42GB | Tốt nhất cho văn học phức tạp, cần thêm ZeRO-2 |
| `Qwen/Qwen3.5-32B-Instruct` | ~20GB | Cân bằng tốt, top creative benchmark |
| `meta-llama/Meta-Llama-3.1-8B-Instruct` | ~6GB | Tốc độ iterate nhanh, chất lượng tương đối |

**Mặc định cho pipeline này: `Qwen/Qwen3.5-32B-Instruct`** – vừa đủ chất lượng văn học, vừa an toàn VRAM trên H100 80GB, không cần ZeRO.

#### 5.3.3. Cấu hình LoRA

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=128,                           # Rank cao hơn cho style nuanced
    lora_alpha=256,                  # alpha = 2×r
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"  # Include MLP cho style
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
```

**Lý do target cả MLP:** Style đặc trưng không chỉ nằm ở attention pattern, mà còn ở feedforward layer – nơi "kiến thức từ vựng" được lưu trữ.

#### 5.3.4. Training config

```python
from trl import SFTTrainer, SFTConfig

training_args = SFTConfig(
    output_dir="./checkpoints/sft",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,   # Effective batch = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    weight_decay=0.01,
    fp16=False,
    bf16=True,                        # H100 hỗ trợ BF16 native
    logging_steps=25,
    save_steps=200,
    save_total_limit=3,
    dataloader_num_workers=4,
    report_to="none",
    max_seq_length=1024,
)
```

**Không dùng instruction format.** Dataset chỉ là `{"text": "<style=author_id>\n{chunk}"}` – model học để "tiếp tục văn" từ style token.

#### 5.3.5. Chống catastrophic forgetting
- Learning rate thấp (2e-4) với LoRA để không phá vỡ instruction-following gốc
- Thêm 5–10% dữ liệu general instruction (ShareGPT hoặc OpenHermes) vào training mix
- Không fine-tune lớp embedding gốc (chỉ thêm embedding cho `<style=author_id>` token)

#### 5.3.6. Output
- `checkpoints/sft/`: model checkpoint
- `checkpoints/sft/adapter_model/`: LoRA adapter (chỉ lưu adapter ~500MB, không lưu full model)
- `logs/sft_training_log.jsonl`: loss curve per step

---

### Stage 4: Auto DPO/ORPO (Tầng 2 – Style Preference)

#### 5.4.1. Mục tiêu
Dạy model phân biệt output "đúng style" vs "sai style" thông qua preference learning, mà không cần human annotation thủ công.

#### 5.4.2. Tự động sinh preference data

**Bước 1 – Tạo prompts đa dạng:**
```python
# Tự động trích 100–300 "chủ đề" từ corpus:
# - Tên nhân vật, địa danh, concept thường xuất hiện
# - Câu mở đầu cắt bỏ phần sau làm prompt
# Output: List[str] – danh sách prompts
```

**Bước 2 – Sinh candidates:**
```python
# Với mỗi prompt, sinh 3 candidates:
# - model_sft(temperature=0.9)   → candidate A (high temp, sáng tạo)
# - model_sft(temperature=0.4)   → candidate B (low temp, "safe")
# - model_base(temperature=0.7)  → candidate C (base model, không có style)
```

**Bước 3 – Auto scoring bằng LLM critic:**
```python
critic_prompt = """
Bạn là chuyên gia phân tích phong cách văn học.

CORPUS MẪU CỦA TÁC GIẢ:
{3 exemplars được retrieve từ FAISS index}

ĐÁNH GIÁ ĐỘ TƯƠNG ĐỒNG PHONG CÁCH với các tiêu chí:
1. Từ vựng đặc trưng (0–3): có dùng từ/cụm từ đặc trưng của tác giả không?
2. Nhịp câu (0–3): cấu trúc câu ngắn/dài, có ngắt nhịp đặc trưng không?
3. Giọng kể (0–2): ngôi kể, khoảng cách với sự kiện, tone cảm xúc
4. Logic lập luận (0–2): cách triển khai ý, có "signature move" không?

Trả về JSON: {"score_A": int, "score_B": int, "score_C": int, "reasoning": "..."}

CÁC BẢN ĐÁN GIÁ:
A: {candidate_A}
B: {candidate_B}
C: {candidate_C}
"""
```

**Lưu ý:** Dùng chính model base (không fine-tune) làm critic để tránh self-referential bias. Nếu có thể, dùng model khác (ví dụ: Llama để train Qwen, và ngược lại).

**Bước 4 – Tạo DPO pairs:**
```python
# chosen = candidate có score cao nhất
# rejected = candidate có score thấp nhất
# Chỉ giữ pairs có score gap >= 2 để tránh noise
dataset_dpo = [
    {"prompt": p, "chosen": c_high, "rejected": c_low}
    for p, c_high, c_low in pairs
    if score_gap >= 2
]
```

#### 5.4.3. ORPO training (recommended thay vì DPO)

ORPO (Odds Ratio Preference Optimization) gần đây được ưa chuộng hơn DPO vì không cần reference model riêng, tiết kiệm VRAM đáng kể.

```python
from trl import ORPOTrainer, ORPOConfig

orpo_config = ORPOConfig(
    output_dir="./checkpoints/orpo",
    num_train_epochs=1,              # Ít epochs hơn SFT để tránh mode collapse
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=5e-5,              # Thấp hơn SFT nhiều
    beta=0.1,                        # ORPO lambda – controls preference strength
    bf16=True,
    max_length=1024,
    max_prompt_length=512,
)
```

#### 5.4.4. Output
- `data/dpo_pairs.jsonl`: preference dataset (có thể tái sử dụng)
- `checkpoints/orpo/`: final model adapter
- `logs/orpo_critic_scores.jsonl`: điểm số từng candidate

---

### Stage 5: Evaluation & Benchmark

#### 5.5.1. Style Fidelity Score (tự động)

**Metric 1 – Embedding Cosine Similarity:**
```python
# Sinh 50 sample outputs từ model đã train
# Encode bằng cùng sentence-transformer từ Stage 2
# Tính cosine similarity với style centroid
# Target: avg cosine sim > 0.72 (heuristic từ RAGs-to-Style paper)
```

**Metric 2 – Authorship Attribution Test:**
```python
# Train một classifier nhỏ (SVM hoặc logistic regression) trên embeddings:
# - Positive: chunks từ corpus tác giả
# - Negative: chunks từ 3-5 tác giả khác cùng thể loại
# Sau đó test: model outputs có được classify đúng là "tác giả target" không?
# Target: > 70% accuracy
```

**Metric 3 – Lexical Signature Overlap:**
```python
# Trích top-200 từ đặc trưng của tác giả (TF-IDF so với corpus chung)
# Kiểm tra % xuất hiện trong model outputs
# Target: > 60% overlap
```

#### 5.5.2. Quality Benchmark

Dùng subset của **WritingBench** / **LechMazur Creative Writing Benchmark v4** để đảm bảo model không chỉ giỏi copy style mà còn viết hay về mặt kỹ thuật:

- Coherence (mạch lạc nội dung)
- Originality (không lặp lại corpus gốc)
- Fluency (văn xuôi tự nhiên)
- Style Adherence (tiêu chí chính)

#### 5.5.3. Output
- `evaluation/fidelity_report.json`: kết quả 3 metrics
- `evaluation/benchmark_scores.json`: WritingBench scores
- `evaluation/sample_outputs.md`: 10–20 bản sinh mẫu để review trực quan

---

## 6. Inference Architecture

Sau khi train xong, pipeline inference được tối ưu cho H100:

### 6.1. RAG-enhanced Generation

```python
def generate_in_style(prompt: str, author_id: str, n_exemplars: int = 3) -> str:
    # 1. Retrieve style exemplars
    query_embedding = embed(prompt)
    exemplar_ids = faiss_index.search(query_embedding, n_exemplars)
    exemplars = [chunks[i] for i in exemplar_ids]

    # 2. Build context
    system = f"""Bạn là nhà văn viết theo phong cách {author_id}.
    
Dưới đây là các đoạn văn mẫu của tác giả:

{"---".join(exemplars)}

Hãy viết theo đúng phong cách này."""

    # 3. Generate với style token
    full_prompt = f"<style={author_id}>\n{system}\n\n{prompt}"
    output = model.generate(full_prompt, temperature=0.8, top_p=0.95)
    return output
```

### 6.2. vLLM serving (optional, cho throughput cao)

```bash
python -m vllm.entrypoints.openai.api_server \
  --model ./checkpoints/orpo \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
```

---

## 7. Thư mục dự án

```
ai-author-pipeline/
├── notebooks/
│   ├── 00_setup.ipynb              # Cài dependencies, mount Drive
│   ├── 01_data_pipeline.ipynb      # Stage 1 + 2
│   ├── 02_sft_training.ipynb       # Stage 3
│   ├── 03_dpo_training.ipynb       # Stage 4
│   └── 04_evaluation.ipynb         # Stage 5
├── src/
│   ├── data/
│   │   ├── ingestion.py            # Convert, clean, chunk
│   │   ├── chunker.py              # Sliding window chunker
│   │   └── filter.py               # Quality filtering
│   ├── style/
│   │   ├── embedder.py             # Style embedding + FAISS
│   │   └── rag.py                  # RAG retrieval
│   ├── training/
│   │   ├── sft_trainer.py          # Stage 3 wrapper
│   │   ├── dpo_data_gen.py         # Auto-generate preference pairs
│   │   └── orpo_trainer.py         # Stage 4 wrapper
│   ├── evaluation/
│   │   ├── fidelity.py             # Style fidelity metrics
│   │   └── benchmark.py            # WritingBench subset
│   └── inference/
│       ├── generator.py            # RAG-enhanced generation
│       └── server.py               # vLLM server wrapper
├── data/                           # Tự động tạo bởi pipeline
│   ├── raw/                        # Input tác phẩm gốc (.txt/.pdf/.docx)
│   ├── chunks.jsonl
│   ├── style_index.faiss
│   └── dpo_pairs.jsonl
├── checkpoints/                    # Model adapters (lưu trên Drive)
│   ├── sft/
│   └── orpo/
├── evaluation/                     # Reports và sample outputs
├── config/
│   └── author_config.yaml          # Author ID, model choice, hyperparams
└── README.md
```

---

## 8. Config file mẫu

```yaml
# config/author_config.yaml
author:
  id: "nguyen_nhat_anh"
  display_name: "Nguyễn Nhật Ánh"
  language: "vi"
  genre: "literary_fiction"

data:
  raw_dir: "data/raw"
  chunk_size_tokens: 512
  chunk_overlap: 128
  min_chunks_required: 500

model:
  base_model: "Qwen/Qwen3.5-32B-Instruct"
  quantization: "8bit"
  embedding_model: "BAAI/bge-m3"

training:
  sft:
    epochs: 3
    batch_size: 2
    grad_accum: 8
    lr: 2.0e-4
    lora_rank: 128
    lora_alpha: 256
  orpo:
    epochs: 1
    batch_size: 1
    grad_accum: 16
    lr: 5.0e-5
    beta: 0.1

evaluation:
  cosine_sim_target: 0.72
  attribution_accuracy_target: 0.70
  lexical_overlap_target: 0.60
  n_eval_samples: 50
```

---

## 9. Rủi ro & giải pháp

| Rủi ro | Xác suất | Mức độ | Giải pháp |
|---|---|---|---|
| Corpus < 500 chunks sau filter | Trung bình | Cao | Giảm chunk size xuống 256, nới lỏng quality filter |
| Catastrophic forgetting | Thấp | Cao | LoRA rank thấp hơn (r=64), thêm general data mix |
| Auto DPO pairs chất lượng kém | Trung bình | Trung bình | Tăng score gap threshold từ 2 → 3 |
| H100 OOM khi training 70B | Thấp | Cao | Switch sang 32B hoặc dùng ZeRO-2 với DeepSpeed |
| Style quá niche, metric không reflect | Thấp | Trung bình | Bổ sung human-in-the-loop review cuối Stage 5 |
| Copyright violation khi dùng DPO critic | Thấp | Cao | Critic chỉ chấm điểm style, không reproduce nội dung; lưu ý trong ToS |

---

## 10. Timeline ước tính

| Giai đoạn | Thời gian (1 lần chạy) | Ghi chú |
|---|---|---|
| Stage 1: Data Ingestion | 10–30 phút | Tùy số tác phẩm và format |
| Stage 2: Style Embedding | 15–45 phút | Tùy số chunks và embedding model |
| Stage 3: SFT Training | 3–8 giờ | Qwen 32B, 3 epochs, H100 |
| Stage 4: Auto DPO gen | 1–2 giờ | Sinh candidates + scoring |
| Stage 4: ORPO Training | 1–3 giờ | 1 epoch, smaller dataset |
| Stage 5: Evaluation | 30–60 phút | Bao gồm sinh samples |
| **Tổng** | **~6–15 giờ** | Có thể chạy qua đêm |

---

## 11. Định nghĩa thành công

Pipeline được coi là thành công khi tất cả tiêu chí sau đạt được:

- [ ] Toàn bộ 5 Stage chạy không lỗi từ đầu đến cuối với `python run_pipeline.py --config config/author_config.yaml`
- [ ] Style Fidelity Cosine Similarity ≥ 0.72
- [ ] Authorship Attribution Accuracy ≥ 70%
- [ ] Lexical Signature Overlap ≥ 60%
- [ ] Model outputs không reproduce verbatim từ corpus (< 5% n-gram overlap với threshold ≥ 10-gram)
- [ ] Inference latency ≤ 3 giây cho output 200 tokens trên H100

---

## 12. Phụ lục: Tài liệu tham khảo kỹ thuật

- **RAGs to Style:** Maiti et al. (2024) – ACL 2024. Style embeddings + retrieval-augmented personalization.
- **Eminescu LLaMA fine-tune:** Softescu (2025) – Practical literary fine-tuning with LoRA on poetry corpus.
- **WritingBench:** (2025) – Comprehensive benchmark for generative writing quality.
- **LechMazur Creative Writing Benchmark v4** – Community benchmark cho creative LLMs.
- **ORPO:** (2024) – Odds ratio preference optimization, không cần reference model.
- **Unsloth docs:** Fine-tuning LLMs guide, 2026 edition.
- **TRL DPO/ORPO Trainer:** Hugging Face TRL v0.15.
