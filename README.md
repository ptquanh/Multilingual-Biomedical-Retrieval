<div align="center">

# R2AI Stage 3 — Hệ thống Truy hồi Thông tin Y sinh Đa ngôn ngữ

<p>
  <strong>Pipeline thu thập, lập chỉ mục, truy hồi đa tầng và kiểm chứng bằng chứng y khoa Việt – Anh – Trung (ViBioMIR)</strong>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/UI-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="https://huggingface.co/BAAI/bge-m3"><img src="https://img.shields.io/badge/Retriever-BGE--M3%20%26%20Qwen3-FF6F00?logo=huggingface&logoColor=white" alt="BGE-M3 & Qwen3"></a>
  <a href="configs/release_exp143.json"><img src="https://img.shields.io/badge/Public%20Final%20(Exp143)-0.3190-2EA043" alt="Public Final 0.3190"></a>
  <a href="https://huggingface.co/datasets/ptquanh/r2ai-stage3-2026-data"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Dataset"></a>
</p>

<p>
  <a href="#tổng-quan">Tổng quan</a> •
  <a href="#kiến-trúc-hệ-thống">Kiến trúc</a> •
  <a href="#kết-quả-thực-nghiệm">Kết quả</a> •
  <a href="#danh-mục-mô-hình">Mô hình</a> •
  <a href="#dữ-liệu--index-hugging-face">Dữ liệu & Index</a> •
  <a href="#bắt-đầu-nhanh">Bắt đầu nhanh</a> •
  <a href="#cấu-trúc-thư-mục">Cấu trúc</a>
</p>

</div>

---

> [!IMPORTANT]
> **Phạm vi hệ thống:** Repository này giải quyết bài toán **truy hồi tài liệu (`relevant_docs`) và đoạn bằng chứng (`relevant_chunks`)** phục vụ cuộc thi **R2AI Stage 3 (ViBioMIR)**. Hệ thống **không** sinh câu trả lời lâm sàng, **không** chẩn đoán bệnh và **không** thay thế tư vấn bác sĩ.

## Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Danh mục mô hình](#danh-mục-mô-hình)
- [Dữ liệu & Index (Hugging Face)](#dữ-liệu--index-hugging-face)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
  - [1. Cài đặt môi trường](#1-cài-đặt-môi-trường)
  - [2. Kiểm chứng & Replay Release CLI (Exp143)](#2-kiểm-chứng--replay-release-cli-exp143)
  - [3. Khởi chạy Evidence Review UI](#3-khởi-chạy-evidence-review-ui)
  - [4. Chạy kiểm thử tự động](#4-chạy-kiểm-thử-tự-động)
- [Pipeline GPU trên Kaggle (Notebooks)](#pipeline-gpu-trên-kaggle-notebooks)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Tài liệu tham khảo nội bộ](#tài-liệu-tham-khảo-nội-bộ)
- [Tuyên bố miễn trừ](#tuyên-bố-miễn-trừ)

---

## Tổng quan

**ViBioMIR** là bài toán truy hồi thông tin y sinh đa ngôn ngữ với truy vấn tiếng Việt và kho liên kết trải rộng trên ba ngôn ngữ Việt, Anh (PubMed) và Trung.

| Thuộc tính | Giá trị đã khóa |
| :--- | ---: |
| Số truy vấn (`query.parquet`) | `1.200` (tiếng Việt; trung vị 18 từ, P95 84 từ) |
| Tổng URLs BTC cung cấp (`links_corpus_vi_en_zh.parquet`) | `1.220.598` (`740.598` VI · `240.000` EN · `240.000` ZH) |
| Quy mô active index (release `Exp143`) | `1.212.421` tài liệu · `1.724.798` chunks |
| Số chiều vector dense | `1.024` |
| Số dự đoán ở bản release `Exp143` | `183.703` docs · `127.271` chunks |
| Control release hiện hành | `stage3-exp143-20261103` ([`configs/release_exp143.json`](configs/release_exp143.json)) |

### Điểm nổi bật về kỹ thuật

- **Hybrid Retrieval đa ngôn ngữ:** Kết hợp dense và learned-sparse từ `BAAI/bge-m3` cùng secondary multilingual dense index từ `Qwen/Qwen3-Embedding-0.6B`.
- **Reranking đa tầng có bảo toàn nguồn gốc:** Sử dụng `Qwen/Qwen3-Reranker-4B` để xếp hạng tài liệu/đoạn trích (chính sách `top130` kèm bảo vệ `chunk-owner`, `keep90` giữ nguyên các chunk vượt ngưỡng token) và `BAAI/bge-reranker-v2-m3` để chấm source-span (`Exp143`).
- **Tối ưu hóa theo metric LCS hai chiều:** Bổ sung `missing-owner parents` (`Exp142`) và append-only short source spans (`Exp143`) trên các chunk dài mà không làm mất văn bản gốc.
- **Release CLI fail-closed & truy vết SHA256:** Mọi bước `verify`, `build-cache`, `replay` trong [`src/release/cli.py`](src/release/cli.py) đều đối chiếu SHA256 của query, corpus, submission và prediction payload dựa trên một nguồn cấu hình duy nhất [`configs/release_exp143.json`](configs/release_exp143.json).
- **Evidence Review UI chạy local:** Giao diện FastAPI + HTML/CSS/JS thuần tại [`demo/medical_retrieval/`](demo/medical_retrieval/README.md) hiển thị query, danh sách docs/chunks, URL gốc, đối chiếu substring nguyên văn theo offset và lớp biểu diễn **Experimental Knowledge/Replay Graph** tách biệt khỏi kết quả nộp bài.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    subgraph OFFLINE["Luồng Offline: Thu thập & Lập chỉ mục"]
        A["URLs Corpus VI/EN/ZH\n(1.220.598 liên kết)"] --> B["Crawl, làm sạch & dedup\n(giữ doc_id gốc)"]
        B --> C["Semantic Chunking &\nSource Text Offsets"]
        C --> D["BGE-M3 Dense + Learned-Sparse\n& Qwen3-Embedding-0.6B Index\n(1.212.421 docs · 1.724.798 chunks)"]
    end

    subgraph ONLINE["Luồng Online / Release: Truy hồi & Kiểm chứng (Exp143)"]
        Q["Query tiếng Việt\n(1.200 câu)"] --> R1["Candidate Retrieval &\nFusion (BGE-M3 + Qwen3-0.6B)"]
        D --> R1
        R1 --> R2["P1 Doc Reranking\n(Qwen3-Reranker-4B, top130\n+ chunk-owner floor)"]
        R1 --> R3["Chunk Reranking\n(Qwen3-Reranker-4B keep90\n+ preserve too_long)"]
        R3 --> R4["Exp142: +5 missing-owner\nparents/query"]
        R4 --> R5["Exp143: +P2a short spans\n(BGE-Reranker-v2-M3, tối đa 3/query)"]
        R2 --> OUT["Release Submission\n(183.703 docs · 127.271 chunks)"]
        R5 --> OUT
    end

    subgraph REVIEW["Kiểm toán & Giao diện Review"]
        OUT --> CLI["Release CLI (fail-closed)\nverify · build-cache · replay"]
        CLI --> CACHE["replay.sqlite"]
        CACHE --> UI["Evidence Review UI\n(FastAPI @ 127.0.0.1:8000)"]
        C --> UI
    end
```

---

## Kết quả thực nghiệm

Các kết quả dưới đây được đo trên **Public Evaluator mới (`btc_bilateral_lcs_20261023`)** — yêu cầu LCS đạt tối thiểu 40% độ dài ở cả hai phía (ground truth và prediction).

| Experiment | Mô tả chính | Final Score | Docs F2 | Docs P | Docs R | Chunks F2 | Chunks P | Chunks R |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exp122 (re-eval)` | Control mốc mới (`Exp121` + 19 missing-doc parents) | `0.3075` | `0.3586` | `0.1816` | `0.6114` | `0.2565` | `0.1957` | `0.3427` |
| `Exp139` | Qwen3-Reranker-4B original chunks `keep90` + docs `top130` | `0.3161` | `0.3731` | `0.2261` | `0.5631` | `0.2591` | `0.2101` | `0.3369` |
| `Exp142` | `Exp139` + thêm tối đa 5 missing-owner parents/query | `0.3185` | `0.3731` | `0.2261` | `0.5631` | `0.2639` | `0.2069` | `0.3480` |
| **`Exp143` (Champion)** | **`Exp142` + thêm tối đa 3 P2a short spans/query cho chunk dài** | **`0.3190`** | **`0.3731`** | **`0.2261`** | **`0.5631`** | **`0.2648`** | **`0.2047`** | **`0.3510`** |

> [!NOTE]
> - Các điểm số trên evaluator cũ (trước ngày 23/10/2026, ví dụ `Exp122 = 0.3516` hoặc baseline `0.3764`) **không thể so sánh trực tiếp** với cột `btc_bilateral_lcs_20261023`. Toàn bộ lịch sử thí nghiệm được ghi nhận tách biệt tại [`docs/experiments_log.md`](docs/experiments_log.md) và thư mục `docs/experiments_log/`.
> - Điểm **Private leaderboard** không công bố trực tuyến trong giai đoạn nộp bài và không được suy diễn từ điểm Public.

---

## Danh mục mô hình

Tất cả mô hình sử dụng trong release `Exp143` đều là mã nguồn mở, được khóa revision bất biến trong [`configs/release_exp143.json`](configs/release_exp143.json):

| Model ID | Pinned Revision | Vai trò |
| :--- | :--- | :--- |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | `5617a9f61b028005a4858fdac845db406aefb181` | Dense & learned-sparse retrieval |
| [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Secondary multilingual dense retrieval |
| [`Qwen/Qwen3-Reranker-4B`](https://huggingface.co/Qwen/Qwen3-Reranker-4B) | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` | Document & chunk reranking |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Source-span reranking cho bổ sung `Exp143` |

---

## Dữ liệu & Index (Hugging Face)

Bộ dữ liệu, index (`new_dataset/index`, `new_dataset/qwen3-0.6b`, `bm25_document`), `embedded_samples.parquet`, `replay.sqlite` và `concept_graph_v1` được lưu trữ công khai tại:

- **Hugging Face Dataset:** [ptquanh/r2ai-stage3-2026-data](https://huggingface.co/datasets/ptquanh/r2ai-stage3-2026-data)

Tải về thư mục gốc của repository bằng `hf` CLI:

```powershell
hf download ptquanh/r2ai-stage3-2026-data --repo-type dataset --local-dir .
```

### Bảng SHA256 kiểm chứng (`configs/release_exp143.json`)

| Artifact | SHA256 |
| :--- | :--- |
| `query.parquet` | `ce13508b893bbd6b9169679d540630bc37eb5950cad08b4d5e0e5d7063670c08` |
| `links_corpus_vi_en_zh.parquet` | `87e44a792d7a99fb0fde5dff7f09f1a38a0a1fdf02ddd1ac93a005736e00b0a7` |
| `submission_private01_exp143_replay.zip` | `14687b27b12a98777daddc290e54e2c25d310743917511866a06cee51e7c4ac3` |
| Canonical predictions payload | `0cecc857fc2ee9dcdc60cf931d6e66bfb8d677e653396924850746f1bb3e0a9e` |

> [!WARNING]
> Không xóa hoặc rebuild `data/raw/` và `data/indices/` trước khi kiểm tra coverage, `doc_id` và bản sao lưu.

---

## Bắt đầu nhanh

### 1. Cài đặt môi trường

```powershell
# Clone repository và tạo môi trường ảo
git clone https://github.com/ptquanh/R2AI-Stage-3-2026.git
cd R2AI-Stage-3-2026

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu cần chạy các script crawler hoặc LLM client tùy chọn, sao chép tệp mẫu biến môi trường và điền khóa cục bộ (file `.env` đã nằm trong `.gitignore`, **không bao giờ commit khóa thật**):

```powershell
Copy-Item .env.example .env
```

### 2. Kiểm chứng & Replay Release CLI (`Exp143`)

Chế độ `replay` không yêu cầu GPU và dùng chung cấu hình với UI:

```powershell
python -m src.release.cli --config configs/release_exp143.json verify
python -m src.release.cli --config configs/release_exp143.json build-cache
python -m src.release.cli --config configs/release_exp143.json replay --output outputs/exp143_replay.zip
```

Kết quả kỳ vọng khi `verify` đạt `pass`: đủ `1.200` queries, `183.703` predicted docs, `127.271` predicted chunks và khớp toàn bộ 4 mã SHA256 trong bảng kiểm chứng.

### 3. Khởi chạy Evidence Review UI

```powershell
python -m pip install -r demo/medical_retrieval/requirements.txt
python -m uvicorn demo.medical_retrieval.app:app --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000`. Giao diện mặc định chạy ở chế độ **Verified replay** (không chạy inference mới). Chọn truy vấn → xem danh sách docs/chunks → nhấn vào một chunk để đối chiếu văn bản gốc theo offset. Xem thêm tại [`demo/medical_retrieval/README.md`](demo/medical_retrieval/README.md).

> [!TIP]
> Nếu tải kèm `concept_graph_v1.sqlite` (và manifest tương ứng) vào `data/reference/`, mục **Experimental Graph** trên UI sẽ hiển thị thêm liên kết khái niệm y khoa VI/EN/ZH (`configs/medical_concepts_v1.json`). Nếu không có tệp SQLite, UI tự động dùng replay evidence graph.

### 4. Chạy kiểm thử tự động

```powershell
python -m pytest tests/test_release_core.py tests/test_private_champion_replay.py tests/test_concept_graph.py tests/test_replay_graph.py tests/test_submission_io.py -q
```

---

## Pipeline GPU trên Kaggle (Notebooks)

Các notebook phục vụ xây index, dịch truy vấn và reranking trên GPU (`2×T4`) nằm tại thư mục `notebooks/`:

| Giai đoạn | Notebook |
| :--- | :--- |
| Khám phá dữ liệu (EDA) | [`notebooks/1_EDA_URLs_and_Queries.ipynb`](notebooks/1_EDA_URLs_and_Queries.ipynb) |
| Semantic chunking & BGE-M3 index | [`notebooks/10_semantic_chunk_bgem3_kaggle.ipynb`](notebooks/10_semantic_chunk_bgem3_kaggle.ipynb) |
| Full-corpus Qwen3-Embedding-0.6B | [`notebooks/12_qwen3_embedding_full_kaggle.ipynb`](notebooks/12_qwen3_embedding_full_kaggle.ipynb) |
| BM25 → Dense passage cascade | [`notebooks/14_bm25_dense_passage_cascade_kaggle.ipynb`](notebooks/14_bm25_dense_passage_cascade_kaggle.ipynb) |
| Dịch truy vấn đa ngôn ngữ (production) | [`notebooks/16_translation_production_2xt4_kaggle.ipynb`](notebooks/16_translation_production_2xt4_kaggle.ipynb) |
| Document reranking (BGE / Qwen4B full) | [`notebooks/19_p1_full_bge_part01of01_2xt4_kaggle.ipynb`](notebooks/19_p1_full_bge_part01of01_2xt4_kaggle.ipynb) · [`part01of04`](notebooks/19_p1_full_qwen4b_part01of04_2xt4_kaggle.ipynb)–[`part04of04`](notebooks/19_p1_full_qwen4b_part04of04_2xt4_kaggle.ipynb) |
| P2a BGE chunk/span reranking (full) | [`notebooks/20_p2a_bge_chunk_full_2xt4_kaggle.ipynb`](notebooks/20_p2a_bge_chunk_full_2xt4_kaggle.ipynb) |
| Qwen4B original chunk reranking (full) | [`notebooks/22_qwen4b_original_chunks_full_part01of04_2xt4_kaggle.ipynb`](notebooks/22_qwen4b_original_chunks_full_part01of04_2xt4_kaggle.ipynb)–[`part04of04`](notebooks/22_qwen4b_original_chunks_full_part04of04_2xt4_kaggle.ipynb) |
| Thử nghiệm ColBERT multi-vector (research) | [`notebooks/25_bgem3_colbert_full_kaggle.ipynb`](notebooks/25_bgem3_colbert_full_kaggle.ipynb) |

> Các script PowerShell giám sát Kaggle đọc tên tài khoản qua tham số `-Owner` hoặc biến môi trường `KAGGLE_USERNAME` (không hardcode thông tin tài khoản).

---

## Cấu trúc thư mục

```text
R2AI-Stage-3-2026/
├── configs/                 # Cấu hình release, QuerySpec và từ điển concept graph
│   ├── release_exp143.json  # Nguồn sự thật duy nhất cho Release CLI & UI
│   ├── query_spec_v1.yaml
│   └── medical_concepts_v1.json
├── src/                     # Thư viện lõi tái sử dụng
│   ├── config.py            # Đọc cấu hình từ .env (không chứa secrets)
│   ├── data_collection/     # Recovery & xác minh URL
│   ├── preprocessing/       # Chunking
│   ├── retrieval/           # FAISS, fusion, ICD-10 router, concept & replay graph
│   ├── reranking/           # Cross-encoder rerankers
│   ├── release/             # Release CLI, verification & replay service
│   ├── submit/              # Submission CLI
│   └── utils/               # Tiện ích proxy & streaming submission I/O
├── scripts/                 # Các entrypoint chạy lại & audit (xem scripts/README.md)
├── demo/medical_retrieval/  # Evidence Review UI (FastAPI + static frontend)
├── notebooks/               # Notebook EDA, indexing, dịch & reranking trên Kaggle
├── tests/                   # Bộ kiểm thử unit/integration (pytest)
├── docs/                    # Kế hoạch, kiến trúc, research & nhật ký thực nghiệm
├── data/                    # Corpus BTC, dev set (index/cache được ignore & tải từ HF)
├── labs/                    # Notebook baseline & benchmark ban đầu
├── archive/                 # Chỉ mục mã one-off đã nghỉ hưu
├── .env.example             # Mẫu biến môi trường (chỉ chứa placeholder)
├── requirements.txt         # Dependencies chính
└── pytest.ini               # Cấu hình pytest
```

---

## Tài liệu tham khảo nội bộ

- [`docs/r2ai_score_improvement_plan.md`](docs/r2ai_score_improvement_plan.md) — Kế hoạch hiện hành, hồ sơ Release `Exp143` và quy trình kiểm chứng.
- [`docs/experiments_log.md`](docs/experiments_log.md) — Bảng tổng hợp toàn bộ thí nghiệm và provenance theo từng evaluator.
- [`docs/experiments_log/exp143_p2a_long_chunks_add3.md`](docs/experiments_log/exp143_p2a_long_chunks_add3.md) — Chi tiết cấu hình và audit của `Exp143`.
- [`docs/experiments_log/private01_exp143_replay.md`](docs/experiments_log/private01_exp143_replay.md) — Ledger replay `Exp143` trên bộ 1.200 truy vấn.
- [`scripts/README.md`](scripts/README.md) — Danh mục các script entrypoint chính.
- [`data/raw/btc_provided/README.md`](data/raw/btc_provided/README.md) — Mô tả chính thức bộ dữ liệu ViBioMIR do BTC cung cấp.
- [`demo/medical_retrieval/README.md`](demo/medical_retrieval/README.md) — Hướng dẫn chạy Evidence Review UI và concept graph tùy chọn.
- [`archive/README.md`](archive/README.md) — Quy ước lưu trữ mã one-off đã nghỉ hưu.

---

## Tuyên bố miễn trừ

- Dự án được xây dựng cho mục đích nghiên cứu kỹ thuật truy hồi thông tin y sinh trong khuôn khổ **R2AI Stage 3 (2026)**.
- Kết quả truy hồi và giao diện **Evidence Review UI** chỉ hỗ trợ kiểm chứng tài liệu/đoạn trích nguyên văn theo nguồn; **không** cung cấp chẩn đoán, đơn thuốc hoặc khuyến nghị điều trị lâm sàng.
- Repository không kèm dữ liệu nhạy cảm, API key, proxy credentials hay submission archive nặng. Vui lòng tuân thủ các điều khoản sử dụng của bộ dữ liệu ViBioMIR và từng mô hình nền tảng.
