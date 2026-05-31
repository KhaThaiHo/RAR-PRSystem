# RAR-PRS: Journal Recommendation via Hybrid Retrieval + Learning-to-Rank

Hệ thố gợi ý tạp chí khoa học: từ manuscript (title, abstract, keywords) → pool ứng viên hybrid → đặc trưng cặp (paper, journal) → learning-to-rank → Top-K journals.

## Pipeline

```
Manuscript (title, abstract, keywords)
        │
        ▼
Scientific Text Encoder          [SPECTER2 hoặc TF-IDF]
        │
        ▼
Query Embedding
        │
        ├──────────────────────────────┐
        ▼                              ▼
[1] Similar Paper Retrieval      [2] Journal Prototype Retrieval
        │                              │
        ▼                              ▼
[3] Scope + Category Retrieval (TF-IDF)
        │
        ▼
Hybrid Candidate Pool  C(q)
        │
        ▼
Feature Construction (13 features / cặp)
        │
        ▼
Ranker  [LightGBM LambdaMART hoặc sklearn]
        │
        ▼
Top-K Recommended Journals
```

## Cấu trúc dự án

```
rar-prs/
├── config.yaml              # Production: SPECTER2 + LightGBM
├── config.tfidf.yaml        # Dev nhanh, dataset nhỏ (~200 dòng)
├── config.large.yaml        # Dataset lớn (~1M dòng), chống OOM
├── requirements.txt
├── data/
│   ├── train_set.csv        # Title, Abstract, Keywords, Label
│   ├── val_set.csv
│   ├── test_set.csv
│   └── journal_category.csv # Journal, Aims, Label, Categories
├── scripts/
│   ├── train.py             # Build index → features → train ranker → eval val
│   └── predict.py           # Inference trên val/test
├── src/
│   ├── data/                # Load CSV, stream chunks
│   ├── encoders/            # SPECTER2, TF-IDF, factory
│   ├── retrieval/           # HybridRetriever, PaperIndex (chunked search)
│   ├── features/            # 13 pair features
│   ├── ranker/              # LambdaMART, sklearn fallback
│   ├── pipeline/            # indices (memmap), training_data, inference
│   └── evaluation/          # Hit@K, MRR, NDCG
└── artifacts/               # Output sau train/predict (gitignored)
```

## Chọn file config

| File | Khi nào dùng | Encoder | Ranker | GPU |
|------|----------------|---------|--------|-----|
| `config.tfidf.yaml` | Demo, ~200 dòng, máy yếu | TF-IDF | sklearn | Không |
| `config.large.yaml` | Hàng trăm nghìn – 1M+ dòng | TF-IDF chunked | sklearn | Không |
| `config.yaml` | Chất lượng tốt nhất, RAM đủ | SPECTER2 | LightGBM | Không bắt buộc |

Chỉnh đường dẫn CSV trong mục `data:` của từng config trước khi chạy.

## Cài đặt

```bash
cd rar-prs
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**SPECTER2** (`config.yaml`):

```bash
pip install sentence-transformers torch
```

**LightGBM trên macOS** (nếu lỗi `libomp`):

```bash
brew install libomp
```

Hoặc đặt `ranker.backend: sklearn` trong config.

## Huấn luyện

### Dataset nhỏ (demo)

```bash
python scripts/train.py --config config.tfidf.yaml
python scripts/predict.py --config config.tfidf.yaml --split test --top-k 10
```

### Dataset lớn (~1M dòng)

Lỗi **`Killed`** ở Step 1 = hết RAM (load/encode toàn bộ file một lúc).

```bash
python scripts/train.py --config config.large.yaml
```

Chỉnh trong `config.large.yaml` trước khi chạy:

| Tham số | Gợi ý | Ý nghĩa |
|---------|--------|---------|
| `data.train_path` | đường dẫn CSV 1M dòng | File train thực tế |
| `encoder.tfidf_max_features` | `4096` hoặc `2048` | Giảm RAM mỗi vector |
| `encoder.fit_sample_size` | `100000` | Học từ vựng TF-IDF trên mẫu, không cả 1M |
| `scale.corpus_max_papers` | `200000` | Subsample index retrieval |
| `scale.max_train_rows` | `500000` | Giới hạn query load cho ranker |
| `scale.max_train_queries` | `100000` | Giới hạn số query build features |
| `scale.csv_chunksize` | `10000` | Đọc CSV theo chunk |
| `scale.encode_batch_rows` | `1000` | Encode từng batch |

Ước lượng RAM index: `corpus_max_papers × tfidf_max_features × 4` bytes  
(ví dụ 200k × 4096 ≈ **3.2 GB**, thay vì ~32 GB nếu densify 1M×8192).

### Production (SPECTER2)

```bash
python scripts/train.py --config config.yaml
python scripts/predict.py --config config.yaml --split test
```

Trong `config.yaml`:

```yaml
encoder:
  backend: specter2
  model_name: allenai/specter2_base
  batch_size: 16        # giảm (4, 8) nếu thiếu RAM/GPU memory
  max_length: 512       # giới hạn token (đã nối vào encoder)

ranker:
  backend: lightgbm     # hoặc sklearn nếu không cài được LightGBM
```

**GPU:** không bắt buộc. SPECTER2 chạy CPU được; GPU chỉ tăng tốc bước encode. Ranker và retrieval chạy CPU.

### 4 bước trong `train.py`

1. **Encode & index** — embedding papers (train corpus) + journals; lưu memmap nếu data lớn  
2. **Hybrid retrieval** — pool ứng viên từ 4 nhánh cho mỗi query  
3. **Feature matrix** — 13 số / cặp (paper, journal)  
4. **Train ranker** — LambdaMART hoặc sklearn; đánh giá Hit@K / NDCG trên val  

## Dự đoán

```bash
python scripts/predict.py --config config.tfidf.yaml --split test --top-k 10
python scripts/predict.py --config config.large.yaml --split val
```

`--split`: `val` | `test`

## Kết quả lưu ở đâu (`artifacts/`)

| File | Sinh ra khi | Nội dung |
|------|-------------|----------|
| `paper_index.mmap` | train Step 1 | Embedding papers (memmap, dataset lớn) |
| `paper_index.labels.npz` | train Step 1 | Journal label từng paper trong index |
| `paper_index.meta.json` | train Step 1 | `n_papers`, `dim`, subsample info |
| `paper_index.npz` | train (data nhỏ) | Dense embeddings (legacy) |
| `journal_index.npz` | train Step 1 | Embedding + ID journals |
| `tfidf_vectorizer.joblib` | train (TF-IDF) | Vectorizer đã fit |
| `lambdamart_ranker.pkl` / `.txt` | train Step 3 | Model ranker (sklearn / LightGBM) |
| `feature_names.json` | train Step 3 | Tên 13 features |
| `val_metrics.json` | train Step 4 | Hit@1/5/10, NDCG, MRR trên val |
| `test_predictions.json` | predict | Top-K journal ID mỗi bài |
| `test_top_predictions.csv` | predict | Title, TrueLabel, Top1, Top5 |
| `test_metrics.json` | predict | Metrics trên test |

`Label` = **journal ID** (số nguyên), tra tên trong `journal_category.csv`.

### Giải thích metrics

| Metric | Ý nghĩa |
|--------|---------|
| `hit@1` | % bài có journal đúng ở vị trí #1 |
| `hit@5` / `hit@10` | % bài có journal đúng trong top 5 / 10 |
| `mrr` | Trung bình `1/vị_trí` — thưởng xếp hạng cao |
| `ndcg@k` | Thứ hạng có trọng số — đúng ở #1 tốt hơn #10 |

## Định dạng dữ liệu

**Manuscript** (`train_set.csv`, …):

| Cột | Mô tả |
|-----|--------|
| `Title` | Tiêu đề |
| `Abstract` | Tóm tắt |
| `Keywords` | Từ khóa (có thể rỗng) |
| `Label` | Journal ID đúng |

**Journal** (`journal_category.csv`):

| Cột | Mô tả |
|-----|--------|
| `Journal` | Tên tạp chí |
| `Aims` | Aims & scope |
| `Label` | Journal ID |
| `Categories` | Danh mục, phân cách bằng dấu phẩy |

## 13 features (ranker input)

Mỗi cặp **(manuscript query, journal ứng viên)** → vector 13 chiều (`src/features/pair_features.py`).

| # | Feature | Nguồn dữ liệu |
|---|---------|----------------|
| 1–5 | `max_paper_sim`, `mean_paper_sim`, `topk_mean_paper_sim`, `paper_evidence_count`, `recency_weighted_sim` | Top-N paper tương tự thuộc journal (từ retrieval index) |
| 6 | `prototype_distance` | Cosine distance query ↔ embedding scope journal |
| 7 | `scope_similarity` | TF-IDF: manuscript vs aims & scope |
| 8 | `category_match` | TF-IDF: keywords vs categories |
| 9 | `keyword_overlap` | Jaccard token title/keywords vs journal |
| 10–13 | `in_from_papers`, `in_from_prototypes`, `in_from_scope`, `in_from_category` | Journal có trong pool retrieval không (0/1) |

## Tùy chỉnh encoder

```yaml
encoder:
  backend: specter2   # hoặc tfidf
  model_name: allenai/specter2_base
  # model_name: allenai/scibert_scivocab_uncased
  # model_name: microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract
```

TF-IDF thêm:

```yaml
encoder:
  backend: tfidf
  tfidf_max_features: 8192
  fit_sample_size: 100000   # chỉ fit vocab trên N dòng mẫu
```

## Retrieval (`config` → `retrieval:`)

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `top_n_papers` | 50 | Số paper tương tự → journal candidates |
| `top_m_prototypes` | 30 | Số journal gần prototype embedding |
| `top_k_scope` | 20 | Scope TF-IDF |
| `top_k_category` | 20 | Category TF-IDF |

## Xử lý sự cố

| Triệu chứng | Nguyên nhân | Cách xử lý |
|-------------|-------------|------------|
| `Killed` Step 1 | OOM khi encode/index | Dùng `config.large.yaml`, giảm `corpus_max_papers`, `tfidf_max_features` |
| `libomp` / LightGBM | Thiếu OpenMP macOS | `brew install libomp` hoặc `ranker.backend: sklearn` |
| Train quá lâu (1M) | Quá nhiều query/features | Giảm `max_train_queries`, `max_train_rows` |
| Hit@K thấp | Corpus/index nhỏ hoặc TF-IDF | Thử SPECTER2; tăng `corpus_max_papers`; thêm paper corpus thật |

## Mở rộng (chưa implement)

- Cross-encoder reranker thay LambdaMART  
- Corpus published papers riêng (ngoài train_set)  
- FAISS / ANN index cho retrieval nhanh hơn memmap brute-force  
- Export kết quả kèm tên journal (không chỉ ID)  

## Demo dataset (trong repo)

- Train ~200, val/test ~99 mỗi file, journals ~1400  
- Chạy nhanh: `config.tfidf.yaml`  
- Scale production: thay CSV + `config.large.yaml` hoặc `config.yaml`
