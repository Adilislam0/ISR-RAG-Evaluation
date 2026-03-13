# Evaluation Metrics for Knowledge-Grounded Text Generation (RAG)

> **M.Tech Independent Study & Research — Artificial Intelligence**  
> Amity University, Noida · 2025–2026  
> **Author:** [Adil Islam](https://github.com/Adilislam0) · [LinkedIn](https://www.linkedin.com/in/adil-islam-938717118) · [Live RAG Demo](https://huggingface.co/spaces/Adilislam00/Adil-RAG-Chatbot)

---

## Research Question

> *Which automatic evaluation metrics best capture factual grounding in RAG-generated text — and how much does prompt engineering alone reduce hallucination without changing the model?*

---

## Key Findings

### Finding 1 — Prompt optimization alone cuts hallucination by 54 points

| Metric | Old Baseline | RAG (Original Prompt) | RAG (Optimized Prompt) | Δ Opt vs Old |
|--------|-------------|----------------------|----------------------|--------------|
| BLEU | 18.00% | 0.14% | 5.10% | −12.9 pts |
| ROUGE-1 | 10.34% | 9.69% | **20.32%** | +9.98 pts ↑ |
| ROUGE-2 | 7.14% | 0.58% | **8.77%** | +1.63 pts ↑ |
| ROUGE-L | 10.34% | 6.65% | **13.57%** | +3.23 pts ↑ |
| Semantic Faithfulness | 0.165 | 0.133 | **0.257** | +55.8% ↑ |
| QA Consistency | 87.05% | 19.21% | **29.60%** | — |
| Hallucination Rate | **82%** | 58% | **28%** | −54 pts ↓ |

### Finding 2 — Optimized prompts produce more coherent, predictable outputs

On the optimized prompt run (150 SQuAD v2 questions):

| Metric | Result |
|--------|--------|
| BLEU (mean) | 0.0888 |
| ROUGE-1 F1 (mean) | 0.0669 |
| ROUGE-2 F1 (mean) | 0.0217 |
| ROUGE-L F1 (mean) | 0.0653 |
| Semantic Faithfulness (mean) | **0.3227** |
| Faithful answers (cosine ≥ 0.65) | **116 / 150 (77.3%)** |
| QA Consistent (DeBERTa) | **113 / 150 (75.3%)** |
| NLI Entailment rate | **70.0%** (BART-MNLI) |
| NLI Contradiction rate | 14.7% |
| Hallucination Rate | **30.0%** |

### Finding 3 — Faithfulness and Consistency strongly correlate in optimized outputs

The scatter plot (fig6) reveals that optimized prompts produce a near-linear relationship between semantic faithfulness and QA consistency scores — suggesting the optimization aligns the model's internal reasoning with the retrieved context rather than just changing surface phrasing.

### Finding 4 — Lexical metrics (BLEU/ROUGE) are poor proxies for RAG quality

BLEU dropped from the baseline despite hallucination falling dramatically. This confirms what the literature argues: n-gram overlap metrics penalize verbosity and paraphrasing — RAG answers are longer and more explanatory than SQuAD reference answers. Semantic and NLI-based metrics (faithfulness, consistency, hallucination detection) are significantly better proxies for factual grounding.

---

## Pipeline Architecture

```
SQuAD v2 Dataset
│  150 questions sampled
│
├── Wikipedia Corpus (multi-domain, 9 categories)
│       │
│       └── Sentence Transformers (all-MiniLM-L6-v2)
│               │
│               └── FAISS Index (vector store)
│
Query → Embedding → FAISS top-K retrieval → Context
│
├── [Original Prompt]  → Mistral-7B-Instruct-v0.1 → Generated Answers
└── [Optimized Prompt] → Mistral-7B-Instruct-v0.1 → Generated Answers
        │
        Evaluation Layer:
        ├── BLEU (nltk)
        ├── ROUGE-1 / ROUGE-2 / ROUGE-L (rouge-score)
        ├── BERTScore F1 (bert-score)
        ├── Semantic Faithfulness (all-MiniLM-L6-v2 cosine sim)
        ├── QA Consistency (DeBERTa-large-MNLI)
        └── Hallucination Detection (BART-large-MNLI)
```

---

## Evaluation Metrics

| Metric | Type | Model / Library | What It Measures |
|--------|------|-----------------|-----------------|
| BLEU | Lexical | nltk | N-gram overlap with reference answer |
| ROUGE-1/2/L | Lexical | rouge-score | Unigram / bigram / sequence overlap |
| BERTScore F1 | Semantic | bert-score | Contextual embedding similarity |
| Semantic Faithfulness | Semantic | all-MiniLM-L6-v2 | Cosine similarity: answer ↔ context |
| QA Consistency | NLI-based | DeBERTa-large-MNLI | Answer entailment from retrieved context |
| Hallucination Detection | NLI-based | BART-large-MNLI | Contradiction vs entailment classification |

---

## Results — Visualizations

### fig1 — Full metric comparison: Old vs Original vs Optimized
![Metric Comparison](figures/fig1_metric_comparison_bar.png)

### fig2 — Score distributions: Original vs Optimized answers
![Distributions](figures/fig2_distributions.png)

### fig3 — Hallucination label distribution across all three conditions
![Hallucination Comparison](figures/fig3_hallucination_comparison.png)

> Key result: Grounded answers went from 18% (Old) → 42% (Original) → **72% (Optimized)**

### fig4 — Delta improvement vs Old baseline
![Delta](figures/fig4_delta_improvement.png)

### fig5 — Radar chart: normalized metric overview
![Radar](figures/fig5_radar_chart.png)

### fig6 — Faithfulness vs Consistency scatter (per question)
![Scatter](figures/fig6_scatter_faith_consist.png)

> Optimized answers show tight linear correlation — faithfulness and consistency metrics converge, indicating more coherent grounding behavior.

### fig7 — Full metric comparison table
![Summary Table](figures/fig7_summary_table.png)

---

### Optimized Prompt — Individual Metric Charts

**BLEU Score Distribution** (mean = 0.0888, right-skewed — expected for open-ended RAG)
![BLEU](figures/opt_bleu_distribution.png)

**Semantic Faithfulness Distribution** (mean = 0.323 — significantly improved vs original)
![Faithfulness](figures/opt_faithfulness_score_distribution.png)

**Hallucination Detection — NLI Labels** (ENTAILMENT 70%, CONTRADICTION only 14.7%)
![Hallucination](figures/opt_hallucination_detection.png)

**QA Consistency Classification** (Faithful: 113/150 = 75.3%)
![QA Consistency](figures/opt_QA_Consistency_Classification.png)

**ROUGE Scores** (ROUGE-1: 0.067, ROUGE-2: 0.022, ROUGE-L: 0.065)
![ROUGE](figures/opt_rouge_scores.png)

---

## Project Structure

```
ISR-RAG-Evaluation/
│
├── scripts/
│   ├── run_rag_and_save.py                      # RAG pipeline: FAISS retrieval + Mistral generation
│   ├── build_faiss_index.py                     # Build FAISS index from Wikipedia corpus
│   ├── clean_corpus.py                          # Corpus preprocessing
│   ├── query_faiss.py                           # Test FAISS retrieval
│   ├── optimized_prompt.py                      # Prompt optimization experiment
│   ├── evaluate_blue.py                         # BLEU evaluation
│   ├── evaluate_rouge.py                        # ROUGE-1/2/L evaluation
│   ├── evaluate_bert.py                         # BERTScore evaluation
│   ├── evaluate_faithfulness_sementic_score.py  # Semantic faithfulness (cosine sim)
│   ├── evaluate_faithfulness_binary.py          # Binary faithfulness (threshold 0.65)
│   ├── evaluate_faithfulness_consistency.py     # QA consistency (DeBERTa-MNLI)
│   └── evaluate_hallucination.py                # Hallucination detection (BART-MNLI)
│
├── data/
│   ├── wikipedia/
│   │   ├── raw/                    # 9-domain Wikipedia articles
│   │   └── cleaned_corpus.txt      # Preprocessed corpus
│   └── faiss/
│       ├── wikipedia_index.faiss   # FAISS vector index
│       └── doc_mapping.pkl         # Document ID → text mapping
│
├── experiments/
│   ├── questions_150.json          # 150 sampled SQuAD v2 questions
│   └── reference_answers.txt       # Ground truth answers
│
├── output/
│   ├── Evaluation_Summary_Table.csv         # Original prompt summary
│   ├── opt_Evaluation_Summary_Table.csv     # Optimized prompt summary
│   ├── opt_full_evaluation_results.csv      # Full per-question results (optimized)
│   ├── comparison_summary_table.csv         # Cross-condition comparison
│   └── QA Consistency Classification.png
│
├── figures/                        # All result visualizations
│   ├── fig1_metric_comparison_bar.png
│   ├── fig2_distributions.png
│   ├── fig3_hallucination_comparison.png
│   ├── fig4_delta_improvement.png
│   ├── fig5_radar_chart.png
│   ├── fig6_scatter_faith_consist.png
│   ├── fig7_summary_table.png
│   ├── opt_bleu_distribution.png
│   ├── opt_faithfulness_score_distribution.png
│   ├── opt_hallucination_detection.png
│   ├── opt_QA_Consistency_Classification.png
│   └── opt_rouge_scores.png
│
├── ISR.ipynb                       # Main Google Colab orchestration notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproducing the Experiments

> Requires GPU (Google Colab T4 or A100 recommended for Mistral-7B)

```bash
# 1. Clone
git clone https://github.com/Adilislam0/ISR-RAG-Evaluation.git
cd ISR-RAG-Evaluation

# 2. Install
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Build index
python scripts/build_faiss_index.py

# 4. Generate answers (original prompt)
python scripts/run_rag_and_save.py

# 5. Evaluate — all metrics
python scripts/evaluate_blue.py
python scripts/evaluate_rouge.py
python scripts/evaluate_bert.py
python scripts/evaluate_faithfulness_sementic_score.py
python scripts/evaluate_faithfulness_consistency.py
python scripts/evaluate_hallucination.py

# 6. Run optimized prompt experiment
python scripts/optimized_prompt.py
```

Or open `ISR.ipynb` in Google Colab and run all cells.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Retrieval | FAISS (CPU), Sentence Transformers `all-MiniLM-L6-v2` |
| Generation | Mistral-7B-Instruct-v0.1 (HuggingFace Transformers) |
| Lexical eval | `nltk`, `rouge-score` |
| Semantic eval | `bert-score`, `sentence-transformers` |
| NLI eval | DeBERTa-large-MNLI, BART-large-MNLI |
| Data | SQuAD v2, Wikipedia (9-domain corpus) |
| Environment | Google Colab (GPU), Python 3.10+ |

---

## Related Work

This ISR is the **research/evaluation side** of a paired engineering project:

| Project | Description |
|---------|-------------|
| [RAG Chatbot (GitHub)](https://github.com/Adilislam0/Chatbot_RAG) | Production RAG implementation — FAISS + GPT-4o-mini + Gradio |
| [RAG Chatbot (Live Demo)](https://huggingface.co/spaces/Adilislam00/Adil-RAG-Chatbot) | Deployed on HuggingFace Spaces |

The chatbot is the *engineering* implementation. This ISR is the *evaluation framework* for measuring how well such systems produce grounded, non-hallucinated answers.

---

## Author

**Adil Islam** — M.Tech Artificial Intelligence, Amity University Noida  
[GitHub](https://github.com/Adilislam0) · [LinkedIn](https://www.linkedin.com/in/adil-islam-938717118) · [HuggingFace](https://huggingface.co/Adilislam00)
