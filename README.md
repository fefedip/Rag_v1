# RAG for Software Engineering review notes in Italian

A Retrieval-Augmented Generation system that answers questions based on Italian lecture notes from a university Software Engineering course and declines when the notes do not contain the answer.

The relevance threshold was tuned on 27 hand-labeled questions (15 direct and 12 colloquial) and tested on a separate set of 30 unseen questions.

- On 30 unseen test questions, the relevance filter accepted **15/15 in-scope** and rejected **13/15 out-of-scope** questions.
- The right passage is among the top 20 hybrid retrieval candidates for **100% of answerable tuning questions (Hit@20)**.
- **Known limitation:** two out-of-scope comparison questions (TCP vs UDP and RSA vs AES) still pass the relevance filter, although the LLM refused TCP vs UDP in a manual check.

## Quickstart

Requirements: Python 3.11+, Ollama, and sufficient disk space for the downloaded models.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3:4b-instruct

python src/add_collection.py      # indexes the PDFs in data/ingegneria_software/
python src/ask.py                 # interactive CLI
```

**Note:** All commands must be run from the repository root because `vector_store/` and the data directories use relative paths.

The source PDFs must be available in `data/ingegneria_software/` before running the indexing script. Ollama must also be running when generating answers.

## Running tests and evaluation

```bash
pytest -q

python src/evaluate.py
python src/evaluate.py --dataset evaluation/questions_heldout.json
python src/evaluate.py --dettaglio q09
```

The evaluation measures retrieval performance and relevance filtering, not the factual correctness of generated answers.

The `--dettaglio` option allows inspecting the retrieved candidates for an individual question to analyze retrieval errors.

## How it works

The system consists of two main phases: document indexing and question answering.

```text
INDEXING

PDF documents
    ↓
Text extraction
    ↓
Fixed-size chunking (500 characters, 100 overlap)
    ↓
Multilingual E5 embeddings (passage: prefix)
    ↓
ChromaDB


QUESTION ANSWERING

User query
    ↓
Dense search + BM25
    ↓
Reciprocal Rank Fusion (top 20)
    ↓
Cross-Encoder reranker (top 5)
    ↓
Relevance filter (threshold: -3.0)
    ↓
Context construction
    ↓
Prompt
    ↓
Qwen3 4B via Ollama
    ↓
Answer or refusal
```

The hybrid retriever combines semantic and lexical search, while the Cross-Encoder reranks the candidates before the relevance filter selects the evidence passed to the language model.

## Design choices

**Multilingual E5 embeddings**

I chose `intfloat/multilingual-e5-base` because my document corpus is written in Italian. I preferred a multilingual model over an English-focused one to better represent the meaning of Italian queries and documents. I also use the `query:` and `passage:` prefixes required by the E5 retrieval approach.

**Hybrid search with RRF**

I chose hybrid retrieval instead of relying only on dense search, combining semantic similarity with BM25's keyword-based matching. I use Reciprocal Rank Fusion (RRF) to merge the two rankings based on their positions, without directly comparing scores from different retrieval methods.

**Cross-Encoder reranker**

I added a Cross-Encoder reranker because relevant chunks were sometimes ranked too low by hybrid retrieval. Instead of trusting the initial ranking, the reranker evaluates each query–chunk pair more precisely and selects the top five candidates.

However, reranking does not consistently improve retrieval performance. On the conversational tuning set, Hit@5 decreases from **100.0% with hybrid retrieval to 85.7% after reranking**. This suggests that the current Cross-Encoder may discard useful evidence and should be investigated through further experiments.

**Relevance threshold (-3.0)**

I selected a threshold of `-3.0` after evaluating different values on two question sets. It provided a useful compromise between retaining relevant information and rejecting out-of-scope queries.

Since Cross-Encoder scores are not calibrated probabilities, this threshold is an empirical choice rather than a universal relevance boundary.

**Text-based ground-truth evidence**

I chose short text passages from the original PDFs as ground-truth evidence instead of fixed chunk IDs.

Chunk IDs and boundaries can change when testing different chunking strategies, while the expected information remains the same. This makes evaluation more reusable, at the cost of requiring carefully selected and validated evidence phrases.

**Dedicated configuration module (`config.py`)**

I introduced a separate `config.py` module to centralize shared retrieval parameters, including candidate counts and the relevance threshold, instead of duplicating them across the pipeline and evaluation scripts.

The module contains configuration values without importing the RAG pipeline or model-loading modules. This avoids unnecessary dependencies and prevents configuration imports from triggering expensive model initialization.

## Evaluation

The retrieval pipeline was evaluated using three question sets:

- **Development set (15 questions):** 11 answerable and 4 out-of-scope questions, used during development.
- **Held-out set (12 questions):** 7 answerable and 5 out-of-scope questions, written in a more conversational style without inspecting the system's outputs beforehand.
- **Unseen test set (30 questions):** 15 in-scope and 15 out-of-scope questions, evaluated after fixing the pipeline configuration.

The development and held-out sets were both used to tune the relevance threshold. Therefore, **both are considered tuning sets**, rather than independent final test sets.

The unseen test set was used to evaluate the system's ability to accept relevant questions and reject questions outside the available documentation.

### Metrics

For answerable questions, retrieval performance is measured at different pipeline stages:

- **Hit@k:** percentage of questions for which at least one expected evidence fact is found in the top-k retrieved chunks.
- **Recall@k:** average proportion of expected evidence facts found in the top-k chunks.
- **Correct rejections:** out-of-scope questions for which the relevance filter returns no chunks.
- **Incorrect rejections:** answerable questions for which the filter returns no chunks.

Evidence matching checks whether normalized evidence passages from the expected source documents appear in the retrieved chunks.

These are evidence-based retrieval metrics, not direct measurements of generated-answer quality.

### Retrieval results — tuning sets

The following results were obtained using a relevance threshold of `-3.0`.

| Pipeline stage | Dev Hit@k | Dev Recall@k | Held-out Hit@k | Held-out Recall@k |
| -------------- | --------: | -----------: | -------------: | ----------------: |
| Hybrid@5       |     81.8% |        81.8% |         100.0% |             73.8% |
| Hybrid@10      |     90.9% |        90.9% |         100.0% |             85.7% |
| Hybrid@20      |    100.0% |        95.5% |         100.0% |             90.5% |
| Reranker@1     |     63.6% |        63.6% |          57.1% |             36.9% |
| Reranker@3     |     81.8% |        81.8% |          85.7% |             76.2% |
| Reranker@5     |     90.9% |        86.4% |          85.7% |             76.2% |
| Filter@5       |     90.9% |        86.4% |          71.4% |             61.9% |

| Rejection metric     |  Dev | Held-out |
| -------------------- | ---: | -------: |
| Correct rejections   |  4/4 |      5/5 |
| Incorrect rejections | 0/11 |      0/7 |

The hybrid retriever achieves strong evidence coverage at 20 candidates, with at least one expected evidence fact retrieved for every answerable tuning question.

However, some relevant evidence is lost during reranking and filtering.

In particular, on the held-out set, **Hybrid@5 achieves 100.0% Hit@5, while Reranker@5 reaches 85.7%**. This indicates that the current reranker does not consistently improve the initial hybrid ranking.

The relevance filter correctly rejects all out-of-scope questions in the two tuning sets, although retrieval recall decreases after filtering.

These results are based on small tuning sets and should not be interpreted as generalization performance.

**Evaluation reports:**

- `evaluation/results/v1_0_dev_20261130_082016.json`
- `evaluation/results/v1_0_heldout_20261130_082058.json`

### Unseen test results

The final pipeline configuration was evaluated on 30 previously unseen questions.

| Test category               | Correct outcome | Incorrect outcome |
| --------------------------- | --------------: | ----------------: |
| In-scope questions (15)     |     15 accepted |        0 rejected |
| Out-of-scope questions (15) |     13 rejected |        2 accepted |

The relevance filter successfully accepted every in-scope question and rejected 13 of the 15 out-of-scope questions.

The two false positives were:

| Question   | Top reranker score | Filter outcome |
| ---------- | -----------------: | -------------- |
| TCP vs UDP |              -2.71 | Accepted       |
| RSA vs AES |              -2.79 | Accepted       |

Both scores are above the configured threshold of `-3.0`, meaning that the relevance filter incorrectly retained retrieved chunks for these questions.

However, during manual end-to-end testing, **Qwen refused TCP vs UDP**, despite the filter allowing them through.

This suggests that the prompt instructions can provide an additional layer of protection against unsupported answers. However, these manual observations do not replace systematic generation evaluation.

The unseen test currently measures acceptance and rejection behavior. Expected evidence passages have not yet been annotated for these 30 questions, so Hit@k and Recall@k are not reported for this set.

## Limitations

1. **Small evaluation datasets.** The current evaluation uses 27 tuning questions and 30 unseen classification questions from a specific academic domain. Results may not generalize to larger document collections or different types of queries.

2. **Fixed-size chunking.** Documents are split into 500-character chunks with a 100-character overlap. This approach is simple but can split sentences, definitions or related information across multiple chunks, potentially reducing retrieval quality.

3. **Reranking can discard relevant evidence.** The Cross-Encoder receives 20 candidates but returns only the top five. Relevant chunks ranked below this cutoff are discarded, and the reranker cannot recover information missing from the initial retrieval. On the held-out set, Hit@5 decreases from 100.0% with hybrid retrieval to 85.7% after reranking.

4. **Empirical relevance threshold and false positives.** The `-3.0` threshold was selected using the development and held-out tuning sets. Although it successfully rejects all out-of-scope tuning questions, it incorrectly accept one manually checked unseen comparison question: TCP vs UDP (-2.71) . his behavior has not been systematically evaluated.

5. **Evidence matching limitations.** Retrieval evaluation relies on matching normalized text passages from the source PDFs. This provides a reproducible metric, but it does not fully capture semantic equivalence, paraphrases or whether the retrieved information is sufficient to produce a complete answer.

6. **No systematic generation evaluation.** The current benchmarks evaluate retrieval, reranking and filtering, but do not measure the factual correctness, completeness or faithfulness of answers generated by the LLM. A relevant retrieved chunk does not guarantee a correct final answer.

7. **Limited scalability.** The current hybrid retrieval implementation retrieves and ranks the entire indexed collection before selecting the final candidates. This is acceptable for a small experimental corpus, but may become inefficient as the number of documents increases.

8. **Partially centralized configuration.** Shared retrieval parameters, including top-k values and the relevance threshold, are stored in `config.py`. However, chunk size, overlap and model identifiers are still defined directly in individual modules such as `add_collection.py`, `find_collection.py` and `reranker.py`.

9. **Eager model and database initialization.** Some modules load embedding or reranking models and connect to ChromaDB during import. This increases startup time and can make tests slower or dependent on the local model cache and database state.

10. **Limited deployment.** The system currently runs locally through a command-line interface and depends on a local Ollama instance. It does not yet provide an API, containerized deployment or automated continuous integration workflow.

## Next steps

- **Unseen retrieval evaluation.** Annotate the 30 unseen questions with expected evidence passages and calculate Hit@k and Recall@k without changing the existing pipeline configuration based on those results.

- **Retrieval ablation studies.** Compare fixed-size and recursive chunking, dense-only versus BM25-only versus hybrid retrieval, and configurations with and without Cross-Encoder reranking. Use the same evaluation protocol to isolate the contribution of each component.

- **Generation quality evaluation.** Extend the evaluation beyond retrieval by assessing answer correctness, completeness, faithfulness to the retrieved context and refusal behavior on in-scope and out-of-scope questions.

- **Architecture improvements.** Investigate lazy model loading, centralize the remaining configuration parameters and reduce unnecessary initialization during testing.

- **API and deployment.** Expose the RAG pipeline through FastAPI, containerize the application with Docker, and add continuous integration (CI) to automatically run tests and validation checks.
