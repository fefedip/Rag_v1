import json
from hybrid_search import fondi_rrf
from reranker import reranker
from reranker import filtra_risultati
from llm_client import genera_risposta

with open("rag_eval_questions_v1.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

for elemento in dataset:

    domanda = elemento["domanda"]

risultati_ibrida = fondi_rrf(domanda, 20)


git 