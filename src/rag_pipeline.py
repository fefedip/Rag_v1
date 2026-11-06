from hybrid_search import fondi_rrf
from reranker import reranker, filtra_risultati
from context import costruisci_contesto
from llm_client import genera_risposta
import time

def rispondi(domanda):

    inizio = time.perf_counter()

    risultato_ibrida = fondi_rrf(domanda, 20)

    tempo_ibrida = time.perf_counter() - inizio

    inizio = time.perf_counter()

    risultato_reranking = reranker(domanda, risultato_ibrida, 5)

    tempo_reranker = time.perf_counter() - inizio

    risultati_filtro = filtra_risultati(risultato_reranking, 0, 5)

    print("\n--- CHUNK SELEZIONATI ---")

    for i, chunk in enumerate(risultati_filtro, start=1):
        print(f"Fonte {i}")
        print(f"ID: {chunk[1]}")
        print(f"Score: {chunk[0]:.3f}")
        print(f"Documento: {chunk[4]['documento']}")
        print(f"Testo:\n{chunk[2]}")

    if not risultati_filtro:

        print(f"Hybrid Search: {tempo_ibrida:.3f}s")
        print(f"Reranker: {tempo_reranker:.3f}s")
        print("LLM: non eseguito")

        return f"Non ci sono informazioni sufficienti per la risposta della domanda."

    contesto = costruisci_contesto(risultati_filtro)

    inizio = time.perf_counter()

    risposta = genera_risposta(domanda, contesto)

    tempo_risposta = time.perf_counter() - inizio

    print(f"Hybrid Search: {tempo_ibrida:.3f}s")
    print(f"Reranker: {tempo_reranker:.3f}s")
    print(f"Risposta: {tempo_risposta:.3f}s")

    return risposta

if __name__ == "__main__":
    domande = [
        "Che cosa sono i casi d'uso?",
        "Quali furono le cause della Rivoluzione francese?",
        "Qual è la differenza tra include ed extend nei diagrammi UML?"
    ]

    for domanda in domande:
        print(f"\nDOMANDA: {domanda}")
        print(f"RISPOSTA: {rispondi(domanda)}")