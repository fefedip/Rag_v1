from hybrid_search import fondi_rrf
from reranker import reranker, filtra_risultati
from context import costruisci_contesto
from llm_client import genera_risposta

def rispondi(domanda):

    risultato_ibrida = fondi_rrf(domanda, 20)

    risultato_reranking = reranker(domanda, risultato_ibrida, 5)

    risultati_filtro = filtra_risultati(risultato_reranking, 0, 5)

    if(len(risultati_filtro)) == 0:
        return f"Non ci sono informazioni sufficienti per la risposta della domanda."

    contesto = costruisci_contesto(risultati_filtro)

    risposta = genera_risposta(domanda, contesto)

    return risposta

if __name__ == "__main__":


    risposta = rispondi("Che cosa sono i casi d'uso?")
    print(risposta)