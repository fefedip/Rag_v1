from hybrid_search import fondi_rrf
from reranker import reranker, filtra_risultati
from context import costruisci_contesto
from llm_client import genera_risposta
import config


def rispondi(domanda):


    risultato_ibrida = fondi_rrf(domanda, config.NUM_RESULT_IBRIDA)

    risultato_reranking = reranker(domanda, risultato_ibrida, config.NUM_RESULT_FINALI)

    risultati_filtro = filtra_risultati(risultato_reranking, config.SOGLIA, config.NUM_RESULT_FINALI)

    if not risultati_filtro:

        return "Non ci sono informazioni sufficienti per la risposta della domanda."

    contesto = costruisci_contesto(risultati_filtro)

    risposta = genera_risposta(domanda, contesto)

    return risposta

