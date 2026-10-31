from sentence_transformers import CrossEncoder

modello = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")


def reranker(domanda, candidati, k_finale = 5):
    if len(candidati) < 0:
        return []
    
    lista_reranker = []
    for chunk in candidati:
        lista_reranker.append((domanda, chunk[2]))
    punteggi = modello.predict(lista_reranker)
        