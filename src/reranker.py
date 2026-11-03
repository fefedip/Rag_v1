from hybrid_search import fondi_rrf
from sentence_transformers import CrossEncoder

modello = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")


def reranker(domanda, candidati, k_finale = 5):
    
    if len(candidati) == 0:
        return []
    
    lista_reranker = []
    for chunk in candidati:
        lista_reranker.append((domanda, chunk[2]))
    punteggi = modello.predict(lista_reranker)

    risultati_cross_encoder = []

    for punteggio, chunk in zip(punteggi, candidati):
        risultati_cross_encoder.append((punteggio, chunk[1], chunk[2], chunk[3], chunk[4],))

    risultati_cross_encoder.sort(key= lambda x : x[0], reverse = True)

    for i, chunk in enumerate(risultati_cross_encoder[:k_finale], start=1):
        risultati_cross_encoder[i-1] = (chunk[0], chunk[1], chunk[2], i, chunk[4])

    return risultati_cross_encoder[:k_finale]


def filtra_risultati(risultati, soglia, k_finale=5):
    lista_filtrata = []

    for chunk in risultati:
        if(chunk[0] >= soglia):
            lista_filtrata.append(chunk)
        else:
            break

    if len(lista_filtrata) == 0:
        return []

    return lista_filtrata[:k_finale]

#if __name__ == "__main__":
    #domanda = "Quali sono le principali cause della Rivoluzione francese?"
    #candidati_ibrida = fondi_rrf(domanda, 20)
    #for chunk in candidati_ibrida[:5]:
        #print(chunk[3], chunk[1], chunk[0])
    #for chunk in reranker(domanda, candidati_ibrida):
            #print(chunk[3], chunk[1], chunk[0], chunk[2])
