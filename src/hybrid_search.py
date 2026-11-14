from find_collection import cerca, collection
from bm25_search import bm25_cerca
from errors import CollectionError

def fondi_rrf(domanda, k_finale):
    k_candidati = collection.count()

    if k_candidati == 0:
        raise CollectionError()

    risultati_bm25 = bm25_cerca(domanda, k_candidati)
    risultati_denso = cerca(domanda, k_candidati)

    punteggi_rrf = {}
    dati_chunk = {}

    for ranking in (risultati_denso, risultati_bm25):
        for punteggio, id_chunk, testo, posizione, metadati in ranking:
            contributo = 1 / (60 + posizione)
            punteggi_rrf[id_chunk] = punteggi_rrf.get(id_chunk, 0) + contributo
            if id_chunk not in dati_chunk:
                dati_chunk[id_chunk] = (testo, metadati)

    ordinati = sorted(punteggi_rrf.items(), key = lambda x: x[1], reverse = True)

    risultati_finali = []

    for posizione, (id_chunk, punteggio_rrf) in enumerate(ordinati[:k_finale], start=1):
        testo, metadati = dati_chunk[id_chunk]
        risultati_finali.append((punteggio_rrf,id_chunk, testo, posizione, metadati))

    return risultati_finali


#if __name__ == "__main__":
   #for r in fondi_rrf("cosa sono i casi d'uso", 30):
        #print(r[3], r[1], r[0], r[2])