import string
import chromadb
from rank_bm25 import BM25Okapi

PUNTEGGIATURA = string.punctuation + "«»—·→•…“”’"


def pulisci_e_tokenizza(testo):
    tabella = str.maketrans(PUNTEGGIATURA, " " * len(PUNTEGGIATURA))
    return testo.translate(tabella).lower().split()


# 1. Leggo i chunk già salvati in Chroma
client = chromadb.PersistentClient(path="vector_store/")
collection = client.get_or_create_collection(name="ingegneria_software")
dati = collection.get(include=["documents", "metadatas"])

# 2. Tokenizzo tutto il corpus, una volta sola
corpus_tokenizzati = []
for testo in dati["documents"]:
    corpus_tokenizzati.append(pulisci_e_tokenizza(testo))

# 3. Costruisco l'indice BM25, una volta sola
bm25 = BM25Okapi(corpus_tokenizzati)

def bm25_cerca(domanda, k):
    domanda_tokenizzata = pulisci_e_tokenizza(domanda)

    punteggi = bm25.get_scores(domanda_tokenizzata)

    risultati_bm25 = []

    for punteggio, id_chunk, testo, metadati in zip(punteggi, dati["ids"], dati["documents"], dati["metadatas"]):
        risultati_bm25.append((punteggio, id_chunk, testo, metadati))

    risultati_bm25.sort(key = lambda x: x[0], reverse = True)


    risultati_utili = []

    for posizione, (punteggio, id_chunk, testo, metadati) in enumerate(risultati_bm25[:k], start=1):
        risultati_utili.append((punteggio, id_chunk, testo, posizione, metadati))

    return risultati_utili


#for r in bm25_cerca("cosa sono i casi d'uso", 50):
    #print(r[3], r[1], r[4]["indice"], r[2])
