import string
import chromadb
from rank_bm25 import BM25Okapi

PUNTEGGIATURA = string.punctuation + "«»—·→•…“”’"

client = chromadb.PersistentClient(path="vector_store/") #collegamento con chroma a dove si trova il database dei vettori
collection = client.get_or_create_collection(name="ingegneria_software")
dati = collection.get(include=["documents", "metadatas"])

corpus_tokenizzati = []

def pulisci_e_tokenizza(testo):
    tabella = str.maketrans(PUNTEGGIATURA, " " * len(PUNTEGGIATURA))
    return testo.translate(tabella).lower().split()



for testo in dati["documents"]:
    corpus_tokenizzati.append(pulisci_e_tokenizza(testo))

bm25 = BM25Okapi(corpus_tokenizzati)

print(len(corpus_tokenizzati))
print(corpus_tokenizzati[0][:10])

domanda_tokenizzata = pulisci_e_tokenizza("Cos'è un caso d'uso?")
punteggi = bm25.get_scores(domanda_tokenizzata)

print(punteggi)

risultati_bm25 = []

for punteggio, id_chunk, testo in zip(punteggi, dati["ids"], dati["documents"]):
    risultati_bm25.append((punteggio, id_chunk, testo))

risultati_bm25.sort(key = lambda x: x[0], reverse = True)

for i in range(3):
    print(f"ID: {risultati_bm25[i][1]}, punteggio: {risultati_bm25[i][0]}")

for posizione, (punteggio, id_chunk, testo) in enumerate(risultati_bm25):
    if id_chunk.endswith("_L4_-_Appunti_e_ripasso_esame.pdf_2") or id_chunk.endswith("_L4_-_Appunti_e_ripasso_esame.pdf_48") :
        print(f"ID: {risultati_bm25[posizione][1]}, punteggio: {risultati_bm25[posizione][0]}, posizione: {posizione}")
