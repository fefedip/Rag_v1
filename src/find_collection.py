from sentence_transformers import SentenceTransformer
import chromadb
from errors import CollectionError


modello = SentenceTransformer("intfloat/multilingual-e5-base")
client = chromadb.PersistentClient(path="vector_store/") #collegamento con chroma a dove si trova il database dei vettori
collection = client.get_or_create_collection(name="ingegneria_software")




def cerca(domanda, k):
    domanda_embedding = "query: " + str(domanda)
    domanda_encoded = modello.encode(domanda_embedding)
    risultato = collection.query(
                                query_embeddings=[domanda_encoded],
                                 n_results= k)

    risultati_finali = []

    for i in range(k):
        punteggio = (2 - risultato["distances"][0][i]) / 2
        testo = risultato["documents"][0][i]
        id_chunk = risultato["ids"][0][i]
        metadati = risultato["metadatas"][0][i]
        posizione = i + 1
        risultati_finali.append((punteggio, id_chunk ,testo, posizione, metadati))

    return risultati_finali

#for r in cerca("cosa sono i casi d'uso", 70):
    #print(r[3], r[1], r[4]["indice"], r[2])