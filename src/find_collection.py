from sentence_transformers import SentenceTransformer
from chunking import Chunk
import chromadb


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
        documento = risultato["metadatas"][0][i]["documento"]
        indice = risultato["metadatas"][0][i]["indice"]
        testo = risultato["documents"][0][i]

        chunk = Chunk(testo, documento, indice)
        risultati_finali.append((punteggio, chunk))

    return risultati_finali