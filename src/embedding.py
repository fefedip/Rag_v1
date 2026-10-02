from sentence_transformers import SentenceTransformer
import numpy as np
import document_loader
import chromadb

modello = SentenceTransformer("intfloat/multilingual-e5-base")
client = chromadb.PersistentClient(path="vector_store/") #collegamento con chroma a dove si trova il database dei vettori
collection = client.get_or_create_collection(name="ingegneria_software")

#funzione calcolo punteggio

def similiarità_coseno(a , b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


#embedding

chunks = document_loader.chunk_directory("data/ingegneria_software", 500, 100)
testi_con_prefisso = ["passage: " + chunk.testo for chunk in chunks]
vettore_totale = modello.encode(testi_con_prefisso)
domanda_prova = modello.encode("query: Cos'è un caso d'uso")


#calcolo punteggi


risultati = []
for i, chunk in enumerate(chunks):
    punteggio = similiarità_coseno(vettore_totale[i], domanda_prova)
    risultati.append((punteggio, chunk))

#top 3 risultati 


risultati_ordinati = sorted(risultati, key=lambda x:x[0], reverse=True)

for punteggio, chunk in risultati_ordinati[:3]:
    print(f"{punteggio:.4f} - {chunk.documento} # {chunk.indice} - {chunk.testo[:80]}")


#creazione liste di dati utili

ids = []
embeddings = []
metadatas = []
documents = []

for i, chunk in enumerate(chunks):
    id_chunk = chunk.documento.replace(" ", "_") + "_" + str(chunk.indice)
    ids.append(id_chunk)
    embeddings.append(vettore_totale[i])
    metadatas.append({'documento': chunk.documento, 'indice': chunk.indice})
    documents.append(chunk.testo)


#aggiunta a vector_store

collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)


print(collection.count())