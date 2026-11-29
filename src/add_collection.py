from sentence_transformers import SentenceTransformer
import document_loader
import chromadb



modello = SentenceTransformer("intfloat/multilingual-e5-base")
client = chromadb.PersistentClient(path="vector_store/") #collegamento con chroma a dove si trova il database dei vettori
collection = client.get_or_create_collection(name="ingegneria_software")


#embedding

chunks = document_loader.chunk_directory("data/ingegneria_software", 500, 100)
testi_con_prefisso = ["passage: " + chunk.testo for chunk in chunks]
vettore_totale = modello.encode(testi_con_prefisso)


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


