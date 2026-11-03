from hybrid_search import fondi_rrf
from reranker import reranker, filtra_risultati

def costruisci_contesto(chunks):
    parti = []

    for i, chunk in enumerate(chunks, start=1):
        chunk_id = chunk[1]
        testo = chunk[2]
        metadata = chunk[4]

        stringa = f"Fonte {i}\n Chunk ID: {chunk_id}\n Documento: {metadata['documento']}\n Testo: {testo}"
        parti.append(stringa)

    return "\n\n".join(parti)
    

if __name__ == "__main__":
    domanda = "Che cosa sono i casi d'uso?"

    candidati = fondi_rrf(domanda, 20)
    risultati = reranker(domanda, candidati)
    filtrati = filtra_risultati(risultati, soglia=0)

    contesto = costruisci_contesto(filtrati)

    print(contesto)