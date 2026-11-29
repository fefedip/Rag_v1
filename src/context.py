

def costruisci_contesto(chunks):
    parti = []

    for i, chunk in enumerate(chunks, start=1):
        chunk_id = chunk[1]
        testo = chunk[2]
        metadata = chunk[4]

        stringa = f"Fonte {i}\n Chunk ID: {chunk_id}\n Documento: {metadata['documento']}\n Testo: {testo}"
        parti.append(stringa)

    return "\n\n".join(parti)
    

