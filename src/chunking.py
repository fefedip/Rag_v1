from dataclasses import dataclass

@dataclass
class Chunk:
    testo: str
    documento: str
    indice: int

def chunk_text(testo: str, nome_documento: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("ERRORE")

    chunk_list = []
    i = 0
    for start in range(0, len(testo), chunk_size - overlap):  #inizio, fine, passo
        stringa = testo[start : start + chunk_size]
        new_chunk = Chunk(stringa, nome_documento, i)
        i += 1
        chunk_list.append(new_chunk)
    return chunk_list

def chunk_text_paragraph(testo: str, nome_documento: str)-> list[Chunk]:


    chunk_list = []
    i = 0

    for pezzo in testo.split("\n\n"):
        pezzo = pezzo.strip()
        if pezzo:
            new_chunk = Chunk(pezzo, nome_documento, i)
            chunk_list.append(new_chunk)
            i += 1

    return chunk_list


