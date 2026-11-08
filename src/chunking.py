from dataclasses import dataclass
import re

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

def normalizza_testo(testo: str) -> str:
    testo = testo.replace("\r\n", "\n")
    testo = testo.replace("\r", "\n")


    righe = testo.split("\n")

    righe_pulite = []
    for riga in righe:
        righe_pulite.append(riga.strip())

    

    blocchi = []
    blocco_corrente = ""

    for riga in righe_pulite:

        if riga == "":

            if blocco_corrente:

                blocchi.append(blocco_corrente)
                blocco_corrente = ""

        elif re.match(r"^\d+(?:\.\d+)*\s+.+$", riga):

            if blocco_corrente:

                blocchi.append(blocco_corrente)
                blocco_corrente = ""

            blocchi.append(riga)

        elif re.match(r"^[-•*]\s+", riga):

            if blocco_corrente:

                blocchi.append(blocco_corrente)
                blocco_corrente = ""

            blocchi.append(riga)

        else:

            if blocco_corrente:

                blocco_corrente += " " + riga

            else: 

                blocco_corrente = riga

    if blocco_corrente:

        blocchi.append(blocco_corrente)

    testo_normalizzato = "\n".join(blocchi)
    

    return testo_normalizzato



