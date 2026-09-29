from pypdf import PdfReader
from pathlib import Path
from chunking import chunk_text
from chunking import Chunk

def chunk_directory(path_cartella : str, chunk_size : int, overlap : int) -> list[Chunk]: 

    lista_chunk = []
    
    cartella = Path(path_cartella)
    for file in cartella.glob("*.pdf"):

        reader = PdfReader(file)
        testo_completo = ""
        for pagina in reader.pages:
            testo_completo += pagina.extract_text()
        testo_in_chunks = chunk_text(testo_completo, file.name, chunk_size, overlap)
        lista_chunk.extend(testo_in_chunks)

   
    return lista_chunk


       