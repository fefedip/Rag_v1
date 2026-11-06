from pypdf import PdfReader
from pathlib import Path
from chunking import chunk_text

def chunk_directory(path_cartella : str, chunk_size : int, overlap : int): 

    lista_chunk = []
    
    cartella = Path(path_cartella)
    for file in cartella.glob("*.pdf"):

        reader = PdfReader(file)

        pagine = []

        for pagina in reader.pages:
            testo = pagina.extract_text()

            if testo:
                pagine.append(testo)
        
        testo_completo = "\n\n".join(pagina)

        testo_in_chunks = chunk_text(testo_completo, file.name, chunk_size, overlap)
        lista_chunk.extend(testo_in_chunks)

   
    return lista_chunk


       