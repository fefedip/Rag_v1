from pypdf import PdfReader
from pathlib import Path
from chunking import chunk_text
from chunking import normalizza_testo

"""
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
        
        testo_completo = "\n\n".join(pagine)

        testo_in_chunks = chunk_text(testo_completo, file.name, chunk_size, overlap)
        lista_chunk.extend(testo_in_chunks)

   
    return lista_chunk
"""

def chunk_directory(path_cartella : str): 

    
    
    cartella = Path(path_cartella)
    for file in cartella.glob("*.pdf"):

        reader = PdfReader(file)

        pagine = []

        for pagina in reader.pages:
            testo = pagina.extract_text()

            if testo:
                pagine.append(testo)
        
        testo_completo = "\n\n".join(pagine)

        print("===TESTO ORIGINALE===")
        print(testo_completo[3000:4000])
        
        testo_completo_normalizzato = normalizza_testo(testo_completo)

        print("===TESTO NORMALIZZATO===")
        print(testo_completo_normalizzato[3000:4000])

if __name__ == "__main__":

    chunk_directory("data/ingegneria_software")
   


       