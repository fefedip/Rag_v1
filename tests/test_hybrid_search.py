import pytest
import hybrid_search
from find_collection import collection
def test_fondi_rrf():

    domanda = "zvfhgsbc"

    #domanda = "cosa sono i casi d'uso"
    frase = "sono un modo di descrivere le interazioni tra utenti e sistema"   
    chunks = hybrid_search.fondi_rrf(domanda, collection.count())
    posizione = -1
    for chunk in chunks:
        testo = chunk[2].lower()
        testo = " ".join(testo.split())
        if frase in testo:
            posizione = chunk[3]
            break
        
    assert posizione == -1, f"Chunk non trovato"

    assert posizione <= 3 and posizione > 0, f"Il chunk è in posizione {posizione}"





