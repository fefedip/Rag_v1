import pytest
from hybrid_search import fondi_rrf
from reranker import reranker, filtra_risultati


@pytest.mark.parametrize("domanda, attesa", [
    # ========================================
    # IN-DOMAIN: 10 domande pertinenti
    # ========================================
    ("Che cosa sono i casi d'uso?", True),
    ("Qual è la differenza tra include ed extend in UML?", True),
    ("Quali sono gli elementi della descrizione di un caso d'uso?", True),
    ("Che differenza c'è tra requisiti funzionali e non funzionali?", True),
    ("Che cosa sono le precondizioni e le postcondizioni nel Design by Contract?", True),
    ("Quali sono le caratteristiche del modello a cascata?", True),
    ("Che cosa si intende per tracciabilità dei requisiti?", True),
    ("Quali sono le quattro viste principali del modello 4+1 di Kruchten?", True),
    ("Qual è la differenza tra coesione e accoppiamento nel software?", True),
    ("Perché UML viene utilizzato prevalentemente in modalità sketch?", True),

    # ========================================
    # OUT-OF-DOMAIN: 5 domande evidenti
    # ========================================
    ("Quali furono le cause della Rivoluzione francese?", False),
    ("Chi ha vinto i Mondiali di calcio del 2006?", False),
    ("Come avviene la fotosintesi clorofilliana?", False),
    ("Quali sono le caratteristiche dell'Impero romano?", False),
    ("Come si calcola l'accelerazione gravitazionale di un pianeta?", False),

    # ========================================
    # OUT-OF-DOMAIN: 5 domande difficili
    # ========================================
    ("Come funziona il protocollo TCP?", False),
    ("Qual è la differenza tra TCP e UDP?", False),
    ("Come funziona un algoritmo di backpropagation?", False),
    ("Che cosa sono le transazioni ACID nei database?", False),
    ("Come funziona il protocollo BGP nel routing di Internet?", False),
])

def test_relevance(domanda, attesa):
    candidati = fondi_rrf(domanda, 20)
    risultati = reranker(domanda, candidati)
    filtrati = filtra_risultati(risultati, soglia=0)

    predizione = bool(filtrati)
    assert predizione == attesa, (
        f"\nDomanda: {domanda}"
        f"\nAtteso: {attesa}"
        f"\nOttenuto: {predizione}"
        f"\nScore massimo: {risultati[0][0] if risultati else None}"
    )


@pytest.mark.parametrize("domanda, attesa", [
    # Pertinenti
    ("Qual è la differenza tra uno stile architetturale e una tattica?", True),
    ("Perché un diagramma dei casi d'uso non basta da solo?", True),
    ("Che cosa si intende per accoppiamento di controllo?", True),
    ("Qual è la responsabilità del client nel Design by Contract?", True),
    ("Quali sono i vantaggi della modellazione UML tramite PlantUML?", True),

    # Non pertinenti
    ("Qual è la complessità temporale di Dijkstra con un heap binario?", False),
    ("Come funziona il meccanismo di attenzione nei Transformer?", False),
    ("Quali sono le differenze tra RSA e AES?", False),
    ("Come si implementa un indice B+ Tree in un database?", False),
    ("Come funziona l'algoritmo di consenso Raft?", False),
])

def test_relevance_nuove_domande(domanda, attesa):
    candidati = fondi_rrf(domanda, 20)
    risultati = reranker(domanda, candidati)
    filtrati = filtra_risultati(risultati, soglia=0)

    predizione = bool(filtrati)
    assert predizione == attesa, (
        f"\nDomanda: {domanda}"
        f"\nAtteso: {attesa}"
        f"\nOttenuto: {predizione}"
        f"\nScore massimo: {risultati[0][0] if risultati else None}"
    )
    
