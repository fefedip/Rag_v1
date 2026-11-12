import pytest

from eval_metrics import (
    chunk_contiene_evidenza,
    hit_at_k,
    normalizza,
    recall_at_k,
    riassumi,
    tabella_dettaglio,
    valida_dataset,
    valuta,
)

# ---------------------------------------------------------------- dati finti

A0 = {"id": "L1_0", "documento": "L1.pdf",
      "testo": "I casi d'uso descrivono le interazioni tra utenti e sistema."}
A1 = {"id": "L1_1", "documento": "L1.pdf",
      "testo": "Il diagramma UML mostra include ed extend."}
B0 = {"id": "L2_0", "documento": "L2.pdf",          # stesso testo di A0, ma altro documento
      "testo": "I casi d'uso descrivono le interazioni tra utenti e sistema."}
A2 = {"id": "L1_2", "documento": "L1.pdf",          # a-capo e sillabazione come li produce pypdf
      "testo": "Il modello a cascata\nprevede fasi sequen-\nziali."}

EV0 = {"documento": "L1.pdf", "frase": "descrivono le interazioni tra utenti e sistema"}
EV1 = {"documento": "L1.pdf", "frase": "modello a cascata prevede fasi sequenziali"}


# ---------------------------------------------------------------- normalizza e match

def test_normalizza_ignora_punteggiatura_spazi_e_maiuscole():
    assert normalizza("Client-\nServer,  v2!") == "clientserverv2"


def test_normalizza_scioglie_le_ligature():
    assert normalizza("ﬁne") == "fine"   # "ﬁne" con la ligatura fi


def test_match_regge_acapo_e_sillabazione():
    assert chunk_contiene_evidenza(A2, EV1)


def test_match_richiede_lo_stesso_documento():
    assert chunk_contiene_evidenza(A0, EV0)
    assert not chunk_contiene_evidenza(B0, EV0)


def test_match_falso_se_la_frase_non_c_e():
    assert not chunk_contiene_evidenza(A1, EV0)


# ---------------------------------------------------------------- recall e hit

CHUNKS = [A0, A1, B0, A2]   # EV0 e' in posizione 1, EV1 in posizione 4


def test_recall_dipende_dal_k():
    assert recall_at_k(CHUNKS, [EV0, EV1], 1) == 0.5
    assert recall_at_k(CHUNKS, [EV0, EV1], 3) == 0.5
    assert recall_at_k(CHUNKS, [EV0, EV1], 4) == 1.0


def test_hit_dipende_dal_k():
    assert hit_at_k(CHUNKS, [EV1], 3) == 0.0
    assert hit_at_k(CHUNKS, [EV1], 4) == 1.0


def test_recall_senza_evidenze_e_un_errore():
    with pytest.raises(ValueError):
        recall_at_k(CHUNKS, [], 5)


# ---------------------------------------------------------------- alternative (stesso fatto in piu' punti)

EV_CON_ALT = {
    "documento": "L2.pdf", "frase": "frase che non compare in nessun chunk",
    "alternative": [{"documento": "L1.pdf", "frase": "diagramma UML mostra include ed extend"}],
}


def test_fatto_trovato_tramite_una_alternativa():
    assert recall_at_k([A1], [EV_CON_ALT], 1) == 1.0          # A1 contiene l'alternativa


def test_fatto_con_alternative_conta_una_volta_sola():
    # EV0 e EV_CON_ALT sono 2 fatti; A0 soddisfa EV0 e A1 soddisfa EV_CON_ALT
    assert recall_at_k([A0], [EV0, EV_CON_ALT], 1) == 0.5
    assert recall_at_k([A0, A1], [EV0, EV_CON_ALT], 2) == 1.0


def test_fatto_non_trovato_se_nessuna_posizione_compare():
    assert recall_at_k([A0], [EV_CON_ALT], 1) == 0.0


def test_la_validazione_controlla_anche_le_alternative():
    ev = {"documento": "L1.pdf", "frase": "descrivono le interazioni tra utenti e sistema",
          "alternative": [{"documento": "L1.pdf", "frase": "questa alternativa non esiste nel documento"}]}
    problemi = valida_dataset([_domanda(evidenze=[ev])], TESTI)
    assert len(problemi) == 1 and "non trovata" in problemi[0]


# ---------------------------------------------------------------- validazione dataset

TESTI = {"L1.pdf": "I casi d'uso descrivono le interazioni tra utenti e sistema. "
                   "Il modello a cascata prevede fasi sequenziali."}


def _domanda(**kw):
    base = {"id": "q1", "domanda": "?", "rispondibile": True, "evidenze": [EV0]}
    base.update(kw)
    return base


def test_dataset_valido():
    assert valida_dataset([_domanda(), _domanda(id="q2", rispondibile=False, evidenze=[])], TESTI) == []


def test_frase_non_trovata():
    ev = {"documento": "L1.pdf", "frase": "questa frase non esiste nel documento"}
    problemi = valida_dataset([_domanda(evidenze=[ev])], TESTI)
    assert len(problemi) == 1 and "non trovata" in problemi[0]


def test_documento_sconosciuto():
    ev = {"documento": "L9.pdf", "frase": "descrivono le interazioni tra utenti e sistema"}
    problemi = valida_dataset([_domanda(evidenze=[ev])], TESTI)
    assert len(problemi) == 1 and "sconosciuto" in problemi[0]


def test_frase_troppo_lunga():
    testi = {"L1.pdf": "parola " * 40}
    ev = {"documento": "L1.pdf", "frase": "parola " * 16}   # 112 caratteri, ma presente nel testo
    problemi = valida_dataset([_domanda(evidenze=[ev])], testi)
    assert len(problemi) == 1 and "lunga" in problemi[0]


def test_frase_troppo_corta():
    ev = {"documento": "L1.pdf", "frase": "casi"}
    problemi = valida_dataset([_domanda(evidenze=[ev])], TESTI)
    assert len(problemi) == 1 and "corta" in problemi[0]


def test_coerenza_rispondibile_ed_evidenze():
    problemi = valida_dataset([
        _domanda(id="a", evidenze=[]),
        _domanda(id="b", rispondibile=False, evidenze=[EV0]),
    ], TESTI)
    assert any("senza evidenze" in p for p in problemi)
    assert any("non rispondibile ma ha evidenze" in p for p in problemi)


def test_id_duplicato_e_campo_mancante():
    problemi = valida_dataset([_domanda(), _domanda(), {"id": "x"}], TESTI)
    assert any("duplicato" in p for p in problemi)
    assert any("manca il campo 'domanda'" in p for p in problemi)


# ---------------------------------------------------------------- valuta + riassumi con pipeline finta

def _pipeline_finta(domanda):
    risposte = {
        "d1": {"hybrid": [A1, A0], "reranker": [A0], "filtro": [A0]},   # trova EV0 alla posizione 2 / 1 / 1
        "d2": {"hybrid": [A1], "reranker": [A1], "filtro": []},        # non trova niente, e il filtro rifiuta
        "d3": {"hybrid": [A1], "reranker": [A1], "filtro": []},        # fuori contesto, rifiutata
    }
    return risposte[domanda]


DOMANDE = [
    {"id": "q1", "domanda": "d1", "rispondibile": True, "evidenze": [EV0]},
    {"id": "q2", "domanda": "d2", "rispondibile": True, "evidenze": [EV0, EV1]},
    {"id": "q3", "domanda": "d3", "rispondibile": False, "evidenze": []},
]


def test_valuta_per_domanda():
    q1, q2, q3 = valuta(DOMANDE, _pipeline_finta)
    assert q1["metriche"]["hybrid@5"] == {"recall": 1.0, "hit": 1.0}
    assert q1["metriche"]["reranker@1"] == {"recall": 1.0, "hit": 1.0}
    assert q1["evidenze_perse_hybrid20"] == []
    assert q2["metriche"]["hybrid@20"] == {"recall": 0.0, "hit": 0.0}
    assert q2["evidenze_perse_hybrid20"] == [EV0["frase"], EV1["frase"]]
    assert "metriche" not in q3          # le non rispondibili non hanno recall


def test_riassunto():
    r = riassumi(valuta(DOMANDE, _pipeline_finta))
    assert r["n_rispondibili"] == 2 and r["n_non_rispondibili"] == 1
    assert r["metriche"]["hybrid@5"] == {"recall": 0.5, "hit": 0.5}
    assert r["metriche"]["filtro@5"] == {"recall": 0.5, "hit": 0.5}
    assert r["rifiuti_sbagliati"] == 1      # q2: rispondibile ma 0 chunk dopo il filtro
    assert r["rifiuti_corretti"] == 1       # q3: fuori contesto e rifiutata


# ---------------------------------------------------------------- tabella per l'analisi degli errori

def test_tabella_dettaglio_marca_rilevanti_posizioni_e_soglia():
    ibrida = [A1, A0, A2]                                    # ordine dell'hybrid
    riordinati = [dict(A0, score=2.0), dict(A1, score=-1.0), dict(A2, score=-3.0)]
    righe = tabella_dettaglio(ibrida, riordinati, [EV0], soglia=0, k_reranker=2).splitlines()
    assert len(righe) == 6                                   # intestazione + 3 chunk + 2 righe tratteggiate
    assert "* fatto 1" in righe[1] and righe[1].split()[:2] == ["1", "2"]   # A0: rer 1, hyb 2
    assert "soglia 0" in righe[2]                            # il filtro taglia prima di A1
    assert "fatto" not in righe[3]                           # A1 non contiene l'evidenza
    assert "fine dei primi 2" in righe[4]


def test_valuta_salva_lo_score_del_primo_chunk_del_reranker():
    pipeline = lambda d: {"hybrid": [A0], "reranker": [dict(A0, score=1.5), dict(A1, score=-2.0)], "filtro": [A0]}
    nessuno = lambda d: {"hybrid": [A0], "reranker": [], "filtro": []}
    assert valuta([DOMANDE[0]], pipeline)[0]["score_top1"] == 1.5
    assert valuta([DOMANDE[0]], nessuno)[0]["score_top1"] is None
    assert valuta([DOMANDE[0]], _pipeline_finta_senza_score)[0]["score_top1"] is None


def _pipeline_finta_senza_score(domanda):
    return {"hybrid": [A0], "reranker": [A0], "filtro": [A0]}   # chunk senza "score": non deve rompersi
