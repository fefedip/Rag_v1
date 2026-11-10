"""Metriche per valutare il retrieval del RAG.

Solo logica pura: niente modelli, niente Chroma. Si testa con pytest su dati finti.

FORMATO DEL DATASET (evaluation/questions.json): lista di oggetti

    {
      "id": "q01",
      "domanda": "Che cosa sono i casi d'uso?",
      "rispondibile": true,
      "evidenze": [
        {"documento": "nome_file.pdf", "frase": "frase breve copiata dal PDF"}
      ]
    }

- Una domanda non rispondibile ha "evidenze": [].
- "frase" e' un frammento del PDF (max 100 caratteri) che da solo basta a dire
  "qui c'e' la risposta". NON e' un ID di chunk: cosi' il dataset resta valido
  anche quando cambi chunker.
- Un chunk e' rilevante per un'evidenza se e' dello stesso documento e ne contiene la frase.
- Perche' max 100 caratteri: con chunking fixed-size e overlap 100, una frase lunga
  al massimo quanto l'overlap sta (circa) per intero in almeno un chunk, quindi
  non puo' "sparire" tagliata a meta' tra due chunk.

Un chunk, dentro questo modulo, e' un dizionario: {"id": ..., "testo": ..., "documento": ...}.
"""
import re
import unicodedata
from statistics import mean

MAX_LUNGHEZZA_FRASE = 100   # = overlap usato in add_collection.py
MIN_CARATTERI_UTILI = 15    # sotto questa soglia la frase e' troppo generica per identificare un punto

# (stadio della pipeline, k): per ognuno si calcolano recall e hit
STADI = (
    ("hybrid", 5), ("hybrid", 10), ("hybrid", 20),
    ("reranker", 1), ("reranker", 3), ("reranker", 5),
    ("filtro", 5),
)


# ---------------------------------------------------------------- match

def normalizza(testo):
    """Riduce un testo a una forma confrontabile: tiene solo lettere e cifre, in minuscolo.

    pypdf mette a-capo, spazi doppi, sillabazioni ("svi-\\nluppo") e a volte ligature
    ("fi" come un solo carattere) dove la frase scritta a mano non le ha. Eliminando
    tutto cio' che non e' alfanumerico, "client-server" e "client-\\nserver" diventano uguali.
    """
    testo = unicodedata.normalize("NFKC", testo).lower()   # NFKC: ligatura "fi" -> "fi"
    return re.sub(r"[\W_]+", "", testo)


def chunk_contiene_evidenza(chunk, evidenza):
    if chunk["documento"] != evidenza["documento"]:
        return False
    return normalizza(evidenza["frase"]) in normalizza(chunk["testo"])


def evidenze_trovate(chunks, evidenze):
    """Insieme degli indici delle evidenze coperte da almeno un chunk della lista."""
    trovate = set()
    for i, evidenza in enumerate(evidenze):
        for chunk in chunks:
            if chunk_contiene_evidenza(chunk, evidenza):
                trovate.add(i)
                break
    return trovate


# ---------------------------------------------------------------- metriche

def recall_at_k(chunks, evidenze, k):
    """Frazione delle evidenze attese trovate nei primi k chunk."""
    if not evidenze:
        raise ValueError("recall non definita senza evidenze (domanda non rispondibile?)")
    return len(evidenze_trovate(chunks[:k], evidenze)) / len(evidenze)


def hit_at_k(chunks, evidenze, k):
    """1.0 se almeno un'evidenza e' nei primi k chunk, altrimenti 0.0."""
    return 1.0 if evidenze_trovate(chunks[:k], evidenze) else 0.0


# ---------------------------------------------------------------- validazione dataset

def valida_dataset(domande, testi_documenti):
    """Controlla che il dataset sia coerente con i PDF. Ritorna la lista dei problemi (vuota = ok).

    testi_documenti: {nome_file: testo estratto}. Cosi' una frase sbagliata o copiata male
    viene scoperta subito, non a meta' valutazione con un recall inspiegabilmente basso.
    """
    problemi = []
    visti = set()
    testi_norm = {nome: normalizza(testo) for nome, testo in testi_documenti.items()}

    for pos, d in enumerate(domande, start=1):
        qid = d.get("id", f"#{pos}")
        campi_mancanti = [c for c in ("id", "domanda", "rispondibile", "evidenze") if c not in d]
        for campo in campi_mancanti:
            problemi.append(f"{qid}: manca il campo '{campo}'")
        if campi_mancanti:
            continue

        if qid in visti:
            problemi.append(f"{qid}: id duplicato")
        visti.add(qid)

        if not isinstance(d["rispondibile"], bool):
            problemi.append(f"{qid}: 'rispondibile' deve essere true o false")
            continue
        if d["rispondibile"] and not d["evidenze"]:
            problemi.append(f"{qid}: rispondibile ma senza evidenze")
        if not d["rispondibile"] and d["evidenze"]:
            problemi.append(f"{qid}: non rispondibile ma ha evidenze")

        for ev in d["evidenze"]:
            nome = ev.get("documento")
            frase = ev.get("frase", "")
            if nome not in testi_norm:
                problemi.append(f"{qid}: documento sconosciuto '{nome}'")
                continue
            if len(frase) > MAX_LUNGHEZZA_FRASE:
                problemi.append(f"{qid}: frase piu' lunga di {MAX_LUNGHEZZA_FRASE} caratteri")
            frase_norm = normalizza(frase)
            if len(frase_norm) < MIN_CARATTERI_UTILI:
                problemi.append(f"{qid}: frase troppo corta/generica: '{frase}'")
            elif frase_norm not in testi_norm[nome]:
                problemi.append(f"{qid}: frase non trovata in '{nome}': '{frase}'")
    return problemi


# ---------------------------------------------------------------- esecuzione e riassunto

def valuta(domande, pipeline):
    """Esegue la pipeline su ogni domanda e calcola le metriche per domanda.

    pipeline(domanda) deve ritornare {"hybrid": [chunk], "reranker": [chunk], "filtro": [chunk]}
    (liste di chunk-dizionario, gia' ordinate). Iniettarla come parametro permette di
    testare tutta la logica con una pipeline finta.
    """
    risultati = []
    for d in domande:
        out = pipeline(d["domanda"])
        r = {
            "id": d["id"],
            "domanda": d["domanda"],
            "rispondibile": d["rispondibile"],
            "chunk_dopo_filtro": len(out["filtro"]),
            "id_chunk": {stadio: [c["id"] for c in out[stadio]] for stadio in out},
        }
        if d["rispondibile"]:
            r["metriche"] = {
                f"{stadio}@{k}": {
                    "recall": recall_at_k(out[stadio], d["evidenze"], k),
                    "hit": hit_at_k(out[stadio], d["evidenze"], k),
                }
                for stadio, k in STADI
            }
            trovate = evidenze_trovate(out["hybrid"][:20], d["evidenze"])
            r["evidenze_perse_hybrid20"] = [
                ev["frase"] for i, ev in enumerate(d["evidenze"]) if i not in trovate
            ]
        risultati.append(r)
    return risultati


def riassumi(risultati):
    """Medie sulle domande rispondibili + conteggio dei rifiuti (nessun chunk dopo il filtro)."""
    rispondibili = [r for r in risultati if r["rispondibile"]]
    non_rispondibili = [r for r in risultati if not r["rispondibile"]]

    riassunto = {
        "n_rispondibili": len(rispondibili),
        "n_non_rispondibili": len(non_rispondibili),
        "rifiuti_sbagliati": sum(1 for r in rispondibili if r["chunk_dopo_filtro"] == 0),
        "rifiuti_corretti": sum(1 for r in non_rispondibili if r["chunk_dopo_filtro"] == 0),
        "metriche": {},
    }
    if rispondibili:
        for stadio, k in STADI:
            chiave = f"{stadio}@{k}"
            riassunto["metriche"][chiave] = {
                "recall": mean(r["metriche"][chiave]["recall"] for r in rispondibili),
                "hit": mean(r["metriche"][chiave]["hit"] for r in rispondibili),
            }
    return riassunto
