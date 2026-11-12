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
- Ogni evidenza e' un FATTO necessario alla risposta. Se lo stesso fatto e' scritto in piu'
  punti (corpo della lezione, riepilogo, risposte di autoverifica) si elencano le altre
  posizioni in "alternative": il fatto conta come trovato se ne compare UNA qualsiasi.
  Senza questo, recuperare il riepilogo invece del paragrafo verrebbe contato come errore.

      {"documento": "L4.pdf", "frase": "...",
       "alternative": [{"documento": "L4.pdf", "frase": "..."}]}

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


def luoghi(evidenza):
    """Tutte le posizioni equivalenti di un fatto: quella principale + le alternative."""
    return [evidenza] + evidenza.get("alternative", [])


def evidenze_trovate(chunks, evidenze):
    """Insieme degli indici dei fatti coperti da almeno un chunk della lista (in una posizione qualsiasi)."""
    trovate = set()
    for i, evidenza in enumerate(evidenze):
        if any(chunk_contiene_evidenza(chunk, luogo) for luogo in luoghi(evidenza) for chunk in chunks):
            trovate.add(i)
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
            if not isinstance(ev.get("alternative", []), list):
                problemi.append(f"{qid}: 'alternative' deve essere una lista")
                continue
            for luogo in luoghi(ev):
                nome = luogo.get("documento")
                frase = luogo.get("frase", "")
                if nome not in testi_norm:
                    problemi.append(f"{qid}: documento sconosciuto '{nome}'")
                    continue
                if len(frase) > MAX_LUNGHEZZA_FRASE:
                    problemi.append(f"{qid}: frase piu' lunga di {MAX_LUNGHEZZA_FRASE} caratteri: '{frase}'")
                frase_norm = normalizza(frase)
                if len(frase_norm) < MIN_CARATTERI_UTILI:
                    problemi.append(f"{qid}: frase troppo corta/generica: '{frase}'")
                elif frase_norm not in testi_norm[nome]:
                    problemi.append(f"{qid}: frase non trovata in '{nome}': '{frase}'")
    return problemi


# ---------------------------------------------------------------- analisi degli errori

def tabella_dettaglio(ibrida, riordinati, evidenze, soglia, anteprima=90, k_reranker=5):
    """Testo per capire cosa e' successo su UNA domanda.

    ibrida: i 20 candidati nell'ordine dell'hybrid.
    riordinati: gli stessi 20 nell'ordine del reranker, ognuno con il suo "score".
    Per ogni chunk mostra la posizione al reranker, quella all'hybrid, lo score e se
    contiene un fatto atteso ("* fatto N"). Due righe tratteggiate segnano dove finiscono
    i primi k_reranker e da dove il filtro scarta per soglia.
    """
    rank_ibrida = {c["id"]: i for i, c in enumerate(ibrida, start=1)}
    righe = [f"{'rer':>4} {'hyb':>4} {'score':>8}  {'rilevante':<11} chunk"]
    soglia_segnata = False
    for i, c in enumerate(riordinati, start=1):
        if i == k_reranker + 1:
            righe.append("-" * 25 + f" fine dei primi {k_reranker} del reranker " + "-" * 25)
        if not soglia_segnata and c["score"] < soglia:
            righe.append("-" * 25 + f" soglia {soglia}: il filtro scarta da qui in giu' " + "-" * 25)
            soglia_segnata = True
        fatti = [str(n) for n, ev in enumerate(evidenze, start=1)
                 if any(chunk_contiene_evidenza(c, luogo) for luogo in luoghi(ev))]
        marcatore = f"* fatto {','.join(fatti)}" if fatti else ""
        testo = " ".join(c["testo"].split())[:anteprima]
        righe.append(f"{i:>4} {rank_ibrida.get(c['id'], '-'):>4} {c['score']:>8.2f}  {marcatore:<11} {testo}")
    return "\n".join(righe)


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
            # score del primo chunk dopo il reranker: e' quello che decide se il filtro rifiuta la domanda
            "score_top1": out["reranker"][0].get("score") if out["reranker"] else None,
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
