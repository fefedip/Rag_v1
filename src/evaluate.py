"""Valutazione del retrieval del RAG.

Da lanciare dalla radice del progetto (serve per il percorso relativo di vector_store/):

    python src/evaluate.py --check                 # controlla solo il dataset contro i PDF
    python src/evaluate.py                         # valuta la pipeline (nome run: baseline)
    python src/evaluate.py --nome ricorsivo        # etichetta il run, utile per confrontare chunker
    python src/evaluate.py --dettaglio q09         # analisi errori: i 20 candidati di UNA domanda, con score

Il formato del dataset e' descritto in eval_metrics.py.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import config

from eval_metrics import STADI, riassumi, tabella_dettaglio, valida_dataset, valuta

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "evaluation" / "questions.json"
OUTPUT_DIR = ROOT / "evaluation" / "results"
CARTELLA_PDF = ROOT / "data" / "ingegneria_software"



def leggi_pdf(cartella):
    """{nome_file: testo} per ogni PDF della cartella, con la stessa estrazione di document_loader."""
    from pypdf import PdfReader

    testi = {}
    for file in sorted(Path(cartella).glob("*.pdf")):
        reader = PdfReader(file)
        testi[file.name] = "\n".join((pagina.extract_text() or "") for pagina in reader.pages)
    return testi


def _a_dict(chunk):
    """Dalla tupla (punteggio, id, testo, posizione, metadati) al dizionario usato da eval_metrics."""
    return {"id": chunk[1], "testo": chunk[2], "documento": chunk[4]["documento"], "score": float(chunk[0])}


def candidati_completi(domanda):
    """I 20 candidati dell'hybrid e gli stessi 20 riordinati dal reranker (con score), per l'analisi errori."""
    from hybrid_search import fondi_rrf
    from reranker import reranker

    ibrida = fondi_rrf(domanda, config.NUM_RESULT_IBRIDA)
    riordinati = reranker(domanda, ibrida, config.NUM_RESULT_IBRIDA)
    return [_a_dict(c) for c in ibrida], [_a_dict(c) for c in riordinati]


def pipeline_reale(domanda):
    """Hybrid (top 20) -> reranker (top 5) -> filtro: gli stessi passi di rag_pipeline.py, senza LLM."""
    from hybrid_search import fondi_rrf
    from reranker import filtra_risultati, reranker

    ibrida = fondi_rrf(domanda, config.NUM_RESULT_IBRIDA)
    riordinati = reranker(domanda, ibrida, config.NUM_RESULT_FINALI)
    filtrati = filtra_risultati(riordinati, config.SOGLIA, config.NUM_RESULT_FINALI)
    return {
        "hybrid": [_a_dict(c) for c in ibrida],
        "reranker": [_a_dict(c) for c in riordinati],
        "filtro": [_a_dict(c) for c in filtrati],
    }


def stampa_riassunto(riassunto):
    print(f"\nDomande rispondibili: {riassunto['n_rispondibili']} | "
          f"non rispondibili: {riassunto['n_non_rispondibili']}")
    if riassunto["metriche"]:
        print(f"\n{'stadio':<10}{'k':>3}{'recall':>9}{'hit':>7}")
        for stadio, k in STADI:
            m = riassunto["metriche"][f"{stadio}@{k}"]
            print(f"{stadio:<10}{k:>3}{m['recall']:>9.2f}{m['hit']:>7.2f}")
    print(f"\nRifiuti sbagliati (rispondibili con 0 chunk dopo il filtro): "
          f"{riassunto['rifiuti_sbagliati']}/{riassunto['n_rispondibili']}")
    print(f"Rifiuti corretti (non rispondibili con 0 chunk dopo il filtro): "
          f"{riassunto['rifiuti_corretti']}/{riassunto['n_non_rispondibili']}")


def stampa_score_top1(risultati):
    """Score del primo chunk di ogni domanda, dal piu' alto al piu' basso: serve a scegliere la soglia."""
    print(f"\nScore del primo chunk (reranker@1) per domanda, SOGLIA = {config.SOGLIA}")
    print(f"{'id':<5}{'tipo':<16}{'score':>8}  tenuta dal filtro?")
    for r in sorted(risultati, key=lambda r: -(r["score_top1"] if r["score_top1"] is not None else -1e9)):
        tipo = "con risposta" if r["rispondibile"] else "fuori contesto"
        tenuta = "si" if r["chunk_dopo_filtro"] > 0 else "no (rifiutata)"
        print(f"{r['id']:<5}{tipo:<16}{r['score_top1']:>8.2f}  {tenuta}")


def main():
    parser = argparse.ArgumentParser(description="Valuta il retrieval del RAG sul dataset di domande.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--check", action="store_true", help="valida solo il dataset contro i PDF, poi esce")
    parser.add_argument("--nome", default="baseline", help="etichetta del run (finisce nel nome del file)")
    parser.add_argument("--dettaglio", metavar="ID", help="mostra i 20 candidati di una domanda (es. q09) e esce")
    args = parser.parse_args()

    if not args.dataset.exists():
        sys.exit(f"Dataset non trovato: {args.dataset}")
    domande = json.loads(args.dataset.read_text(encoding="utf-8"))

    testi = leggi_pdf(CARTELLA_PDF)
    problemi = valida_dataset(domande, testi)
    if problemi:
        print("Il dataset ha dei problemi:")
        for p in problemi:
            print(f"  - {p}")
        if any("sconosciuto" in p for p in problemi):
            print(f"\nDocumenti trovati in {CARTELLA_PDF}:")
            for nome in testi:
                print(f"  {nome}")
        sys.exit(1)
    print(f"Dataset ok: {len(domande)} domande.")
    if args.check:
        return

    if args.dettaglio:
        domanda = next((d for d in domande if d["id"] == args.dettaglio), None)
        if domanda is None:
            sys.exit(f"Nessuna domanda con id {args.dettaglio}")
        ibrida, riordinati = candidati_completi(domanda["domanda"])
        print(f"\n{domanda['id']}: {domanda['domanda']}")
        for n, ev in enumerate(domanda["evidenze"], start=1):
            print(f"  fatto {n}: {ev['frase']}")
        print()
        print(tabella_dettaglio(ibrida, riordinati, domanda["evidenze"], config.SOGLIA))
        return

    risultati = valuta(domande, pipeline_reale)
    riassunto = riassumi(risultati)
    stampa_riassunto(riassunto)
    stampa_score_top1(risultati)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ora = datetime.now().strftime("%Y%m%d_%H%M%S")
    percorso = OUTPUT_DIR / f"{args.nome}_{ora}.json"
    payload = {
        "nome": args.nome,
        "creato_il": datetime.now().isoformat(timespec="seconds"),
        "soglia": config.SOGLIA,
        "riassunto": riassunto,
        "dettaglio": risultati,
    }
    percorso.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSalvato: {percorso}")


if __name__ == "__main__":
    main()
