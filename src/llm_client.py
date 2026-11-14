from errors import LLMTimeout, LLMRispostaNonValida, LLMNonDisponibile
from prompt_builder import costruisci_prompt
from prompt_builder import SYSTEM_PROMPT
import requests

def genera_risposta(domanda, contesto):
    prompt = costruisci_prompt(domanda, contesto)

    payload = {
    "model": "qwen3:4b-instruct",
    "messages": [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
    "stream": False,
    "think": False
}
    try:
        risposta = requests.post("http://127.0.0.1:11434/api/chat", json = payload, timeout = 180)
    except requests.exceptions.Timeout as e:
        raise LLMTimeout("Il modello non ha risposto entro 180 secondi") from e
    except requests.exceptions.ConnectionError as e:
        raise LLMNonDisponibile("Impossibile contattare Ollama: è avviato?") from e

    try:
        risposta.raise_for_status()

        dati = risposta.json()

        return dati["message"]["content"]
    except requests.exceptions.HTTPError as e:
        raise LLMRispostaNonValida(
            f"Errore HTTP, lo status è {risposta.status_code}"
            ) from e
    except requests.exceptions.JSONDecodeError as e:
        raise LLMRispostaNonValida("Il corpo non è JSON valido") from e
    except (KeyError, TypeError) as e:
        raise LLMRispostaNonValida(
            "La risposta JSON di Ollama non ha la struttura prevista"
        ) from e

if __name__ == "__main__":
    domanda = "Che cosa sono i casi d'uso?"

    contesto = (
        "[Fonte 1]\n"
        "I casi d'uso descrivono le interazioni "
        "tra utenti e sistema."
    )

    risposta = genera_risposta(domanda, contesto)

    print(risposta)
