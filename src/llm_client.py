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

    risposta = requests.post("http://127.0.0.1:11434/api/chat", json = payload, timeout = 180)

    risposta.raise_for_status()

    dati = risposta.json()

    print("\n--- METRICHE OLLAMA ---")
    print(f"Caricamento: {dati.get('load_duration', 0) / 1e9:.3f}s")
    print(f"Elaborazione prompt: {dati.get('prompt_eval_duration', 0) / 1e9:.3f}s")
    print(f"Generazione: {dati.get('eval_duration', 0) / 1e9:.3f}s")
    print(f"Token input: {dati.get('prompt_eval_count')}")
    print(f"Token output: {dati.get('eval_count')}")

    return dati["message"]["content"]


if __name__ == "__main__":
    domanda = "Che cosa sono i casi d'uso?"

    contesto = (
        "[Fonte 1]\n"
        "I casi d'uso descrivono le interazioni "
        "tra utenti e sistema."
    )

    risposta = genera_risposta(domanda, contesto)

    print(risposta)
