import sys

from rag_pipeline import rispondi
from errors import *

MAX = 2


def loop():
    while True:
        try:
            domanda = input("Cosa vuoi sapere? Digita la domanda o digita 'esci' per uscire \n")
            if domanda.strip():
                if domanda.lower() == "esci":
                    print("Uscendo...")
                    break

                try:
                    risposta = rispondi_a(domanda)
                    print(risposta)
                    print("\n")
                except LLMNonDisponibile as e:
                    print(e)
                    print("Avvia Ollama")
                    sys.exit(1)
                except (LLMTimeout, LLMRispostaNonValida) as e:
                    print(e)
                except CollectionError as e:
                    print(e)
                    break
                except RagError as e:
                    print(e)
        except (EOFError, KeyboardInterrupt) as e:
            break

def rispondi_a(domanda):
    for tentativo in range(1, MAX + 1):
        try: 
            risposta = rispondi(domanda)
            return risposta
        except (LLMTimeout, LLMRispostaNonValida):
            if tentativo == MAX:
                raise
            print(f"Tentativo {tentativo}/{MAX} fallito, riprovo...")


if __name__ == "__main__":
    loop()
