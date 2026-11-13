import pytest
import requests

import llm_client
from errors import LLMError, LLMNonDisponibile, RagError, RISPOSTAAnomala, TimError


class RispostaFinta:
    """Fa le veci dell'oggetto che ritorna requests.post."""

    def __init__(self, status=200, dati=None, errore_json=None):
        self.status_code = status
        self._dati = dati
        self._errore_json = errore_json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"status {self.status_code}")

    def json(self):
        if self._errore_json:
            raise self._errore_json
        return self._dati


def post_che_ritorna(risposta):
    return lambda *args, **kwargs: risposta


def post_che_solleva(errore):
    def finta(*args, **kwargs):
        raise errore
    return finta


def chiama(monkeypatch, post):
    """Sostituisce requests.post dentro llm_client e chiama genera_risposta."""
    monkeypatch.setattr(llm_client.requests, "post", post)
    return llm_client.genera_risposta("domanda", "contesto")


# ------------------------------------------------------------- caso normale

def test_risposta_valida(monkeypatch):
    ok = RispostaFinta(dati={"message": {"content": "ciao"}})
    assert chiama(monkeypatch, post_che_ritorna(ok)) == "ciao"


# ------------------------------------------------------------- errori di rete

def test_ollama_spento(monkeypatch):
    originale = requests.exceptions.ConnectionError("rifiutata")
    with pytest.raises(LLMNonDisponibile) as info:
        chiama(monkeypatch, post_che_solleva(originale))
    assert info.value.__cause__ is originale          # il "from e" conserva la causa


def test_timeout_non_e_scambiato_per_ollama_spento(monkeypatch):
    with pytest.raises(TimError) as info:
        chiama(monkeypatch, post_che_solleva(requests.exceptions.ReadTimeout("lento")))
    assert not isinstance(info.value, LLMNonDisponibile)


# ------------------------------------------------------------- risposta anomala

def test_status_500(monkeypatch):
    with pytest.raises(RISPOSTAAnomala) as info:
        chiama(monkeypatch, post_che_ritorna(RispostaFinta(status=500)))
    assert "500" in str(info.value)                   # il messaggio contiene lo status vero


def test_corpo_non_json(monkeypatch):
    rotta = RispostaFinta(errore_json=requests.exceptions.JSONDecodeError("x", "", 0))
    with pytest.raises(RISPOSTAAnomala):
        chiama(monkeypatch, post_che_ritorna(rotta))


def test_json_senza_il_campo_message(monkeypatch):
    with pytest.raises(RISPOSTAAnomala):
        chiama(monkeypatch, post_che_ritorna(RispostaFinta(dati={"error": "modello non trovato"})))


def test_json_che_e_una_lista(monkeypatch):
    with pytest.raises(RISPOSTAAnomala):
        chiama(monkeypatch, post_che_ritorna(RispostaFinta(dati=[])))


# ------------------------------------------------------------- l'albero

@pytest.mark.parametrize("errore", [LLMNonDisponibile, TimError, RISPOSTAAnomala])
def test_tutti_gli_errori_dell_llm_si_catturano_a_gruppo(errore):
    assert issubclass(errore, LLMError)
    assert issubclass(errore, RagError)