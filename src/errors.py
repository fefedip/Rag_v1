class RagError(Exception):
    pass


class LLMError(RagError):
    pass


class CollectionError(RagError):
    def __init__(self, messaggio="La collection non contiene documenti indicizzati."):
        super().__init__(messaggio)


class LLMNonDisponibile(LLMError):
    def __init__(self, messaggio="Impossibile connettersi a Ollama. Verifica che il servizio sia avviato."):
        super().__init__(messaggio)


class LLMTimeout(LLMError):
    def __init__(self, messaggio="Ollama ha impiegato troppo tempo a rispondere. Riprova più tardi."):
        super().__init__(messaggio)


class LLMRispostaNonValida(LLMError):
    def __init__(self, messaggio="Ollama ha restituito una risposta non valida."):
        super().__init__(messaggio)