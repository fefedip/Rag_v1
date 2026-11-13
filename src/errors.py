class RagError(Exception):
    pass

class LLMError(RagError):
    pass

class CollectionError(RagError):
    pass

class LLMNonDisponibile(LLMError):
    pass

class TimError(LLMError):
    pass

class RISPOSTAAnomala(LLMError):
    pass


