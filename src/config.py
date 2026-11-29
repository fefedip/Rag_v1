SOGLIA = -3.0 #Decisa dai risultati dell'evaluation.
"""
Con soglia 0 il filtro rifiutava 3 delle 7 domande del held-out che avevano una risposta, cioè proprio le più colloquiali.
Il motivo è che lo score del cross-encoder non è calibrato: domande formulate in modo diverso ricevono score su scale diverse.
Il buco tra le due famiglie era questo: le domande con risposta avevano il primo chunk tra -2.63 e +10.7, 
quelle fuori contesto tra -3.18 e -6.53. In mezzo restano 0.55 punti.
Pero' l'ho tarato solo sule 27 domande, questo e' il limite attuale
"""
NUM_RESULT_IBRIDA = 20
NUM_RESULT_FINALI = 5