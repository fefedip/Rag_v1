import chunking
import pytest

def test_chunk_text_overlap_invalido():
    with pytest.raises(ValueError):
        chunking.chunk_text("ABCDEFGHIJ", "Test", chunk_size=10, overlap=10)
    
    

def test_chunk_text():
    testo = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    nome = "Test"
    chunk_size = 10
    overlap = 3

    chunk_list = chunking.chunk_text(testo, nome, chunk_size, overlap)

    assert len(chunk_list) == 4

    assert chunk_list[0].testo == "ABCDEFGHIJ"
    assert chunk_list[1].testo == "HIJKLMNOPQ"
    assert chunk_list[2].testo == "OPQRSTUVWX"
    assert chunk_list[3].testo == "VWXYZ"

    assert len(chunk_list[0].testo) == 10
    assert len(chunk_list[1].testo) == 10
    assert len(chunk_list[2].testo) == 10
    assert len(chunk_list[3].testo) == 5

    assert chunk_list[0].documento == "Test"

    assert chunk_list[0].indice == 0
    assert chunk_list[1].indice == 1
    assert chunk_list[2].indice == 2
    assert chunk_list[3].indice == 3

def test_chunk_text_empty():
    testo = ""
    nome = "Test"
    chunk_size = 10
    overlap = 3

    chunk_list = chunking.chunk_text(testo, nome, chunk_size, overlap)

    assert len(chunk_list) == 0
    assert chunk_list == []

def test_chunk_text_paragraph():
    testo = "Primo paragrafo.\n\nSecondo paragrafo.\n\n\nTerzo paragrafo."
    nome = "test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)
    
    assert len(chunk_list) == 3

    assert chunk_list[0].testo == "Primo paragrafo."
    assert chunk_list[1].testo == "Secondo paragrafo."
    assert chunk_list[2].testo == "Terzo paragrafo."

    assert chunk_list[0].documento == "test"

    assert chunk_list[0].indice == 0
    assert chunk_list[1].indice == 1
    assert chunk_list[2].indice == 2
    


def test_chunk_text_paragraph_empty():
    
    testo = ""
    nome = "test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)
    
    assert len(chunk_list) == 0

    assert chunk_list == []

def test_chunk_text_paragraph_newline_pari():
    testo = "Primo paragrafo\n\nSecondo paragrafo\n\nTerzo paragrafo"
    nome = "Test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)

    assert len(chunk_list) == 3
    assert chunk_list[0].testo == "Primo paragrafo"
    assert chunk_list[1].testo == "Secondo paragrafo"
    assert chunk_list[2].testo == "Terzo paragrafo"

    assert chunk_list[0].indice == 0
    assert chunk_list[1].indice == 1
    assert chunk_list[2].indice == 2
    


def test_chunk_text_paragraph_newline_dispari():
    testo = "Primo paragrafo\n\n\nSecondo paragrafo"
    nome = "Test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)

    assert len(chunk_list) == 2
    assert chunk_list[0].testo == "Primo paragrafo"
    assert chunk_list[1].testo == "Secondo paragrafo"

    assert chunk_list[0].indice == 0
    assert chunk_list[1].indice == 1

def test_chunk_text_paragraph_one_paragraph():

    testo = "Primo paragrafo ed unico paragrafo"
    nome = "Test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)

    assert len(chunk_list) == 1
    assert chunk_list[0].testo == "Primo paragrafo ed unico paragrafo"

    assert chunk_list[0].indice == 0

def test_chunk_text_paragraph_solo_spazi():
    testo = "\n\n   \n\n"
    nome = "Test"

    chunk_list = chunking.chunk_text_paragraph(testo, nome)

    assert len(chunk_list) == 0
    assert chunk_list == []