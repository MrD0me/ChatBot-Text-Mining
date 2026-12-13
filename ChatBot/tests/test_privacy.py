
from atlas.sql.privacy import ControlloPrivacy


def coorte(n):
    return {
        (i, f"P{i}")
        for i in range(n)
    }


def test_blocca_differenza_piccola():
    controllo = ControlloPrivacy()

    assert controllo.verifica_e_registra([coorte(100)])
    assert not controllo.verifica_e_registra([coorte(93)])

    assert controllo.storico == {
        frozenset(coorte(100))
    }


def test_differenza_ammessa():
    controllo = ControlloPrivacy()

    assert controllo.verifica_e_registra([coorte(100)])
    assert controllo.verifica_e_registra([coorte(90)])
    assert controllo.verifica_e_registra([coorte(90)])


def test_visite_ripetute():
    controllo = ControlloPrivacy()

    base = coorte(20)

    estesa = base | {
        (100 + i, "P0")
        for i in range(30)
    }

    assert controllo.verifica_e_registra([base])
    assert not controllo.verifica_e_registra([estesa])


def test_raggruppamento_atomico():
    controllo = ControlloPrivacy()

    assert not controllo.verifica_e_registra([
        coorte(100),
        coorte(93)
    ])

    assert not controllo.storico


def test_gruppo_sotto_soglia():
    controllo = ControlloPrivacy()

    assert not controllo.verifica_e_registra([coorte(9)])
