
"""Controllo delle differenze tra gruppi SQL divulgati."""


class ControlloPrivacy:

    def __init__(self, soglia=10):
        self.soglia = soglia
        self.storico = set()

    @staticmethod
    def pazienti(coorte):
        return {
            id_paziente
            for _, id_paziente in coorte
        }

    def piccola(self, insieme):
        return 0 < len(insieme) < self.soglia

    def differenza_pericolosa(self, a, b):
        pazienti_a = self.pazienti(a)
        pazienti_b = self.pazienti(b)

        return any(
            self.piccola(gruppo)
            for gruppo in (
                pazienti_a - pazienti_b,
                pazienti_b - pazienti_a,
                self.pazienti(a - b),
                self.pazienti(b - a)
            )
        )

    def verifica_e_registra(self, coorti):
        nuove = {
            frozenset(coorte)
            for coorte in coorti
        }

        provvisorio = self.storico.copy()

        for coorte in nuove:
            if len(self.pazienti(coorte)) < self.soglia:
                return False

            if any(
                self.differenza_pericolosa(
                    coorte, precedente
                )
                for precedente in provvisorio
            ):
                return False

            provvisorio.add(coorte)

        self.storico = provvisorio
        return True
