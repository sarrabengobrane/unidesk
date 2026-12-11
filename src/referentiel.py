"""Référentiel des classes : cycle -> filière (formation) -> classe."""

from typing import NamedTuple


class Classe(NamedTuple):
    """Une classe de l'établissement."""

    code: str
    libelle: str
    annee: int
    formation: str
    cycle: str

    @property
    def affichage(self) -> str:
        """Texte présenté à l'étudiant."""
        return self.code if self.libelle == self.code else f"{self.code} — {self.libelle}"


CYCLES: tuple[str, ...] = ("Ingénierie", "Licence", "Mastère")

CLASSES: tuple[Classe, ...] = (
    Classe("1ING", "1ING - Tronc commun", 1, "IDL", "Ingénierie"),
    Classe("2IDISC", "2IDISC", 2, "IDISC", "Ingénierie"),
    Classe("2IDL", "2 Ingénierie Développement Logiciel", 2, "IDL", "Ingénierie"),
    Classe("2ISEOC", "2ISEOC", 2, "ISEOC", "Ingénierie"),
    Classe("3IDISC", "3IDISC", 3, "IDISC", "Ingénierie"),
    Classe("3IDL", "3 Ingénierie Développement Logiciel", 3, "IDL", "Ingénierie"),
    Classe("3ISEOC", "3ISEOC", 3, "ISEOC", "Ingénierie"),
    Classe("INFOSUP", "1 Prépa Intégré", 1, "INFOSUP", "Ingénierie"),
    Classe("L1CE", "1 Licence Computer Engineering", 1, "CE", "Licence"),
    Classe("L1GLSI", "1 Licence Génie Logiciel et Système Intelligent", 1, "GLSI", "Licence"),
    Classe("L2CS", "2 Licence Computer Science", 2, "CS", "Licence"),
    Classe("L2IRS", "2 Licence Réseaux et Services", 2, "IRS", "Licence"),
    Classe("L2SE", "2 Licence Systèmes Embarqués", 2, "SE", "Licence"),
    Classe("L3CS", "3 Licence Computer Science", 3, "CS", "Licence"),
    Classe("L3IRS", "L3IRS", 3, "IRS", "Licence"),
    Classe("L3SE", "3 Licence Systèmes Embarqués", 3, "SE", "Licence"),
    Classe("M1MDL", "M1MDL", 1, "MDL", "Mastère"),
    Classe("M1MP2L", "M1MP2L", 1, "MP2L", "Mastère"),
    Classe("M1R", "M1R", 1, "MR", "Mastère"),
    Classe("M1SIIOT", "M1SIIOT", 1, "MSIIOT", "Mastère"),
    Classe("M1SSII", "1 Mastere SSII", 1, "SSII", "Mastère"),
    Classe("M1SSII-FAD", "1 Mastere SSII FAD", 1, "SSII-FAD", "Mastère"),
    Classe("M2GL", "M2R-GL", 2, "MR", "Mastère"),
    Classe("M2MDL", "M2MDL", 2, "MDL", "Mastère"),
    Classe("M2MP2L", "M2MP2L", 2, "MP2L", "Mastère"),
    Classe("M2SIIOT", "M2SIIOT", 2, "MSIIOT", "Mastère"),
    Classe("M2SIIVA", "M2SIIVA", 2, "MR", "Mastère"),
    Classe("M2SSII", "2 Mastere SSII", 2, "SSII", "Mastère"),
    Classe("M2SSII-FAD", "2 Mastere Sécurité SII", 2, "SSII-FAD", "Mastère"),
)


def formations(cycle: str) -> list[str]:
    """Filières d'un cycle, dans l'ordre d'apparition."""
    return list(dict.fromkeys(c.formation for c in CLASSES if c.cycle == cycle))


def classes_de(cycle: str, formation: str) -> list[Classe]:
    """Classes d'une filière, triées par année."""
    return sorted(
        (c for c in CLASSES if c.cycle == cycle and c.formation == formation),
        key=lambda c: c.annee,
    )


def toutes_les_formations() -> list[str]:
    """Toutes les filières, sans doublon, triées alphabétiquement."""
    return sorted({c.formation for c in CLASSES})
