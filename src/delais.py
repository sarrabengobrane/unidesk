"""Délai cible par service : échéance et indicateur de retard (sans jours fériés)."""

from datetime import datetime, timedelta


def echeance(ticket: dict) -> datetime:
    """Date limite : création du ticket + délai cible de son service."""
    return datetime.fromisoformat(ticket["date_creation"]) + timedelta(
        hours=ticket["delai_heures"])


def en_retard(ticket: dict, maintenant: datetime | None = None) -> bool:
    """Un ticket non résolu est en retard une fois son échéance dépassée."""
    if ticket["statut"] == "Résolu":
        return False
    return (maintenant or datetime.now()) > echeance(ticket)


def libelle_delai(heures: int) -> str:
    """Affichage court : « 3 j » pour un multiple de 24 h, sinon « 36 h »."""
    return f"{heures // 24} j" if heures % 24 == 0 else f"{heures} h"
