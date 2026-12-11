"""Constantes partagées par toutes les couches de l'application."""

from pathlib import Path

RACINE: Path = Path(__file__).resolve().parent.parent
CHEMIN_DATASET: Path = RACINE / "data" / "tickets_dataset.csv"
CHEMIN_MODELE: Path = RACINE / "models" / "classificateur.joblib"
CHEMIN_BASE: Path = RACINE / "data" / "tickets.db"

SERVICES: tuple[str, ...] = ("Scolarité", "Bourse", "Technique", "Bibliothèque")
URGENCES: tuple[str, ...] = ("Faible", "Moyenne", "Haute")
STATUTS: tuple[str, ...] = ("Nouveau", "En cours", "Résolu")

# Sous ce seuil de confiance sur le service, le ticket attend la validation de l'admin.
SEUIL_CONFIANCE: float = 0.60

# Valeurs par défaut du délai cible et de la capacité journalière d'un service.
DELAI_DEFAUT_HEURES: int = 72
CAPACITE_DEFAUT: int = 10

ADMIN_IDENTIFIANT_DEFAUT: str = "admin"
ADMIN_MOT_DE_PASSE_DEFAUT: str = "Admin@2026"
