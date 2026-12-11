"""Approche hybride : règles métier posées par-dessus la prédiction du modèle.

Le modèle de classification ne reçoit pas une confiance aveugle : ses sorties sont
contrôlées par deux garde-fous, qui produisent des alertes « Vérification
recommandée » pour les agents.

1. Seuil de confiance : sous ``SEUIL_CONFIANCE``, la prédiction est jugée incertaine.
2. Indices d'urgence dans le texte (« examen », « demain », « bloqué »...) : si le
   modèle prédit une urgence plus basse, elle est relevée et l'écart est signalé.
"""

import re
import unicodedata
from dataclasses import replace

from src import config
from src.nlp_classifier import Prediction

SEUIL_CONFIANCE = config.SEUIL_CONFIANCE
LIBELLE_EN_ATTENTE = "En attente de vérification par l'admin"

# (urgence minimale imposée, motif cherché dans le texte sans accents ni ponctuation).
# Les négations simples (« pas urgent ») sont ignorées.
REGLES_URGENCE: tuple[tuple[str, str], ...] = (
    ("Haute", r"(?<!pas )(?<!plus )\b(?:urgen\w*|bloqu\w*|aujourd hui|demain|ce soir"
              r"|immediat\w*)\b"),
    ("Moyenne", r"\b(?:examens?|soutenance|delais?|date limite|cette semaine)\b"),
)


def _normaliser(texte: str) -> str:
    """Minuscules, sans accents ni ponctuation (les mots vides sont conservés)."""
    decompose = unicodedata.normalize("NFKD", texte.lower())
    sans_accents = "".join(c for c in decompose if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", sans_accents).strip()


def appliquer_regles(texte: str, prediction: Prediction) -> Prediction:
    """Relève l'urgence si le texte l'impose et signale les prédictions incertaines.

    Les règles ne font que *relever* l'urgence, jamais la baisser. Chaque
    intervention est consignée dans ``alertes``.
    """
    propre = _normaliser(texte)
    urgence, alertes = prediction.urgence, []
    for minimale, motif in REGLES_URGENCE:
        indice = re.search(motif, propre)
        if indice and config.URGENCES.index(urgence) < config.URGENCES.index(minimale):
            alertes.append(f"Règle « {indice.group()} » : urgence relevée de "
                           f"{urgence} à {minimale}")
            urgence = minimale
    for cible, confiance in (("le service", prediction.confiance_categorie),
                             ("l'urgence", prediction.confiance_urgence)):
        if confiance < SEUIL_CONFIANCE:
            alertes.append(f"Confiance faible sur {cible} ({confiance:.0%})")
    return replace(prediction, urgence=urgence, alertes=tuple(alertes))


def service_affiche(service: str, route_valide: bool) -> str:
    """Service montré à l'étudiant : jamais une orientation non confirmée.

    Un ticket sous le seuil de confiance reste « en attente » jusqu'à ce que
    l'admin l'ait validé ou assigné (``route_valide``).
    """
    return service if route_valide else LIBELLE_EN_ATTENTE


def a_verifier(ticket: dict) -> bool:
    """Indique si le badge « À vérifier » s'applique : jamais sur un ticket résolu."""
    return bool(ticket["alerte"]) and ticket["statut"] != "Résolu"


def est_corrige(ticket: dict) -> bool:
    """Indique si un agent a modifié le service ou l'urgence prédits."""
    return (ticket["service"] != ticket["service_predit"]
            or ticket["urgence"] != ticket["urgence_predite"])


def taux_correction(tickets: list[dict]) -> float:
    """Part des tickets dont la classification a été corrigée (0 si aucun ticket)."""
    return sum(est_corrige(t) for t in tickets) / len(tickets) if tickets else 0.0
