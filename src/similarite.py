"""Détection de réclamations similaires : TF-IDF et similarité cosinus.

Quand un problème touche beaucoup d'étudiants (portail indisponible, bourse en
retard), plusieurs tickets très proches arrivent. Chaque nouveau ticket est
comparé aux tickets récents ; le plus proche est mémorisé s'il dépasse le seuil.
"""

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.nlp_classifier import ClassificateurNLP

# Seuil choisi sur le jeu de données : des textes sans rapport restent sous 0,11,
# des reformulations d'un même problème donnent 0,34 à 0,42.
SEUIL_SIMILARITE = 0.30
NB_TICKETS_RECENTS = 200


def plus_similaire(
    texte: str, candidats: list[dict[str, Any]]
) -> tuple[str, float] | None:
    """Cherche, parmi les tickets récents, celui qui ressemble le plus au texte.

    Args:
        texte: objet et description du nouveau ticket.
        candidats: tickets existants (clés ``reference``, ``objet``, ``description``),
            du plus récent au plus ancien.

    Returns:
        ``(référence, score)`` du ticket le plus proche si le score atteint
        ``SEUIL_SIMILARITE``, sinon ``None``.
    """
    recents = candidats[:NB_TICKETS_RECENTS]
    nouveau = ClassificateurNLP.nettoyer_texte(texte)
    if not recents or not nouveau:
        return None
    textes = [ClassificateurNLP.nettoyer_texte(f"{t['objet']}. {t['description']}")
              for t in recents]
    matrice = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(
        [nouveau, *textes])
    scores = cosine_similarity(matrice[0], matrice[1:])[0]
    meilleur = int(scores.argmax())
    if scores[meilleur] < SEUIL_SIMILARITE:
        return None
    return recents[meilleur]["reference"], float(scores[meilleur])
