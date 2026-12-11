"""Classification des réclamations : TF-IDF + régression logistique.

Utilisation en ligne de commande (entraînement et évaluation) ::

    python -m src.nlp_classifier
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from src import config

# Mots grammaticaux très fréquents. Les négations (« pas », « ne », « aucun »)
# sont volontairement conservées car elles portent du sens.
MOTS_VIDES: frozenset[str] = frozenset(
    "a au aux avec ce ces d dans de des du elle en et il j je l la le les m ma "
    "mes mon n on ou par pour qu que qui s sa ses son sur un une y".split()
)

# Colonne du dataset -> classes autorisées.
CIBLES: dict[str, tuple[str, ...]] = {
    "categorie": config.SERVICES,
    "urgence": config.URGENCES,
}


@dataclass(frozen=True)
class Prediction:
    """Résultat de la classification d'une réclamation."""

    categorie: str
    urgence: str
    confiance_categorie: float
    confiance_urgence: float
    # Motifs de « vérification recommandée », remplis par ``regles_metier``.
    alertes: tuple[str, ...] = ()

    @property
    def verification_recommandee(self) -> bool:
        """Indique si au moins une alerte invite un agent à vérifier le ticket."""
        return bool(self.alertes)


class ClassificateurNLP:
    """Prétraite, entraîne, sauvegarde et applique les deux modèles."""

    def __init__(self) -> None:
        """Crée un classificateur non entraîné."""
        self.modeles: dict[str, Pipeline] = {}

    @staticmethod
    def nettoyer_texte(texte: str) -> str:
        """Met en minuscules, retire accents, ponctuation et mots vides."""
        decompose = unicodedata.normalize("NFKD", texte.lower())
        sans_accents = "".join(c for c in decompose if not unicodedata.combining(c))
        mots = re.sub(r"[^a-z0-9]+", " ", sans_accents).split()
        return " ".join(mot for mot in mots if mot not in MOTS_VIDES)

    @staticmethod
    def _creer_pipeline() -> Pipeline:
        """Construit un pipeline TF-IDF + régression logistique.

        Le TF-IDF combine les mots (uni et bigrammes), pour le vocabulaire, et
        les n-grammes de 3 à 5 caractères, pour tolérer accords et fautes.
        """
        tfidf = FeatureUnion(
            [
                ("mots", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("caracteres", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ]
        )
        return Pipeline(
            [
                ("tfidf", tfidf),
                ("modele", LogisticRegression(
                    C=8.0, class_weight="balanced", max_iter=2000)),
            ]
        )

    @classmethod
    def charger_donnees(cls, chemin: Path | str = config.CHEMIN_DATASET) -> pd.DataFrame:
        """Charge et contrôle le jeu de données.

        Raises:
            ValueError: colonne manquante ou étiquette inconnue.
        """
        donnees = pd.read_csv(chemin, encoding="utf-8")
        manquantes = {"texte", *CIBLES} - set(donnees.columns)
        if manquantes:
            raise ValueError(f"Colonnes manquantes : {sorted(manquantes)}")
        for colonne, classes in CIBLES.items():
            inconnues = set(donnees[colonne]) - set(classes)
            if inconnues:
                raise ValueError(f"Étiquettes inconnues ({colonne}) : {inconnues}")
        donnees["texte_nettoye"] = donnees["texte"].map(cls.nettoyer_texte)
        return donnees

    def entrainer(
        self, chemin: Path | str = config.CHEMIN_DATASET
    ) -> "ClassificateurNLP":
        """Entraîne les deux modèles sur l'ensemble du jeu de données."""
        donnees = self.charger_donnees(chemin)
        self.modeles = {
            cible: self._creer_pipeline().fit(donnees["texte_nettoye"], donnees[cible])
            for cible in CIBLES
        }
        return self

    def evaluer(
        self, chemin: Path | str = config.CHEMIN_DATASET
    ) -> dict[str, dict[str, float]]:
        """Évalue les modèles par validation croisée stratifiée à 5 plis.

        Chaque texte est prédit par un modèle qui ne l'a pas vu à l'apprentissage.
        """
        donnees = self.charger_donnees(chemin)
        plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        resultats: dict[str, dict[str, float]] = {}
        for cible in CIBLES:
            predit = cross_val_predict(
                self._creer_pipeline(), donnees["texte_nettoye"], donnees[cible],
                cv=plis,
            )
            resultats[cible] = {
                "exactitude": float(accuracy_score(donnees[cible], predit)),
                "f1_macro": float(f1_score(donnees[cible], predit, average="macro")),
            }
        return resultats

    def predire(self, texte: str) -> Prediction:
        """Prédit le service et l'urgence d'une réclamation.

        La confiance est la probabilité attribuée à la classe retenue.

        Raises:
            ValueError: texte vide ou sans contenu exploitable.
            RuntimeError: modèles non entraînés.
        """
        if not self.modeles:
            raise RuntimeError("Le classificateur n'est pas entraîné.")
        propre = self.nettoyer_texte(texte or "")
        if not propre:
            raise ValueError("Le texte à classer est vide ou inexploitable.")
        resultats: dict[str, tuple[str, float]] = {}
        for cible, modele in self.modeles.items():
            probabilites = modele.predict_proba([propre])[0]
            meilleur = probabilites.argmax()
            resultats[cible] = (
                str(modele.classes_[meilleur]), float(probabilites[meilleur])
            )
        return Prediction(
            categorie=resultats["categorie"][0],
            urgence=resultats["urgence"][0],
            confiance_categorie=resultats["categorie"][1],
            confiance_urgence=resultats["urgence"][1],
        )

    def sauvegarder(self, chemin: Path | str = config.CHEMIN_MODELE) -> None:
        """Sauvegarde les modèles avec joblib."""
        if not self.modeles:
            raise RuntimeError("Aucun modèle à sauvegarder.")
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.modeles, chemin)

    @classmethod
    def charger(cls, chemin: Path | str = config.CHEMIN_MODELE) -> "ClassificateurNLP":
        """Charge des modèles sauvegardés.

        Attention : ne charger que des fichiers de confiance (joblib utilise pickle).
        """
        classificateur = cls()
        classificateur.modeles = joblib.load(chemin)
        return classificateur

    @classmethod
    def charger_ou_entrainer(
        cls,
        chemin_modele: Path | str = config.CHEMIN_MODELE,
        chemin_dataset: Path | str = config.CHEMIN_DATASET,
    ) -> "ClassificateurNLP":
        """Charge le modèle existant ou l'entraîne puis le sauvegarde."""
        if Path(chemin_modele).exists():
            return cls.charger(chemin_modele)
        classificateur = cls().entrainer(chemin_dataset)
        classificateur.sauvegarder(chemin_modele)
        return classificateur


def main() -> None:
    """Évalue, entraîne et sauvegarde les modèles."""
    classificateur = ClassificateurNLP()
    for cible, scores in classificateur.evaluer().items():
        print(f"{cible:10s} exactitude={scores['exactitude']:.1%} "
              f"F1 macro={scores['f1_macro']:.1%}")
    classificateur.entrainer().sauvegarder()
    print(f"Modèle sauvegardé : {config.CHEMIN_MODELE}")


if __name__ == "__main__":
    main()
