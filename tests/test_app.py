"""Tests unitaires et d'intégration du système de réclamations."""

import sqlite3
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import preparer_csv
from src import config
from datetime import date, datetime, timedelta

from src.database import (
    NOUVELLES_COLONNES_SERVICES,
    NOUVELLES_COLONNES_TICKETS,
    BaseDeDonnees,
)
from src.delais import echeance, en_retard, libelle_delai
from src.seed import NB_ETUDIANTS, NB_TICKETS, peupler
from src.nlp_classifier import ClassificateurNLP, Prediction
from src.regles_metier import (
    LIBELLE_EN_ATTENTE,
    SEUIL_CONFIANCE,
    a_verifier,
    appliquer_regles,
    service_affiche,
    taux_correction,
)
from src.similarite import SEUIL_SIMILARITE, plus_similaire
from src.security import hacher_mot_de_passe, verifier_mot_de_passe
from src import referentiel
import ui
from src.validation import (
    valider_inscription,
    valider_nouveau_mot_de_passe,
    valider_reclamation,
)


@pytest.fixture(scope="module")
def classificateur() -> ClassificateurNLP:
    """Modèle entraîné une fois pour tous les tests NLP."""
    return ClassificateurNLP().entrainer()


@pytest.fixture
def base(tmp_path: Path) -> BaseDeDonnees:
    """Base SQLite isolée et temporaire."""
    base = BaseDeDonnees(tmp_path / "test.db")
    base.initialiser()
    return base


def creer_etudiant(base: BaseDeDonnees, identifiant: str = "20231234") -> int:
    """Crée un compte étudiant d'exemple."""
    return base.creer_etudiant(identifiant, "Amel Test", "motdepasse1")


def creer(base: BaseDeDonnees, service: str = "Technique", urgence: str = "Haute",
          etudiant_id: int | None = None, classe: str = "2IDL",
          confiance: float = 0.9) -> str:
    """Crée un ticket d'exemple (et son étudiant si besoin)."""
    if etudiant_id is None:
        etudiant_id = creer_etudiant(base, f"MAT{len(base.lister_tickets()):04d}9")
    return base.creer_ticket(
        etudiant_id, classe, "Problème de connexion",
        "Je ne peux plus accéder à la plateforme.", service, urgence, confiance, 0.8)


# ------------------------------------------------------------------- NLP
def test_nettoyage_du_texte() -> None:
    assert ClassificateurNLP.nettoyer_texte("  Été : l'ÉTUDIANT n'a PAS reçu !! ") == (
        "ete etudiant pas recu")


def test_dataset_equilibre_et_sans_doublon() -> None:
    donnees = ClassificateurNLP.charger_donnees()
    assert 250 <= len(donnees) <= 300
    assert donnees["texte"].is_unique
    effectifs = donnees.groupby(["categorie", "urgence"]).size()
    assert len(effectifs) == 12 and effectifs.min() >= 20


@pytest.mark.parametrize("texte", [
    "Ma bourse n'a pas été versée.", "Le wifi est en panne.",
    "Horaires de la bibliothèque ?", "xyz inconnu",
])
def test_prediction_valide(classificateur: ClassificateurNLP, texte: str) -> None:
    resultat = classificateur.predire(texte)
    assert resultat.categorie in config.SERVICES
    assert resultat.urgence in config.URGENCES
    assert 0 <= resultat.confiance_categorie <= 1
    assert 0 <= resultat.confiance_urgence <= 1


@pytest.mark.parametrize("texte, service", [
    ("Le montant de ma bourse versée ce mois est incorrect.", "Bourse"),
    ("Le wifi et les ordinateurs sont en panne.", "Technique"),
    ("Je veux prolonger l'emprunt d'un livre à la bibliothèque.", "Bibliothèque"),
    ("Ma note est incorrecte sur le relevé de notes.", "Scolarité"),
])
def test_cas_evidents(classificateur: ClassificateurNLP, texte: str, service: str) -> None:
    assert classificateur.predire(texte).categorie == service


@pytest.mark.parametrize("texte", ["", "    ", "?!...", "le la les"])
def test_entree_vide_refusee(classificateur: ClassificateurNLP, texte: str) -> None:
    with pytest.raises(ValueError):
        classificateur.predire(texte)


def test_modele_non_entraine() -> None:
    with pytest.raises(RuntimeError):
        ClassificateurNLP().predire("Ma bourse")


def test_sauvegarde_et_chargement(
    classificateur: ClassificateurNLP, tmp_path: Path
) -> None:
    chemin = tmp_path / "modele.joblib"
    classificateur.sauvegarder(chemin)
    texte = "Ma carte de bibliothèque est perdue."
    assert ClassificateurNLP.charger(chemin).predire(texte) == classificateur.predire(texte)


# ------------------------------------------------------------ Validation
@pytest.mark.parametrize("identifiant", ["a.b@univ.tn", "INF2024-015", "20231234"])
def test_identifiant_valide(identifiant: str) -> None:
    assert valider_inscription(identifiant, "Amel Test", "motdepasse1", "motdepasse1") == []


@pytest.mark.parametrize("identifiant, nom, mdp, confirmation", [
    ("pasunmail@", "Amel Test", "motdepasse1", "motdepasse1"),
    ("20231234", "A", "motdepasse1", "motdepasse1"),
    ("20231234", "Amel Test", "court", "court"),
    ("20231234", "Amel Test", "motdepasse1", "autrechose1"),
])
def test_inscription_invalide(identifiant: str, nom: str, mdp: str, confirmation: str) -> None:
    assert valider_inscription(identifiant, nom, mdp, confirmation)


def test_reclamation_valide() -> None:
    assert valider_reclamation("Bourse en retard", "x" * 20, "2IDL") == []


@pytest.mark.parametrize("objet, description, classe", [
    ("", "", None),
    ("abc", "x" * 30, "2IDL"),
    ("Bourse en retard", "trop court", "2IDL"),
    ("Bourse en retard", "x" * 30, None),
    ("        ", " " * 30, "2IDL"),
])
def test_reclamation_invalide(objet: str, description: str, classe: str | None) -> None:
    assert valider_reclamation(objet, description, classe)


# --------------------------------------------------------------- Référentiel
def test_cascade_cycle_filiere_classe() -> None:
    assert referentiel.formations("Ingénierie") == ["IDL", "IDISC", "ISEOC", "INFOSUP"]
    assert [c.code for c in referentiel.classes_de("Ingénierie", "IDL")] == [
        "1ING", "2IDL", "3IDL"]
    assert [c.code for c in referentiel.classes_de("Mastère", "MR")] == [
        "M1R", "M2GL", "M2SIIVA"]
    assert len(referentiel.CLASSES) == 29
    assert len({c.code for c in referentiel.CLASSES}) == 29


# -------------------------------------------------------- Base de données
def test_creation_et_recherche(base: BaseDeDonnees) -> None:
    assert creer(base) == "TCK-0001"
    assert creer(base) == "TCK-0002"
    ticket = base.rechercher_ticket(" tck-0001 ")
    assert ticket is not None
    assert (ticket["statut"], ticket["service"], ticket["classe"]) == (
        "Nouveau", "Technique", "2IDL")
    assert (ticket["cycle"], ticket["formation"]) == ("Ingénierie", "IDL")
    assert ticket["nom_etudiant"] == "Amel Test"
    assert base.rechercher_ticket("TCK-9999") is None


def test_ticket_visible_seulement_par_son_proprietaire(base: BaseDeDonnees) -> None:
    proprietaire = creer_etudiant(base, "20230001")
    autre = creer_etudiant(base, "20230002")
    reference = creer(base, etudiant_id=proprietaire)
    assert base.rechercher_ticket(reference, proprietaire) is not None
    assert base.rechercher_ticket(reference, autre) is None
    assert len(base.lister_tickets(etudiant_id=proprietaire)) == 1
    assert base.lister_tickets(etudiant_id=autre) == []


def test_statut_et_correction(base: BaseDeDonnees) -> None:
    reference = creer(base)
    assert base.modifier_ticket(reference, statut="En cours")
    assert base.modifier_ticket(reference, service="Bourse", urgence="Faible")
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None
    assert (ticket["statut"], ticket["service"], ticket["urgence"]) == (
        "En cours", "Bourse", "Faible")
    # La prédiction d'origine est conservée.
    assert (ticket["service_predit"], ticket["urgence_predite"]) == ("Technique", "Haute")


def test_filtres(base: BaseDeDonnees) -> None:
    creer(base, "Bourse", "Faible")
    creer(base, "Technique", "Haute", classe="L1CE")
    assert len(base.lister_tickets()) == 2
    assert len(base.lister_tickets(service="Bourse")) == 1
    assert base.lister_tickets(service="Bourse", urgence="Haute") == []
    assert len(base.lister_tickets(statut="Nouveau")) == 2
    assert len(base.lister_tickets(formation="CE")) == 1


def test_valeurs_invalides(base: BaseDeDonnees) -> None:
    reference = creer(base)
    with pytest.raises(ValueError):
        base.modifier_ticket(reference, statut="Fermé")
    with pytest.raises(ValueError):
        base.modifier_ticket(reference, service="Cantine")
    with pytest.raises(ValueError):
        base.modifier_ticket(reference)
    assert not base.modifier_ticket("TCK-9999", statut="Résolu")
    with pytest.raises(ValueError):
        base.creer_ticket(creer_etudiant(base, "20230009"), "XXXX", "Objet ok",
                          "description", "Bourse", "Haute", 0.5, 0.5)


def test_cles_etrangeres_actives(base: BaseDeDonnees) -> None:
    creer(base)
    with pytest.raises(sqlite3.IntegrityError), base.connexion() as conn:
        conn.execute("UPDATE tickets SET service_id = 999")


def test_injection_sql_sans_effet(base: BaseDeDonnees) -> None:
    creer(base)
    assert base.rechercher_ticket("' OR 1=1 --") is None
    assert base.lister_tickets(service="x' OR '1'='1") == []


def test_ancienne_base_mise_de_cote(tmp_path: Path) -> None:
    chemin = tmp_path / "ancienne.db"
    conn = sqlite3.connect(chemin)
    conn.execute("CREATE TABLE tickets (id INTEGER PRIMARY KEY, reference TEXT)")
    conn.commit()
    conn.close()
    base = BaseDeDonnees(chemin)
    base.initialiser()
    assert (tmp_path / "ancienne.v1-sauvegarde.db").exists()
    assert base.lister_tickets() == []


# ------------------------------------------------------ Comptes et sécurité
def test_hachage() -> None:
    hachage = hacher_mot_de_passe("secret123")
    assert "secret123" not in hachage
    assert hachage != hacher_mot_de_passe("secret123")  # sel aléatoire
    assert verifier_mot_de_passe("secret123", hachage)
    assert not verifier_mot_de_passe("autre", hachage)
    assert not verifier_mot_de_passe("secret123", "format-invalide")


def test_authentification_admin(base: BaseDeDonnees) -> None:
    admin = base.authentifier(
        config.ADMIN_IDENTIFIANT_DEFAUT, config.ADMIN_MOT_DE_PASSE_DEFAUT)
    assert admin is not None and admin["role"] == "admin"
    assert "mot_de_passe_hash" not in admin
    assert base.authentifier("admin", "faux") is None
    assert base.authentifier("inconnu", config.ADMIN_MOT_DE_PASSE_DEFAUT) is None
    assert base.authentifier("' OR 1=1 --", "x") is None


def test_compte_etudiant(base: BaseDeDonnees) -> None:
    identifiant = creer_etudiant(base, "20231234")
    etudiant = base.authentifier("20231234", "motdepasse1", roles=("etudiant",))
    assert etudiant is not None and etudiant["id"] == identifiant
    assert etudiant["nom_complet"] == "Amel Test"
    assert base.authentifier("20231234", "faux", roles=("etudiant",)) is None
    with pytest.raises(ValueError):
        creer_etudiant(base, "20231234")  # doublon
    with pytest.raises(ValueError):
        base.creer_etudiant("EtuA@univ.tn", "Nom", "motdepasse1")
        base.creer_etudiant("etua@UNIV.tn", "Nom", "motdepasse1")  # casse ignorée


def test_separation_etudiant_personnel(base: BaseDeDonnees) -> None:
    creer_etudiant(base, "20231234")
    # Un étudiant ne peut pas entrer dans l'espace du personnel...
    assert base.authentifier("20231234", "motdepasse1") is None
    # ... et l'administrateur n'est pas un compte étudiant.
    assert base.authentifier(config.ADMIN_IDENTIFIANT_DEFAUT,
                             config.ADMIN_MOT_DE_PASSE_DEFAUT, roles=("etudiant",)) is None


def test_initialisation_idempotente(base: BaseDeDonnees) -> None:
    base.initialiser("autre", "AutreMotDePasse1")
    assert base.authentifier("autre", "AutreMotDePasse1") is None


# ------------------------------------------------------ Export et interface
def test_export_csv_neutralise_les_formules() -> None:
    import pandas as pd

    contenu = preparer_csv(pd.DataFrame({"Objet": ["=1+1"]})).decode("utf-8-sig")
    assert "'=1+1" in contenu


def lancer(chemin: Path, monkeypatch: pytest.MonkeyPatch,
           espace: str = "Connexion") -> AppTest:
    """Démarre l'application sur une base donnée et ouvre la page demandée."""
    monkeypatch.setenv("APP_DB_PATH", str(chemin))
    app = AppTest.from_file(str(config.RACINE / "app.py"), default_timeout=60).run()
    if espace != "Accueil":
        app.sidebar.radio[0].set_value(espace).run()
    return app


def se_connecter(app: AppTest, identifiant: str, mot_de_passe: str) -> AppTest:
    """Remplit la page de connexion unique et valide."""
    app.text_input(key="conn_identifiant").input(identifiant)
    app.text_input(key="conn_mdp").input(mot_de_passe)
    next(b for b in app.button if b.label == "Se connecter").click().run()
    return app


def choisir_classe_chat(app: AppTest) -> None:
    """Choisit la classe 2IDL dans le volet « Ma classe » de l'assistant."""
    app.pills(key="cycle_chat").set_value("Ingénierie").run()
    app.pills(key="formation_chat_Ingénierie").set_value("IDL").run()
    app.pills(key="classe_chat_Ingénierie_IDL").set_value("2IDL").run()


def ecrire(app: AppTest, message: str) -> str:
    """Envoie un message au bot et retourne le texte de sa dernière réponse."""
    app.chat_input[0].set_value(message).run()
    assert not app.exception
    bulles = [b for b in app.chat_message if b.name == "assistant"]
    return bulles[-1].markdown[0].value


def deposer(app: AppTest, texte: str) -> str:
    """Choisit la classe 2IDL, envoie la réclamation au chat, retourne la réponse."""
    if not app.pills(key="classe_chat_Ingénierie_IDL").value:
        choisir_classe_chat(app)
    return ecrire(app, texte)


def test_parcours_etudiant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Intégration : compte -> classe -> chat -> NLP -> SQLite."""
    chemin = tmp_path / "interface.db"
    app = lancer(chemin, monkeypatch)
    app.button(key="vers_inscription").click().run()
    app.text_input(key="ins_identifiant").input("20231234")
    app.text_input(key="ins_nom").input("Amel Test")
    app.text_input(key="ins_mdp").input("motdepasse1")
    app.text_input(key="ins_confirmation").input("motdepasse1")
    next(b for b in app.button if b.label == "Créer mon compte").click().run()
    assert not app.exception

    assert "UniDesk Bot" in app.chat_message[0].markdown[0].value  # accueil
    app.pills(key="cycle_chat").set_value("Ingénierie").run()
    assert app.pills(key="formation_chat_Ingénierie").options  # étape 2 apparue
    reponse = deposer(app, "Ma bourse n'a pas été versée depuis deux mois.")
    assert "TCK-0001" in reponse and "%" not in reponse  # jamais de score
    ticket = BaseDeDonnees(chemin).rechercher_ticket("TCK-0001")
    assert ticket is not None
    assert (ticket["classe"], ticket["identifiant_etudiant"]) == ("2IDL", "20231234")


def test_message_sans_classe_ou_trop_court_refuse(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "i.db")
    base.initialiser()
    creer_etudiant(base, "20231234")
    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    assert "Ma classe" in ecrire(app, "Ma bourse n'a pas été versée depuis deux mois.")
    choisir_classe_chat(app)
    assert "trop court" in ecrire(app, "Bonjour")
    assert base.lister_tickets() == []


def test_parcours_admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Intégration : connexion, tableau de bord puis mise à jour d'un ticket."""
    base = BaseDeDonnees(tmp_path / "admin.db")
    base.initialiser()
    reference = creer(base)
    app = se_connecter(lancer(base.chemin, monkeypatch), config.ADMIN_IDENTIFIANT_DEFAUT,
                       config.ADMIN_MOT_DE_PASSE_DEFAUT)
    assert not app.exception and len(app.tabs) == 7
    app.selectbox(key=f"statut_{reference}").set_value("Résolu")
    app.selectbox(key=f"service_{reference}").set_value("Bourse")
    app.selectbox(key=f"urgence_{reference}").set_value("Faible")
    next(b for b in app.button if b.label == "Enregistrer").click().run()
    assert not app.exception
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["statut"] == "Résolu"
    assert ticket["traite_par"] == "admin"
    # Les deux corrections sont inscrites dans le journal, avec l'agent.
    journal = base.lister_corrections(reference)
    assert {(c["champ"], c["ancienne_valeur"], c["nouvelle_valeur"], c["agent"])
            for c in journal} == {("service", "Technique", "Bourse", "admin"),
                                  ("urgence", "Haute", "Faible", "admin")}


# ----------------------------------------------- Nouvelles pages et composants
def test_changement_de_mot_de_passe(base: BaseDeDonnees) -> None:
    identifiant = creer_etudiant(base)
    assert not base.changer_mot_de_passe(identifiant, "mauvais", "nouveaumdp1")
    assert base.changer_mot_de_passe(identifiant, "motdepasse1", "nouveaumdp1")
    assert base.authentifier("20231234", "motdepasse1", roles=("etudiant",)) is None
    assert base.authentifier("20231234", "nouveaumdp1", roles=("etudiant",)) is not None
    assert not base.changer_mot_de_passe(9999, "x", "nouveaumdp1")
    profil = base.obtenir_utilisateur(identifiant)
    assert profil is not None and "mot_de_passe_hash" not in profil


@pytest.mark.parametrize("ancien, nouveau, confirmation", [
    ("", "nouveaumdp1", "nouveaumdp1"),
    ("ancien123", "court", "court"),
    ("ancien123", "ancien123", "ancien123"),
    ("ancien123", "nouveaumdp1", "autrechose1"),
])
def test_nouveau_mot_de_passe_invalide(ancien: str, nouveau: str, confirmation: str) -> None:
    assert valider_nouveau_mot_de_passe(ancien, nouveau, confirmation)


def test_nouveau_mot_de_passe_valide() -> None:
    assert valider_nouveau_mot_de_passe("ancien123", "nouveaumdp1", "nouveaumdp1") == []


def test_composants_visuels_echappent_le_html() -> None:
    assert "<b>" not in ui.pastille("<b>x</b>")
    assert "\\<script\\>" in ui.echapper_markdown("<script>")
    frise = ui.chronologie("En cours", "2026-12-01", "2026-12-02")
    assert frise.count("etape fait") == 2
    assert ui.chronologie("Nouveau", "d", "d").count("etape fait") == 1
    assert ui.chronologie("Résolu", "d", "d").count("etape fait") == 3


def test_feuille_de_style_presente() -> None:
    css = ui.CHEMIN_CSS.read_text(encoding="utf-8")
    assert "#2b6777" in css and "@keyframes degrade" in css
    assert "prefers-reduced-motion" in css


def test_pages_publiques(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = lancer(tmp_path / "p.db", monkeypatch, "Accueil")
    assert not app.exception
    assert any(m.label == "Demandes reçues" for m in app.metric)
    app.sidebar.radio[0].set_value("Aide et contact").run()
    assert not app.exception and len(app.expander) == 5


def test_bouton_accueil_ouvre_la_page_de_connexion(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = lancer(tmp_path / "c.db", monkeypatch, "Accueil")
    app.button(key="cta_connexion").click().run()
    assert app.sidebar.radio[0].value == "Connexion"


def test_profil_changement_mdp_via_interface(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "pr.db")
    base.initialiser()
    creer_etudiant(base, "20231234")
    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    assert len(app.tabs) == 3
    labels = {t.label: t for t in app.text_input}
    labels["Mot de passe actuel"].input("motdepasse1")
    labels["Nouveau mot de passe (8 caractères minimum)"].input("nouveaumdp1")
    labels["Confirmer le nouveau mot de passe"].input("nouveaumdp1")
    next(b for b in app.button if b.label == "Mettre à jour").click().run()
    assert not app.exception
    assert base.authentifier("20231234", "nouveaumdp1", roles=("etudiant",)) is not None


def test_kanban_deplace_un_ticket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "k.db")
    base.initialiser()
    reference = creer(base)
    app = se_connecter(lancer(base.chemin, monkeypatch), config.ADMIN_IDENTIFIANT_DEFAUT,
                       config.ADMIN_MOT_DE_PASSE_DEFAUT)
    app.button(key=f"kb_{reference}_En cours").click().run()
    assert not app.exception
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["statut"] == "En cours"
    app.button(key=f"kb_{reference}_Résolu").click().run()
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["statut"] == "Résolu"
    assert ticket["traite_par"] == "admin"


# ------------------------------------------- Règles métier (hybride IA + règles)
def prediction(urgence: str = "Faible", conf_service: float = 0.9,
               conf_urgence: float = 0.9) -> Prediction:
    """Prédiction du modèle fabriquée pour tester les règles seules."""
    return Prediction("Scolarité", urgence, conf_service, conf_urgence)


@pytest.mark.parametrize("texte, attendue", [
    ("Mon examen a lieu demain et je suis bloqué.", "Haute"),
    ("C'est URGENT : je dois rendre le dossier aujourd'hui", "Haute"),
    ("Quand est publié le calendrier des examens ?", "Moyenne"),
    ("Je voudrais une attestation de scolarité.", "Faible"),
])
def test_regle_releve_l_urgence(texte: str, attendue: str) -> None:
    resultat = appliquer_regles(texte, prediction("Faible"))
    assert resultat.urgence == attendue
    assert resultat.verification_recommandee == (attendue != "Faible")


def test_regle_ne_baisse_jamais_l_urgence() -> None:
    assert appliquer_regles("Quand sont les examens ?", prediction("Haute")).urgence == "Haute"
    sans_indice = appliquer_regles("Simple question", prediction("Haute"))
    assert sans_indice.urgence == "Haute" and not sans_indice.verification_recommandee


def test_regle_ignore_la_negation_simple() -> None:
    assert appliquer_regles("Ce n'est pas urgent.", prediction("Faible")).urgence == "Faible"


def test_alerte_confiance_faible() -> None:
    resultat = appliquer_regles("Question simple", prediction("Faible", 0.9, 0.458))
    assert resultat.verification_recommandee
    assert any("urgence" in a and "46%" in a for a in resultat.alertes)
    assert not appliquer_regles("Question", prediction("Faible", SEUIL_CONFIANCE, 0.9)).alertes
    deux = appliquer_regles("Question", prediction("Faible", 0.3, 0.3))
    assert len(deux.alertes) == 2


def test_regles_ne_modifient_pas_le_service() -> None:
    assert appliquer_regles("examen demain", prediction()).categorie == "Scolarité"


# ----------------------------------------------------- Réclamations similaires
TICKETS_RECENTS = [
    {"reference": "TCK-0003", "objet": "Wifi en panne",
     "description": "Le wifi du campus est en panne depuis hier."},
    {"reference": "TCK-0002", "objet": "Bourse non versée",
     "description": "Ma bourse n'a pas été versée depuis deux mois."},
    {"reference": "TCK-0001", "objet": "Livre à prolonger",
     "description": "Je veux prolonger l'emprunt d'un livre à la bibliothèque."},
]


def test_similarite_trouve_le_ticket_proche() -> None:
    resultat = plus_similaire(
        "Bourse en retard. Ma bourse n'a toujours pas été versée ce mois-ci.",
        TICKETS_RECENTS)
    assert resultat is not None
    assert resultat[0] == "TCK-0002" and resultat[1] >= SEUIL_SIMILARITE


def test_similarite_texte_identique_donne_un_score_de_un() -> None:
    reference, score = plus_similaire(
        "Wifi en panne. Le wifi du campus est en panne depuis hier.", TICKETS_RECENTS)
    assert reference == "TCK-0003" and score == pytest.approx(1.0)


@pytest.mark.parametrize("texte, candidats", [
    ("Relevé de notes. Il y a une erreur sur ma note de mathématiques.", TICKETS_RECENTS),
    ("Bourse. Le montant de ma bourse est incorrect.", TICKETS_RECENTS),
    ("Texte quelconque pour la liste vide", []),
    ("?!...", TICKETS_RECENTS),
])
def test_similarite_aucun_resultat(texte: str, candidats: list[dict]) -> None:
    assert plus_similaire(texte, candidats) is None


# --------------------------------------------- Journal de corrections et alertes
def test_journal_enregistre_ancienne_et_nouvelle_valeur(base: BaseDeDonnees) -> None:
    reference = creer(base)  # Technique / Haute
    base.modifier_ticket(reference, service="Bourse", urgence="Haute", agent_id=1)
    assert [(c["champ"], c["ancienne_valeur"], c["nouvelle_valeur"])
            for c in base.lister_corrections(reference)] == [("service", "Technique", "Bourse")]
    # Seconde correction : l'« ancienne » valeur est celle d'avant ce changement.
    base.modifier_ticket(reference, service="Scolarité", urgence="Faible", agent_id=1)
    journal = base.lister_corrections(reference)
    assert len(journal) == 3
    assert journal[0]["agent"] == "admin"
    assert ("service", "Bourse", "Scolarité") in {
        (c["champ"], c["ancienne_valeur"], c["nouvelle_valeur"]) for c in journal}


def test_journal_ignore_les_non_changements(base: BaseDeDonnees) -> None:
    reference = creer(base)
    base.modifier_ticket(reference, statut="En cours", agent_id=1)
    base.modifier_ticket(reference, statut="Résolu", service="Technique",
                         urgence="Haute", agent_id=1)  # mêmes valeurs
    base.modifier_ticket("TCK-9999", service="Bourse")
    assert base.lister_corrections() == []


def test_journal_filtre_par_ticket(base: BaseDeDonnees) -> None:
    premier, second = creer(base), creer(base)
    base.modifier_ticket(premier, urgence="Faible")
    base.modifier_ticket(second, urgence="Moyenne")
    assert len(base.lister_corrections()) == 2
    assert [c["reference"] for c in base.lister_corrections(premier.lower())] == [premier]
    # La prédiction initiale n'est pas touchée par les corrections.
    ticket = base.rechercher_ticket(premier)
    assert ticket is not None and ticket["urgence_predite"] == "Haute"


def test_alerte_et_similarite_conservees(base: BaseDeDonnees) -> None:
    etudiant = creer_etudiant(base)
    reference = base.creer_ticket(
        etudiant, "2IDL", "Objet valide", "Description suffisante.", "Bourse", "Haute",
        0.9, 0.5, alerte="Confiance faible sur l'urgence (50%)",
        similaire_a="TCK-0001", score_similarite=0.62)
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None
    assert ticket["alerte"].startswith("Confiance faible")
    assert (ticket["similaire_a"], ticket["score_similarite"]) == ("TCK-0001", 0.62)
    simple = base.rechercher_ticket(creer(base))
    assert simple is not None and simple["alerte"] == "" and simple["similaire_a"] == ""
    assert len(base.lister_tickets(limite=1)) == 1


@pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 35, 0),
                    reason="DROP COLUMN demande SQLite 3.35")
def test_migration_ajoute_les_nouvelles_colonnes(tmp_path: Path) -> None:
    base = BaseDeDonnees(tmp_path / "ancienne-v3.db")
    base.initialiser()
    reference = creer(base)
    with base.connexion() as conn:  # on simule une base créée avant ces colonnes
        for colonne in NOUVELLES_COLONNES_TICKETS:
            conn.execute(f"ALTER TABLE tickets DROP COLUMN {colonne}")
    base.initialiser()
    ticket = base.rechercher_ticket(reference)  # le ticket existant est conservé
    assert ticket is not None and ticket["alerte"] == "" and ticket["score_similarite"] == 0


# ------------------------------------------------------ Connexion unique (UI)
def test_connexion_unique_oriente_selon_le_role(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "u.db")
    base.initialiser()
    creer_etudiant(base, "20231234")
    app = lancer(base.chemin, monkeypatch)
    assert app.sidebar.radio[0].options == ["Accueil", "Connexion", "Aide et contact"]

    admin = se_connecter(app, config.ADMIN_IDENTIFIANT_DEFAUT,
                         config.ADMIN_MOT_DE_PASSE_DEFAUT)
    assert not admin.exception and admin.sidebar.radio[0].value == "Espace administrateur"
    assert len(admin.tabs) == 7

    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    assert not app.exception and app.sidebar.radio[0].value == "Espace étudiant"
    assert len(app.tabs) == 3
    assert "Espace administrateur" not in app.sidebar.radio[0].options

    next(b for b in app.sidebar.button if b.label == "Se déconnecter").click().run()
    assert not app.exception
    assert app.sidebar.radio[0].options == ["Accueil", "Connexion", "Aide et contact"]
    assert app.sidebar.radio[0].value == "Accueil"


def test_connexion_refusee(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = se_connecter(lancer(tmp_path / "r.db", monkeypatch), "admin", "mauvais-mdp")
    assert any("incorrect" in e.value for e in app.error)
    assert app.sidebar.radio[0].value == "Connexion"


def test_creation_de_compte_reservee_aux_etudiants(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chemin = tmp_path / "ins.db"
    app = lancer(chemin, monkeypatch)
    app.button(key="vers_inscription").click().run()
    assert not any(t.key == "conn_identifiant" for t in app.text_input)  # page d'inscription
    # Un identifiant ne ressemblant ni à un matricule ni à un e-mail est refusé.
    app.text_input(key="ins_identifiant").input("admin")
    app.text_input(key="ins_nom").input("Pirate")
    app.text_input(key="ins_mdp").input("motdepasse1")
    app.text_input(key="ins_confirmation").input("motdepasse1")
    next(b for b in app.button if b.label == "Créer mon compte").click().run()
    assert app.error and BaseDeDonnees(chemin).obtenir_utilisateur(1)["role"] == "admin"
    # Un compte valide devient étudiant et ouvre l'espace étudiant.
    app.text_input(key="ins_identifiant").input("20239999")
    next(b for b in app.button if b.label == "Créer mon compte").click().run()
    assert not app.exception and app.sidebar.radio[0].value == "Espace étudiant"
    compte = BaseDeDonnees(chemin).obtenir_utilisateur(2)
    assert compte is not None and compte["role"] == "etudiant"
    # Retour possible vers la connexion.
    app = lancer(chemin, monkeypatch)
    app.button(key="vers_inscription").click().run()
    app.button(key="vers_connexion").click().run()
    assert any(t.key == "conn_identifiant" for t in app.text_input)


def test_depot_avec_regle_et_doublon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     classificateur: ClassificateurNLP) -> None:
    """Intégration : règles métier, alerte, similarité et journal de correction."""
    base = BaseDeDonnees(tmp_path / "hybride.db")
    base.initialiser()
    creer_etudiant(base, "20231234")
    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    texte = "xyz bidule truc machin chose demain"
    reponse = deposer(app, texte)
    premier = base.rechercher_ticket("TCK-0001")
    assert premier is not None and "TCK-0001" in reponse
    attendu = appliquer_regles(texte, classificateur.predire(texte))
    assert premier["urgence"] == "Haute"  # « demain » impose au moins Haute
    assert premier["alerte"] == " | ".join(attendu.alertes)
    assert premier["similaire_a"] == ""
    # La réponse du bot suit l'état de routage réel du ticket.
    assert ("en attente de vérification" in reponse) == (not premier["route_valide"])

    # Même réclamation une seconde fois : doublon détecté, signalé dans le chat.
    reponse = ecrire(app, texte)
    second = base.rechercher_ticket("TCK-0002")
    assert second is not None and second["similaire_a"] == "TCK-0001"
    assert second["score_similarite"] == pytest.approx(1.0)
    assert "TCK-0001" in reponse and "déjà déposé" in reponse


def test_bot_suivi_des_tickets_et_deconnexion(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "chat.db")
    base.initialiser()
    etudiant = creer_etudiant(base, "20231234")
    creer(base, "Bourse", etudiant_id=etudiant, confiance=0.4)
    creer(base, "Technique", etudiant_id=etudiant, confiance=0.9)
    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    app.button(key="chat_suivi").click().run()
    assert not app.exception
    reponse = [b for b in app.chat_message if b.name == "assistant"][-1].markdown[0].value
    assert "TCK-0001" in reponse and "TCK-0002" in reponse
    assert reponse.count("En attente de vérification par l'admin") == 1
    assert "40" not in reponse and "%" not in reponse
    assert "TCK" in ecrire(app, "suivi")  # mot-clé court : même réponse
    next(b for b in app.sidebar.button if b.label == "Se déconnecter").click().run()
    assert "chat" not in app.session_state


def test_fonctions_pures_de_l_assistant() -> None:
    assert ui.veut_le_suivi("Où en est le STATUT ?") and ui.veut_le_suivi("mes tickets")
    assert not ui.veut_le_suivi("Je veux connaître le statut de ma bourse, elle n'est "
                                "pas arrivée depuis deux mois")
    assert ui.verifier_message("x" * 30, None) and ui.verifier_message("court", "2IDL")
    assert ui.verifier_message("x" * 3000, "2IDL") and ui.verifier_message("x" * 30, "2IDL") is None
    assert ui.objet_depuis("a " * 100).endswith("…") and len(ui.objet_depuis("a " * 100)) <= 61
    assert ui.objet_depuis("Bourse non versée") == "Bourse non versée"
    assert len(ui.objet_depuis("x" * 200)) == 60  # pas d'espace : coupure franche
    assert ui.liste_tickets_chat([]) == "Vous n'avez encore déposé aucune réclamation."


def test_reponses_du_bot_sans_score(base: BaseDeDonnees) -> None:
    sur = base.rechercher_ticket(creer(base, "Bourse", confiance=0.9))
    incertain = base.rechercher_ticket(creer(base, "Bourse", confiance=0.3))
    assert sur is not None and incertain is not None
    routee = ui.reponse_enregistrement(sur)
    assert "Bourse" in routee and "Délai cible" in routee and "3 j" in routee
    attente = ui.reponse_enregistrement(incertain)
    assert attente == ("Votre demande (#TCK-0002) a bien été enregistrée. Elle est en attente "
                       "de vérification par un administrateur avant affectation à un service.")
    for texte in (routee, attente, ui.liste_tickets_chat([sur, incertain])):
        assert "%" not in texte and "confiance" not in texte.lower()
    assert "Bourse" not in ui.liste_tickets_chat([incertain])  # service masqué
    assert "déjà déposé" in ui.reponse_enregistrement(sur, "TCK-0009", True)
    assert "déjà été signalé" in ui.reponse_enregistrement(sur, "TCK-0009", False)


# ------------------------------------- Routage, validation admin et espace service
def test_ticket_sous_le_seuil_attend_la_validation(base: BaseDeDonnees) -> None:
    sur, incertain = creer(base, confiance=0.9), creer(base, confiance=0.59)
    assert creer(base, confiance=SEUIL_CONFIANCE)  # exactement 60 % : routé
    assert [t["reference"] for t in base.lister_tickets(route_valide=False)] == [incertain]
    assert len(base.lister_tickets(route_valide=True)) == 2
    ticket = base.rechercher_ticket(incertain)
    assert ticket is not None and not ticket["route_valide"]
    assert service_affiche(ticket["service"], bool(ticket["route_valide"])) == LIBELLE_EN_ATTENTE
    assert base.rechercher_ticket(sur)["route_valide"] == 1


def test_assignation_admin_valide_et_journalise(base: BaseDeDonnees) -> None:
    reference = creer(base, service="Technique", confiance=0.4)
    assert base.modifier_ticket(reference, service="Bourse", valider=True, agent_id=1)
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["route_valide"] and ticket["service"] == "Bourse"
    assert service_affiche(ticket["service"], True) == "Bourse"
    assert [(c["champ"], c["ancienne_valeur"], c["nouvelle_valeur"])
            for c in base.lister_corrections(reference)] == [("service", "Technique", "Bourse")]
    # Valider sans changer de service ne crée pas de correction.
    autre = creer(base, confiance=0.4)
    assert base.modifier_ticket(autre, valider=True, agent_id=1)
    assert base.lister_corrections(autre) == []
    assert base.lister_tickets(route_valide=False) == []


def test_date_de_resolution_et_compteur_du_jour(base: BaseDeDonnees) -> None:
    premier, second = creer(base, "Bourse"), creer(base, "Bourse")
    creer(base, "Technique")
    assert base.resolus_du_jour("Bourse") == 0
    base.modifier_ticket(premier, statut="Résolu")
    base.modifier_ticket(second, statut="Résolu")
    base.modifier_ticket(second, statut="Résolu")  # déjà résolu : date conservée
    assert base.resolus_du_jour("Bourse") == 2
    assert base.resolus_du_jour("Technique") == 0
    assert base.resolus_du_jour("Bourse", date.today() - timedelta(days=1)) == 0
    base.modifier_ticket(second, statut="En cours")  # réouverture
    assert base.resolus_du_jour("Bourse") == 1
    assert base.rechercher_ticket(second)["date_resolution"] == ""


def test_parametres_de_service(base: BaseDeDonnees) -> None:
    assert base.lister_parametres_services()["Bourse"] == {
        "delai_heures": config.DELAI_DEFAUT_HEURES, "capacite_jour": config.CAPACITE_DEFAUT}
    base.definir_parametres_service("Bourse", 48, 5)
    assert base.lister_parametres_services()["Bourse"] == {
        "delai_heures": 48, "capacite_jour": 5}
    for service, delai, capacite in (("Bourse", 0, 5), ("Bourse", 48, 0),
                                     ("Bourse", 10**6, 5), ("Cantine", 48, 5)):
        with pytest.raises(ValueError):
            base.definir_parametres_service(service, delai, capacite)


def test_echeance_et_retard(base: BaseDeDonnees) -> None:
    base.definir_parametres_service("Technique", 24, 10)
    reference = creer(base, "Technique")
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["delai_heures"] == 24
    assert echeance(ticket) == datetime.fromisoformat(ticket["date_creation"]) + timedelta(hours=24)
    assert not en_retard(ticket, echeance(ticket) - timedelta(minutes=1))
    assert en_retard(ticket, echeance(ticket) + timedelta(minutes=1))
    assert not en_retard({**ticket, "statut": "Résolu"}, echeance(ticket) + timedelta(days=9))
    assert (libelle_delai(72), libelle_delai(36)) == ("3 j", "36 h")


def test_agent_rattache_a_un_service(base: BaseDeDonnees) -> None:
    base.creer_agent("agent.bourse1", "Agent Bourse", "motdepasse1", "Bourse")
    agent = base.authentifier("agent.bourse1", "motdepasse1")
    assert agent is not None and (agent["role"], agent["service"]) == ("agent", "Bourse")
    admin = base.authentifier(config.ADMIN_IDENTIFIANT_DEFAUT, config.ADMIN_MOT_DE_PASSE_DEFAUT)
    assert admin is not None and admin["service"] is None
    with pytest.raises(ValueError):
        base.creer_agent("agent.bourse1", "Doublon", "motdepasse1", "Bourse")
    with pytest.raises(ValueError):
        base.creer_agent("x.y", "Agent", "motdepasse1", "Cantine")


def test_badge_a_verifier_absent_sur_un_ticket_resolu() -> None:
    ticket = {"alerte": "Confiance faible sur le service (50%)", "statut": "En cours"}
    assert a_verifier(ticket)
    assert not a_verifier({**ticket, "statut": "Résolu"})
    assert not a_verifier({**ticket, "alerte": ""})


def test_taux_de_correction(base: BaseDeDonnees) -> None:
    assert taux_correction([]) == 0.0
    corrige, intact = creer(base, "Technique"), creer(base, "Bourse")
    base.modifier_ticket(corrige, service="Scolarité", agent_id=1)
    assert taux_correction(base.lister_tickets()) == pytest.approx(0.5)
    base.modifier_ticket(intact, statut="Résolu")  # un changement de statut n'est pas une correction
    assert taux_correction(base.lister_tickets()) == pytest.approx(0.5)


def test_migration_nouvelles_colonnes_services_et_tickets(tmp_path: Path) -> None:
    base = BaseDeDonnees(tmp_path / "ancienne-v4.db")
    base.initialiser()
    reference = creer(base)
    with base.connexion() as conn:
        for colonne in NOUVELLES_COLONNES_SERVICES:
            conn.execute(f"ALTER TABLE services DROP COLUMN {colonne}")
        conn.execute("ALTER TABLE tickets DROP COLUMN route_valide")
    base.initialiser()
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["route_valide"] == 1  # reste visible des services
    assert base.lister_parametres_services()["Bourse"]["delai_heures"] == config.DELAI_DEFAUT_HEURES


# ------------------------------------------------------------------- Seed
MAINTENANT = datetime(2026, 12, 7, 14, 0)


def test_seed_volumes_et_absence_de_doublons(base: BaseDeDonnees) -> None:
    assert peupler(base, MAINTENANT) == {"tickets": NB_TICKETS}
    assert peupler(base, MAINTENANT) == {"tickets": 0}  # idempotent
    with base.connexion() as conn:
        roles = dict(conn.execute("SELECT role, COUNT(*) FROM utilisateurs GROUP BY role").fetchall())
        par_service = dict(conn.execute(
            "SELECT s.nom, COUNT(*) FROM utilisateurs u JOIN services s ON s.id = u.service_id "
            "WHERE u.role = 'agent' GROUP BY s.nom").fetchall())
    assert roles == {"admin": 1, "agent": 12, "etudiant": NB_ETUDIANTS}
    assert par_service == {s: 3 for s in config.SERVICES}
    assert len(base.lister_tickets()) == NB_TICKETS


def test_seed_donnees_exploitables(base: BaseDeDonnees) -> None:
    peupler(base, MAINTENANT)
    tickets = base.lister_tickets()
    assert {t["statut"] for t in tickets} == set(config.STATUTS)
    en_attente = base.lister_tickets(route_valide=False)
    assert en_attente and all(t["confiance_service"] < SEUIL_CONFIANCE and t["statut"] == "Nouveau"
                              for t in en_attente)
    assert any(t["confiance_service"] < SEUIL_CONFIANCE and t["route_valide"] for t in tickets)
    assert base.lister_corrections() and taux_correction(tickets) > 0
    assert any(en_retard(t, MAINTENANT) for t in tickets)
    assert sum(base.resolus_du_jour(s, MAINTENANT.date()) for s in config.SERVICES) > 0
    assert all(t["date_resolution"] for t in tickets if t["statut"] == "Résolu")
    assert base.authentifier("20260001", "Demo@2026", roles=("etudiant",)) is not None
    agent = base.authentifier("agent.bourse1", "Demo@2026")
    assert agent is not None and agent["service"] == "Bourse"


# --------------------------------------- Interface : déconnexion, étudiant, service
def test_deconnexion_reinitialise_la_session(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "d.db")
    base.initialiser()
    base.creer_agent("agent.bourse1", "Agent Bourse", "motdepasse1", "Bourse")
    app = se_connecter(lancer(base.chemin, monkeypatch), "agent.bourse1", "motdepasse1")
    assert app.session_state["utilisateur"]["service"] == "Bourse"
    assert app.sidebar.radio[0].value == "Espace service"
    next(b for b in app.sidebar.button if b.label == "Se déconnecter").click().run()
    assert not app.exception
    for cle in ("utilisateur", "etudiant", "dernier_ticket", "espace_cible"):
        assert cle not in app.session_state
    assert app.sidebar.radio[0].value == "Accueil"
    assert app.sidebar.radio[0].options == ["Accueil", "Connexion", "Aide et contact"]


def test_etudiant_ne_voit_ni_score_ni_service_non_valide(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "e.db")
    base.initialiser()
    etudiant = creer_etudiant(base, "20231234")
    creer(base, "Bourse", etudiant_id=etudiant, confiance=0.4)
    creer(base, "Technique", etudiant_id=etudiant, confiance=0.9)
    app = se_connecter(lancer(base.chemin, monkeypatch), "20231234", "motdepasse1")
    assert not app.exception and not app.progress  # aucune barre de confiance
    tableau = app.dataframe[0].value
    services = dict(zip(tableau["Référence"], tableau["Service"]))
    assert services == {"TCK-0001": LIBELLE_EN_ATTENTE, "TCK-0002": "Technique"}


def test_agent_ne_voit_que_les_tickets_routes_de_son_service(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "s.db")
    base.initialiser()
    base.creer_agent("agent.bourse1", "Agent Bourse", "motdepasse1", "Bourse")
    ma_file = creer(base, "Bourse")
    creer(base, "Technique")                    # autre service
    creer(base, "Bourse", confiance=0.3)        # pas encore validé
    app = se_connecter(lancer(base.chemin, monkeypatch), "agent.bourse1", "motdepasse1")
    assert not app.exception
    assert [b.key for b in app.button if b.key and b.key.startswith("kb_")] == [
        f"kb_{ma_file}_En cours"]
    app.button(key=f"kb_{ma_file}_En cours").click().run()
    app.button(key=f"kb_{ma_file}_Résolu").click().run()
    assert base.rechercher_ticket(ma_file)["statut"] == "Résolu"
    assert base.resolus_du_jour("Bourse") == 1
    assert any(m.label == "Résolus aujourd'hui / capacité" and m.value == "1 / 10"
               for m in app.metric)


def test_admin_assigne_un_ticket_en_attente(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = BaseDeDonnees(tmp_path / "v.db")
    base.initialiser()
    reference = creer(base, "Technique", confiance=0.3)
    app = se_connecter(lancer(base.chemin, monkeypatch), config.ADMIN_IDENTIFIANT_DEFAUT,
                       config.ADMIN_MOT_DE_PASSE_DEFAUT)
    assert not app.exception
    assert not any(b.key == f"kb_{reference}_En cours" for b in app.button)  # hors Kanban
    app.selectbox(key=f"val_service_{reference}").set_value("Bibliothèque")
    app.button(key=f"valider_{reference}").click().run()
    assert not app.exception
    ticket = base.rechercher_ticket(reference)
    assert ticket is not None and ticket["route_valide"] and ticket["service"] == "Bibliothèque"
    assert any(b.key == f"kb_{reference}_En cours" for b in app.button)
