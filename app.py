"""Interface Streamlit du système de tri des réclamations étudiantes."""

import os
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src import config, referentiel
from src.database import ROLE_ETUDIANT, TOUS_LES_ROLES, BaseDeDonnees
from src.delais import echeance, en_retard, libelle_delai
from src.nlp_classifier import ClassificateurNLP
from src.regles_metier import (
    SEUIL_CONFIANCE,
    a_verifier,
    appliquer_regles,
    service_affiche,
    taux_correction,
)
from src.seed import peupler
from src.similarite import NB_TICKETS_RECENTS, plus_similaire
from src.validation import (
    MAX_DESCRIPTION,
    valider_inscription,
    valider_nouveau_mot_de_passe,
)

# Palette du thème (voir aussi .streamlit/config.toml).
PRINCIPAL, CLAIR, ACCENT, TEXTE = "#2b6777", "#c8d8e4", "#52ab98", "#1e3a43"
COULEURS_URGENCE = {"Faible": CLAIR, "Moyenne": ACCENT, "Haute": PRINCIPAL}
PAGE_CONNEXION = "Connexion"
ESPACE_ETUDIANT = "Espace étudiant"
ESPACE_ADMIN = "Espace administrateur"
ESPACE_SERVICE = "Espace service"
PAGE_ACCUEIL = "Accueil"
# Clés de session propres à l'utilisateur connecté (identité, rôle, service, brouillons).
CLES_SESSION = ("etudiant", "utilisateur", "chat", "message",
                "message_parametres", "mode_connexion", "espace_cible")
LIBELLES_STATUT = {"Nouveau": "À traiter", "En cours": "En cours", "Résolu": "Résolu"}

COLONNES = {
    "reference": "Référence",
    "nom_etudiant": "Étudiant",
    "identifiant_etudiant": "Matricule / e-mail",
    "cycle": "Cycle",
    "formation": "Filière",
    "classe": "Classe",
    "objet": "Objet",
    "description": "Description",
    "service": "Service",
    "urgence": "Urgence",
    "statut": "Statut",
    "confiance_service": "Confiance service",
    "confiance_urgence": "Confiance urgence",
    "service_predit": "Service prédit",
    "urgence_predite": "Urgence prédite",
    "traite_par": "Traité par",
    "date_creation": "Créé le",
    "date_maj": "Mis à jour le",
    "alerte": "Alerte",
    "similaire_a": "Réclamation similaire",
    "score_similarite": "Score de similarité",
    "echeance": "Échéance",
    "retard": "Retard",
}
def lire_parametre(nom: str, defaut: str) -> str:
    """Lit un réglage dans l'environnement, puis dans les secrets Streamlit."""
    if nom in os.environ:
        return os.environ[nom]
    try:
        return str(st.secrets[nom])
    except (FileNotFoundError, KeyError):
        return defaut


@st.cache_resource
def obtenir_base(chemin: str) -> BaseDeDonnees:
    """Initialise la base une seule fois par processus."""
    base = BaseDeDonnees(chemin)
    base.initialiser(
        lire_parametre("ADMIN_USERNAME", config.ADMIN_IDENTIFIANT_DEFAUT),
        lire_parametre("ADMIN_PASSWORD", config.ADMIN_MOT_DE_PASSE_DEFAUT),
    )
    if lire_parametre("APP_SEED_DEMO", "0") == "1":  # démonstration : voir src/seed.py
        peupler(base)
    return base


@st.cache_resource(show_spinner="Préparation du modèle de classification…")
def obtenir_classificateur() -> ClassificateurNLP:
    """Charge le modèle (ou l'entraîne au premier démarrage)."""
    return ClassificateurNLP.charger_ou_entrainer()


# ------------------------------------------------------------ Composants
def afficher_ticket(ticket: dict) -> None:
    """Affiche le détail d'un ticket avec sa chronologie."""
    st.subheader(ticket["reference"])
    st.markdown(ui.chronologie(ticket["statut"], ticket["date_creation"],
                               ticket["date_maj"]), unsafe_allow_html=True)
    colonnes = st.columns(3)
    colonnes[0].metric("Service", service_affiche(ticket["service"], bool(ticket["route_valide"])),
                       border=True)
    colonnes[1].metric("Urgence", ticket["urgence"], border=True)
    colonnes[2].metric("Classe", ticket["classe"], border=True)
    with st.container(border=True):
        st.markdown(f"**{ui.echapper_markdown(ticket['objet'])}**")
        st.text(ticket["description"])


# ------------------------------------------------------- Connexion unique
def ouvrir_session(utilisateur: dict) -> None:
    """Enregistre la session et ouvre l'espace correspondant au rôle du compte."""
    vider_session()
    if utilisateur["role"] == ROLE_ETUDIANT:
        st.session_state["etudiant"] = utilisateur
        st.session_state["espace_cible"] = ESPACE_ETUDIANT
    else:
        st.session_state["utilisateur"] = utilisateur
        st.session_state["espace_cible"] = (
            ESPACE_ADMIN if utilisateur["role"] == "admin" else ESPACE_SERVICE)
    st.rerun()


def vider_session() -> None:
    """Supprime de ``st.session_state`` tout ce qui concerne l'utilisateur connecté."""
    for cle in CLES_SESSION:
        st.session_state.pop(cle, None)


def choisir_mode_connexion(mode: str) -> None:
    """Rappel de bouton : bascule entre connexion et création de compte."""
    st.session_state["mode_connexion"] = mode


def page_connexion(base: BaseDeDonnees) -> None:
    """Page unique d'identification : le rôle du compte décide de l'espace ouvert.

    La création de compte, proposée sur la même page, ne crée que des étudiants ;
    les comptes du personnel ne peuvent pas être créés depuis l'interface.
    """
    inscription = st.session_state.get("mode_connexion") == "inscription"
    with st.container(key="carte_connexion"):
        ui.marque_connexion(
            "Créez votre compte étudiant" if inscription
            else "Connectez-vous à votre espace privé")
        if inscription:
            formulaire_inscription(base)
        else:
            formulaire_connexion(base)


def formulaire_connexion(base: BaseDeDonnees) -> None:
    """Identifiant et mot de passe, valables pour les étudiants comme pour le personnel."""
    with st.form("connexion", border=False):
        identifiant = st.text_input("Identifiant", key="conn_identifiant",
                                    icon=":material/person:")
        mot_de_passe = st.text_input("Mot de passe", type="password", key="conn_mdp",
                                     icon=":material/lock:")
        valider = st.form_submit_button("Se connecter", type="primary", width="stretch",
                                        icon=":material/arrow_forward:",
                                        icon_position="right")
    if valider:
        utilisateur = base.authentifier(identifiant, mot_de_passe, roles=TOUS_LES_ROLES)
        if utilisateur is None:
            st.error("Identifiant ou mot de passe incorrect.")
        else:
            ouvrir_session(utilisateur)
    st.caption("Étudiant : matricule ou e-mail. Personnel : identifiant fourni par l'administration.")
    st.button("Pas encore de compte ? Créer un compte étudiant", type="tertiary",
              key="vers_inscription", on_click=choisir_mode_connexion,
              args=("inscription",), width="stretch")


def formulaire_inscription(base: BaseDeDonnees) -> None:
    """Création d'un compte étudiant (rôle fixé à « etudiant », jamais choisi)."""
    with st.form("inscription", border=False):
        identifiant = st.text_input("Matricule ou e-mail", key="ins_identifiant",
                                    icon=":material/badge:")
        nom = st.text_input("Nom et prénom", key="ins_nom", icon=":material/person:")
        mot_de_passe = st.text_input("Mot de passe (8 caractères minimum)",
                                     type="password", key="ins_mdp",
                                     icon=":material/lock:")
        confirmation = st.text_input("Confirmer le mot de passe", type="password",
                                     key="ins_confirmation", icon=":material/lock:")
        creer = st.form_submit_button("Créer mon compte", type="primary", width="stretch",
                                      icon=":material/arrow_forward:",
                                      icon_position="right")
    if creer:
        erreurs = valider_inscription(identifiant, nom, mot_de_passe, confirmation)
        for erreur in erreurs:
            st.error(erreur)
        if not erreurs:
            try:
                identifiant_numerique = base.creer_etudiant(identifiant, nom, mot_de_passe)
            except ValueError as exception:
                st.error(str(exception))
            else:
                ouvrir_session({
                    "id": identifiant_numerique, "identifiant": identifiant.strip(),
                    "nom_complet": nom.strip(), "role": ROLE_ETUDIANT})
    st.caption("La création de compte est réservée aux étudiants.")
    st.button("J'ai déjà un compte", type="tertiary", key="vers_connexion",
              on_click=choisir_mode_connexion, args=("connexion",), width="stretch")


# ---------------------------------------------------------------- Étudiant


def choisir_classe(n: int) -> str | None:
    """Sélection en cascade : cycle, puis filière, puis classe.

    Chaque étape n'apparaît qu'après la précédente ; les clés des widgets
    dépendent du choix amont pour repartir de zéro quand il change.

    Returns:
        Le code de la classe choisie, ou ``None``.
    """
    cycle = st.pills("1. Cycle d'études", referentiel.CYCLES, key=f"cycle_{n}")
    if not cycle:
        return None
    formation = st.pills("2. Filière", referentiel.formations(cycle),
                         key=f"formation_{n}_{cycle}")
    if not formation:
        return None
    classes = {c.code: c.affichage for c in referentiel.classes_de(cycle, formation)}
    return st.pills("3. Classe", list(classes), format_func=classes.get,
                    key=f"classe_{n}_{cycle}_{formation}")


def traiter_message(base: BaseDeDonnees, etudiant: dict, message: str,
                    classe: str | None) -> str:
    """Réponse de UniDesk Bot : suivi, erreur de saisie ou enregistrement du ticket."""
    if ui.veut_le_suivi(message):
        return ui.liste_tickets_chat(base.lister_tickets(etudiant_id=etudiant["id"]))
    if erreur := ui.verifier_message(message, classe):
        return erreur
    prediction = appliquer_regles(message, obtenir_classificateur().predire(message))
    similaire = plus_similaire(message, base.lister_tickets(limite=NB_TICKETS_RECENTS))
    reference_proche, score = similaire or ("", 0.0)
    mes_references = {t["reference"]
                      for t in base.lister_tickets(etudiant_id=etudiant["id"])}
    reference = base.creer_ticket(
        etudiant["id"], classe, ui.objet_depuis(message), message.strip(),
        prediction.categorie, prediction.urgence,
        prediction.confiance_categorie, prediction.confiance_urgence,
        alerte=" | ".join(prediction.alertes),
        similaire_a=reference_proche, score_similarite=score)
    ticket = base.rechercher_ticket(reference, etudiant["id"])
    return ui.reponse_enregistrement(
        ticket, reference_proche, reference_proche in mes_references)


def ajouter_echange(question: str, reponse: str) -> None:
    """Ajoute une question de l'étudiant et la réponse du bot à la conversation."""
    st.session_state["chat"] += [{"role": "user", "content": question},
                                 {"role": "assistant", "content": reponse}]


def suivre_dans_le_chat(base: BaseDeDonnees, etudiant: dict) -> None:
    """Rappel du bouton rapide : le bot affiche la liste à jour des tickets."""
    ajouter_echange("Suivre mes tickets", traiter_message(
        base, etudiant, "mes tickets", None))


def afficher_bulle(message: dict) -> None:
    """Affiche une bulle ; le texte saisi par l'étudiant est neutralisé."""
    with st.chat_message(message["role"]):
        st.markdown(ui.echapper_markdown(message["content"])
                    if message["role"] == "user" else message["content"])


def assistant_etudiant(base: BaseDeDonnees, etudiant: dict) -> None:
    """Assistant conversationnel : dépôt d'une réclamation et suivi, 100 % local."""
    historique = st.session_state.setdefault(
        "chat", [{"role": "assistant", "content": ui.MESSAGE_ACCUEIL}])
    with st.expander("Ma classe", expanded=True):
        classe = choisir_classe("chat")
    for message in historique:
        afficher_bulle(message)
    st.button("📋 Suivre mes tickets", key="chat_suivi",
              on_click=suivre_dans_le_chat, args=(base, etudiant))
    if message := st.chat_input("Décrivez votre réclamation…",
                                max_chars=MAX_DESCRIPTION, key="chat_saisie"):
        ajouter_echange(message, traiter_message(base, etudiant, message, classe))
        for nouveau in historique[-2:]:
            afficher_bulle(nouveau)


def suivi_tickets(base: BaseDeDonnees, etudiant: dict) -> None:
    """Recherche par référence et liste des tickets de l'étudiant connecté."""
    with st.form("suivi"):
        reference = st.text_input("Rechercher par référence", placeholder="TCK-0001")
        chercher = st.form_submit_button("Rechercher")
    if chercher:
        if not reference.strip():
            st.warning("Saisissez une référence.")
        else:
            ticket = base.rechercher_ticket(reference, etudiant["id"])
            if ticket is None:
                st.error("Aucun de vos tickets ne correspond à cette référence.")
            else:
                afficher_ticket(ticket)
    tickets = base.lister_tickets(etudiant_id=etudiant["id"])
    st.markdown(f"#### Mes tickets ({len(tickets)})")
    if not tickets:
        st.info("Vous n'avez encore déposé aucune réclamation.")
        return
    tableau = pd.DataFrame(tickets).assign(service=[
        service_affiche(t["service"], bool(t["route_valide"])) for t in tickets
    ])[["reference", "objet", "service", "urgence", "statut", "date_creation"]
       ].rename(columns=COLONNES)
    evenement = st.dataframe(
        tableau, hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row", key="mes_tickets")
    st.caption("Cliquez sur une ligne pour afficher le détail du ticket.")
    if evenement.selection.rows:
        afficher_ticket(tickets[evenement.selection.rows[0]])


def onglet_profil(base: BaseDeDonnees, etudiant: dict) -> None:
    """Informations du compte et changement de mot de passe."""
    compte = base.obtenir_utilisateur(etudiant["id"]) or etudiant
    colonnes = st.columns(3)
    colonnes[0].metric("Nom", compte["nom_complet"], border=True)
    colonnes[1].metric("Identifiant", compte["identifiant"], border=True)
    colonnes[2].metric("Tickets déposés",
                       len(base.lister_tickets(etudiant_id=etudiant["id"])), border=True)
    st.markdown("#### Changer mon mot de passe")
    with st.form("changer_mdp", clear_on_submit=True):
        ancien = st.text_input("Mot de passe actuel", type="password")
        nouveau = st.text_input("Nouveau mot de passe (8 caractères minimum)",
                                type="password")
        confirmation = st.text_input("Confirmer le nouveau mot de passe", type="password")
        envoyer = st.form_submit_button("Mettre à jour", type="primary")
    if not envoyer:
        return
    erreurs = valider_nouveau_mot_de_passe(ancien, nouveau, confirmation)
    for erreur in erreurs:
        st.error(erreur)
    if erreurs:
        return
    if base.changer_mot_de_passe(etudiant["id"], ancien, nouveau):
        st.success("Votre mot de passe a été modifié.")
    else:
        st.error("Le mot de passe actuel est incorrect.")


def espace_etudiant(base: BaseDeDonnees) -> None:
    """Espace étudiant : assistant, suivi et profil (étudiant connecté)."""
    st.header("Espace étudiant")
    etudiant = st.session_state["etudiant"]
    assistant, suivi, profil = st.tabs(["Assistant", "Mes tickets", "Mon profil"])
    with assistant:
        assistant_etudiant(base, etudiant)
    with suivi:
        suivi_tickets(base, etudiant)
    with profil:
        onglet_profil(base, etudiant)


# ---------------------------------------------------------- Administration
def preparer_csv(tableau: pd.DataFrame) -> bytes:
    """Produit un CSV lisible par Excel (version française).

    Les cellules commençant par un caractère de formule sont neutralisées pour
    empêcher l'injection de formules dans le tableur.
    """
    def neutraliser(valeur: object) -> object:
        if isinstance(valeur, str) and valeur.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + valeur
        return valeur

    sur = tableau.apply(lambda colonne: colonne.map(neutraliser))
    return sur.to_csv(index=False, sep=";").encode("utf-8-sig")


def onglet_tickets(base: BaseDeDonnees) -> None:
    """Tableau filtrable, recherche texte et export CSV de la sélection."""
    colonnes = st.columns(4)
    filtres = []
    for colonne, (libelle, options) in zip(colonnes, (
        ("Service", config.SERVICES),
        ("Urgence", config.URGENCES),
        ("Statut", config.STATUTS),
        ("Filière", referentiel.toutes_les_formations()),
    )):
        choix = colonne.selectbox(libelle, ("Tous", *options), key=f"filtre_{libelle}")
        filtres.append(None if choix == "Tous" else choix)
    service, urgence, statut, formation = filtres
    tickets = base.lister_tickets(service, urgence, statut, formation=formation)
    gauche, droite = st.columns([3, 1], vertical_alignment="bottom")
    recherche = gauche.text_input(
        "🔎 Rechercher (référence, étudiant, objet, description)", key="recherche"
    ).strip().lower()
    if droite.toggle("À vérifier uniquement", key="filtre_a_verifier"):
        tickets = [t for t in tickets if a_verifier(t)]
    if recherche:
        tickets = [
            t for t in tickets
            if recherche in " ".join(
                str(t[c]) for c in ("reference", "nom_etudiant", "identifiant_etudiant",
                                    "objet", "description")).lower()
        ]
    if not tickets:
        st.info("Aucun ticket ne correspond aux filtres.")
        return
    tableau = pd.DataFrame(tickets)
    affichage = tableau.assign(
        verification=[
            "⏳ À valider" if not t["route_valide"]
            else "⚠ À vérifier" if a_verifier(t) else "" for t in tickets],
        echeance=[f"{echeance(t):%d/%m/%Y %H:%M}" for t in tickets],
        retard=["⏰ En retard" if en_retard(t) else "" for t in tickets],
        doublon=[f"{r} ({s:.0%})" if r else ""
                 for r, s in zip(tableau["similaire_a"], tableau["score_similarite"])],
    )
    ordre = ["reference", "date_creation", "nom_etudiant", "classe", "objet", "service",
             "urgence", "statut", "verification", "echeance", "retard", "doublon",
             "confiance_service"]
    st.dataframe(
        affichage[ordre].rename(columns={
            **COLONNES, "verification": "Vérification", "doublon": "Similaire à"}),
        hide_index=True, width="stretch",
        column_config={COLONNES["confiance_service"]: st.column_config.ProgressColumn(
            COLONNES["confiance_service"], min_value=0.0, max_value=1.0, format="percent")})
    st.caption(f"{len(tickets)} ticket(s) affiché(s).")
    st.download_button(
        "Exporter la sélection en CSV",
        preparer_csv(tableau.rename(columns=COLONNES)),
        file_name="tickets.csv", mime="text/csv")


def onglet_traitement(base: BaseDeDonnees, agent_id: int) -> None:
    """Mise à jour du statut et correction de la classification."""
    if message := st.session_state.pop("message", None):
        st.success(message)
    tickets = {t["reference"]: t for t in base.lister_tickets()}
    if not tickets:
        st.info("Aucun ticket à traiter.")
        return
    reference = st.selectbox(
        "Ticket", list(tickets),
        format_func=lambda r: f"{r} — {tickets[r]['objet']}",
    )
    ticket = tickets[reference]
    with st.container(border=True):
        st.write(f"**{ticket['nom_etudiant']}** ({ticket['identifiant_etudiant']}) — "
                 f"{ticket['cycle']} · {ticket['formation']} · {ticket['classe']}")
        st.text(f"Objet : {ticket['objet']}\n\n{ticket['description']}")
    st.caption(f"Prédiction initiale : {ticket['service_predit']} / "
               f"{ticket['urgence_predite']}")
    if not ticket["route_valide"]:
        st.warning("**En attente de validation** (confiance sous "
                   f"{SEUIL_CONFIANCE:.0%}) : enregistrer assigne le ticket au service "
                   "choisi.", icon="⏳")
    if a_verifier(ticket):
        motifs = "\n".join(f"- {m}" for m in ticket["alerte"].split(" | "))
        st.warning(f"**Vérification recommandée**\n\n{motifs}", icon="⚠️")
    if ticket["similaire_a"]:
        st.info(f"Réclamation similaire détectée (ex. **{ticket['similaire_a']}**, "
                f"similarité {ticket['score_similarite']:.0%}).", icon="🔁")
    # Les clés incluent la référence pour réinitialiser les valeurs par ticket.
    with st.form(f"modifier_{reference}"):
        statut = st.selectbox(
            "Statut", config.STATUTS,
            index=config.STATUTS.index(ticket["statut"]), key=f"statut_{reference}")
        service = st.selectbox(
            "Service", config.SERVICES,
            index=config.SERVICES.index(ticket["service"]), key=f"service_{reference}")
        urgence = st.selectbox(
            "Urgence", config.URGENCES,
            index=config.URGENCES.index(ticket["urgence"]), key=f"urgence_{reference}")
        enregistrer = st.form_submit_button("Enregistrer", type="primary")
    if enregistrer:
        base.modifier_ticket(reference, statut=statut, service=service,
                             urgence=urgence, agent_id=agent_id,
                             valider=not ticket["route_valide"])
        st.session_state["message"] = f"Ticket {reference} mis à jour."
        st.rerun()
    if historique := base.lister_corrections(reference):
        with st.expander(f"Historique des corrections ({len(historique)})"):
            st.dataframe(_tableau_corrections(historique).drop(columns="Ticket"),
                         hide_index=True, width="stretch")


def _tableau_corrections(corrections: list[dict]) -> pd.DataFrame:
    """Journal des corrections mis en forme pour l'affichage."""
    return pd.DataFrame(corrections).rename(columns={
        "reference": "Ticket", "champ": "Champ", "ancienne_valeur": "Avant",
        "nouvelle_valeur": "Après", "agent": "Agent", "date_correction": "Date"})


def onglet_journal(base: BaseDeDonnees) -> None:
    """Journal de toutes les corrections de classification faites par les agents."""
    corrections = base.lister_corrections()
    if not corrections:
        st.info("Aucune correction enregistrée pour le moment.")
        return
    st.caption("Chaque changement de service ou d'urgence est conservé (ancienne et "
               "nouvelle valeur) : ces corrections serviront à réentraîner le modèle.")
    st.dataframe(_tableau_corrections(corrections), hide_index=True, width="stretch")
    st.caption(f"{len(corrections)} correction(s).")


def deplacer_ticket(base: BaseDeDonnees, reference: str, statut: str, agent_id: int) -> None:
    """Rappel des boutons du Kanban : change le statut d'un ticket."""
    base.modifier_ticket(reference, statut=statut, agent_id=agent_id)
    st.toast(f"{reference} : {statut}", icon="✅")


ACTIONS_KANBAN = {
    "Nouveau": (("▶ Prendre en charge", "En cours"),),
    "En cours": (("← À traiter", "Nouveau"), ("✓ Résolu", "Résolu")),
    "Résolu": (("↺ Rouvrir", "En cours"),),
}
MAX_PAR_COLONNE = 12


def vue_kanban(base: BaseDeDonnees, agent_id: int, service: str | None = None) -> None:
    """Kanban (À traiter, En cours, Résolu) des tickets routés.

    Vue unique : un agent la reçoit avec son service ; l'admin l'appelle sans service
    et voit tous les services. Les tickets en attente de validation n'y figurent pas.
    """
    tickets = base.lister_tickets(service=service, route_valide=True)
    if service:
        reglage = base.lister_parametres_services()[service]
        resolus = base.resolus_du_jour(service)
        colonnes = st.columns(3)
        colonnes[0].metric("Résolus aujourd'hui / capacité",
                           f"{resolus} / {reglage['capacite_jour']}", border=True)
        colonnes[1].metric("Délai cible", libelle_delai(reglage["delai_heures"]), border=True)
        colonnes[2].metric("En retard", sum(en_retard(t) for t in tickets), border=True)
        if resolus >= reglage["capacite_jour"]:
            st.warning("Capacité journalière atteinte.")
    for colonne, statut in zip(st.columns(3), config.STATUTS):
        du_statut = [t for t in tickets if t["statut"] == statut]
        with colonne:
            st.markdown(f"##### {LIBELLES_STATUT[statut]} ({len(du_statut)})")
            for ticket in du_statut[:MAX_PAR_COLONNE]:
                with st.container(border=True):
                    st.markdown(f"**{ticket['reference']}** · "
                                f"{ui.echapper_markdown(ticket['objet'][:60])}")
                    st.caption(f"{ticket['nom_etudiant']} · {ticket['classe']}")
                    pastilles = ui.pastille(ticket["urgence"])
                    if service is None:
                        pastilles += ui.pastille(ticket["service"])
                    if en_retard(ticket):
                        pastilles += ui.pastille("En retard")
                    if a_verifier(ticket):
                        pastilles += ui.pastille("À vérifier")
                    if ticket["similaire_a"]:
                        pastilles += ui.pastille("Doublon probable")
                    st.markdown(pastilles, unsafe_allow_html=True)
                    if statut != "Résolu":
                        st.caption(f"Échéance : {echeance(ticket):%d/%m/%Y %H:%M}")
                    for libelle, cible in ACTIONS_KANBAN[statut]:
                        st.button(libelle, key=f"kb_{ticket['reference']}_{cible}",
                                  on_click=deplacer_ticket,
                                  args=(base, ticket["reference"], cible, agent_id))
            if len(du_statut) > MAX_PAR_COLONNE:
                st.caption(f"+ {len(du_statut) - MAX_PAR_COLONNE} autre(s).")
            if not du_statut:
                st.caption("Aucun ticket.")


def assigner_ticket(base: BaseDeDonnees, reference: str, agent_id: int) -> None:
    """Rappel du bouton « Assigner » : confirme ou corrige le service d'un ticket."""
    service = st.session_state[f"val_service_{reference}"]
    base.modifier_ticket(reference, service=service, valider=True, agent_id=agent_id)
    st.toast(f"{reference} assigné à {service}", icon="✅")


def onglet_validation(base: BaseDeDonnees, agent_id: int) -> None:
    """File de validation : tickets sous le seuil de confiance, à assigner à la main."""
    en_attente = sorted(base.lister_tickets(route_valide=False),
                        key=lambda t: t["date_creation"])
    st.metric("Tickets en attente de validation", len(en_attente), border=True)
    if not en_attente:
        st.info("Aucun ticket à valider.")
        return
    st.caption(f"Confiance sous {SEUIL_CONFIANCE:.0%} : le ticket reste invisible des "
               "services jusqu'à son assignation.")
    for ticket in en_attente[:MAX_PAR_COLONNE]:
        reference = ticket["reference"]
        with st.container(border=True):
            st.markdown(f"**{reference}** · {ui.echapper_markdown(ticket['objet'])}")
            st.caption(f"{ticket['nom_etudiant']} · {ticket['classe']} · prédit : "
                       f"{ticket['service_predit']} ({ticket['confiance_service']:.0%}) · "
                       f"urgence {ticket['urgence']}")
            st.text(ticket["description"])
            gauche, droite = st.columns([3, 1], vertical_alignment="bottom")
            gauche.selectbox("Assigner au service", config.SERVICES,
                             index=config.SERVICES.index(ticket["service"]),
                             key=f"val_service_{reference}")
            droite.button("Assigner", type="primary", key=f"valider_{reference}",
                          on_click=assigner_ticket, args=(base, reference, agent_id))
    if len(en_attente) > MAX_PAR_COLONNE:
        st.caption(f"+ {len(en_attente) - MAX_PAR_COLONNE} autre(s) après traitement de "
                   "ceux-ci.")


def onglet_parametres(base: BaseDeDonnees) -> None:
    """Délai cible et capacité journalière de chaque service, avec le compteur du jour."""
    if message := st.session_state.pop("message_parametres", None):
        st.success(message)
    reglages = base.lister_parametres_services()
    with st.form("parametres_services"):
        saisies = {}
        for service, reglage in reglages.items():
            nom, delai, capacite, resolus = st.columns([1.2, 1, 1, 1.2],
                                                       vertical_alignment="bottom")
            nom.markdown(f"**{service}**")
            saisies[service] = (
                delai.number_input("Délai cible (heures)", 1, 24 * 60,
                                   reglage["delai_heures"], key=f"delai_{service}"),
                capacite.number_input("Capacité par jour", 1, 1000,
                                      reglage["capacite_jour"], key=f"capacite_{service}"))
            resolus.metric("Résolus aujourd'hui / capacité",
                           f"{base.resolus_du_jour(service)} / {reglage['capacite_jour']}")
        enregistrer = st.form_submit_button("Enregistrer", type="primary")
    if enregistrer:
        for service, (delai, capacite) in saisies.items():
            base.definir_parametres_service(service, int(delai), int(capacite))
        st.session_state["message_parametres"] = "Délais et capacités enregistrés."
        st.rerun()


def _style(figure: go.Figure, titre: str, hauteur: int = 330) -> go.Figure:
    """Applique l'apparence commune aux graphiques."""
    figure.update_layout(
        title=titre, title_font_size=16, height=hauteur, template="plotly_white",
        font={"color": TEXTE}, margin={"l": 10, "r": 10, "t": 50, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="")
    return figure


def _tableau_de_bord(base: BaseDeDonnees) -> None:
    """Indicateurs et graphiques essentiels, filtrés par période et par service."""
    brut = pd.DataFrame(base.lister_tickets())
    if brut.empty:
        st.info("Aucune statistique disponible pour le moment.")
        return
    brut["jour"] = pd.to_datetime(brut["date_creation"]).dt.date
    premier, aujourdhui = brut["jour"].min(), max(date.today(), brut["jour"].max())

    gauche, droite = st.columns([1, 2])
    periode = gauche.date_input(
        "Période", value=(premier, aujourdhui), min_value=premier,
        max_value=aujourdhui, key="stat_periode")
    services = droite.multiselect("Services", config.SERVICES,
                                  default=config.SERVICES, key="stat_services")
    debut, fin = periode if len(periode) == 2 else (premier, aujourdhui)
    donnees = brut[brut["jour"].between(debut, fin) & brut["service"].isin(services)]
    if donnees.empty:
        st.warning("Aucun ticket ne correspond à ces filtres.")
        return

    indicateurs = st.columns(5)
    indicateurs[0].metric("Tickets", len(donnees), border=True)
    indicateurs[1].metric("Non résolus", int((donnees["statut"] != "Résolu").sum()),
                          border=True)
    indicateurs[2].metric("En attente de validation", int((donnees["route_valide"] == 0).sum()),
                          border=True)
    indicateurs[3].metric("En retard", int(donnees.apply(en_retard, axis=1).sum()),
                          border=True)
    indicateurs[4].metric("Réclamations corrigées",
                          f"{taux_correction(donnees.to_dict('records')):.0%}", border=True)

    par_service = donnees["service"].value_counts().reindex(
        list(config.SERVICES), fill_value=0)
    fig_service = go.Figure(go.Bar(
        x=par_service.index, y=par_service.values, marker_color=PRINCIPAL,
        text=par_service.values, textposition="outside",
        hovertemplate="%{x}<br>%{y} ticket(s)<extra></extra>"))
    par_urgence = donnees["urgence"].value_counts().reindex(
        list(config.URGENCES), fill_value=0)
    fig_urgence = go.Figure(go.Pie(
        labels=par_urgence.index, values=par_urgence.values, hole=0.55, sort=False,
        marker={"colors": [COULEURS_URGENCE[u] for u in par_urgence.index],
                "line": {"color": PRINCIPAL, "width": 1}},
        hovertemplate="%{label}<br>%{value} ticket(s) (%{percent})<extra></extra>"))
    par_jour = donnees.groupby(["jour", "urgence"]).size().reset_index(name="Tickets")
    fig_temps = px.bar(
        par_jour, x="jour", y="Tickets", color="urgence",
        color_discrete_map=COULEURS_URGENCE,
        category_orders={"urgence": list(config.URGENCES)},
        labels={"jour": "Jour", "urgence": "Urgence"})
    fig_temps.update_traces(marker_line_color=PRINCIPAL, marker_line_width=0.5)

    gauche, droite = st.columns(2)
    options = {"config": {"displaylogo": False}, "width": "stretch"}
    gauche.plotly_chart(_style(fig_service, "Répartition par service"),
                        key="g_service", **options)
    droite.plotly_chart(_style(fig_urgence, "Répartition par urgence"),
                        key="g_urgence", **options)
    st.plotly_chart(_style(fig_temps, "Évolution des tickets par jour", 320),
                    key="g_temps", **options)


def onglet_statistiques(base: BaseDeDonnees) -> None:
    """Tableau de bord dynamique avec actualisation automatique optionnelle."""
    actualiser = st.toggle("Actualisation automatique (toutes les 10 s)",
                           key="actualisation")
    # Le fragment ne relance que cette zone quand on change un filtre.
    fragment = st.fragment(run_every=10 if actualiser else None)(_tableau_de_bord)
    fragment(base)


def espace_admin(base: BaseDeDonnees) -> None:
    """Espace réservé à l'administrateur."""
    utilisateur = st.session_state["utilisateur"]
    if utilisateur["role"] != "admin":
        st.error("Accès réservé à l'administrateur.")
        return
    st.header("Espace administrateur")
    validation, liste, kanban, traitement, parametres, journal, statistiques = st.tabs(
        ["À valider", "Tickets", "Kanban", "Traiter un ticket", "Délais et capacités",
         "Journal des corrections", "Tableau de bord"])
    # Le traitement est exécuté en premier pour que les autres onglets soient à jour.
    with traitement:
        onglet_traitement(base, utilisateur["id"])
    with validation:
        onglet_validation(base, utilisateur["id"])
    with liste:
        onglet_tickets(base)
    with kanban:
        vue_kanban(base, utilisateur["id"])
    with parametres:
        onglet_parametres(base)
    with journal:
        onglet_journal(base)
    with statistiques:
        onglet_statistiques(base)


def espace_service(base: BaseDeDonnees) -> None:
    """Espace d'un agent : Kanban des tickets assignés à son service uniquement."""
    utilisateur = st.session_state["utilisateur"]
    service = utilisateur.get("service")
    if utilisateur["role"] != "agent" or not service:
        st.error("Ce compte n'est rattaché à aucun service.")
        return
    st.header(f"Espace {service}")
    vue_kanban(base, utilisateur["id"], service)


def espace_personnel() -> str:
    """Page où mène la connexion : l'espace du compte connecté, sinon la connexion."""
    if "etudiant" in st.session_state:
        return ESPACE_ETUDIANT
    if "utilisateur" in st.session_state:
        return ESPACE_ADMIN if st.session_state["utilisateur"]["role"] == "admin" \
            else ESPACE_SERVICE
    return PAGE_CONNEXION


def pages_disponibles() -> tuple[str, ...]:
    """Pages du menu : un seul accès personnel, qui dépend de la session."""
    return (PAGE_ACCUEIL, espace_personnel(), "Aide et contact")


def aller_a(espace: str) -> None:
    """Rappel de bouton : change de page."""
    st.session_state["espace"] = espace


def deconnecter() -> None:
    """Ferme la session (identité, rôle, service, brouillons) et revient à l'accueil."""
    vider_session()
    st.session_state["espace_cible"] = PAGE_ACCUEIL
    st.rerun()


def barre_session() -> None:
    """Affiche le compte connecté et le bouton de déconnexion dans la barre latérale."""
    compte = st.session_state.get("etudiant") or st.session_state.get("utilisateur")
    if compte is None:
        return
    st.sidebar.write(f"Connecté : **{compte['nom_complet']}**")
    st.sidebar.caption(compte["identifiant"])
    if st.sidebar.button("Se déconnecter", key="deconnexion"):
        deconnecter()


def page_accueil(base: BaseDeDonnees) -> None:
    """Page d'accueil : présentation, étapes et chiffres clés."""
    ui.hero()
    connecte = espace_personnel() != PAGE_CONNEXION
    gauche, _ = st.columns([1.6, 3])
    gauche.button("Ouvrir mon espace" if connecte else "Se connecter ou créer un compte",
                  type="primary", on_click=aller_a, args=(espace_personnel(),),
                  key="cta_connexion")
    ui.etapes()
    tickets = base.lister_tickets()
    resolus = sum(t["statut"] == "Résolu" for t in tickets)
    colonnes = st.columns(3)
    colonnes[0].metric("Demandes reçues", len(tickets), border=True)
    colonnes[1].metric("Taux de résolution",
                       f"{resolus / len(tickets):.0%}" if tickets else "—", border=True)
    colonnes[2].metric("Services à votre écoute", len(config.SERVICES), border=True)
    st.caption("Services : " + " · ".join(config.SERVICES))


FAQ = (
    ("Comment déposer une réclamation ?",
     "Sur la page Connexion, créez un compte étudiant avec votre matricule ou votre "
     "e-mail, puis choisissez votre cycle, votre filière et votre classe. Rédigez "
     "l'objet et la description : vous recevez une référence du type TCK-0001."),
    ("Comment est choisi le service qui traite ma demande ?",
     "Le texte de votre demande est analysé automatiquement pour la diriger vers l'un des "
     "services : Scolarité, Bourse, Technique ou Bibliothèque. Un agent peut corriger "
     "l'orientation si elle est inexacte. Si l'analyse est trop incertaine, votre "
     "demande indique « En attente de vérification par l'admin » jusqu'à son "
     "assignation à un service."),
    ("Comment suivre l'avancement de ma demande ?",
     "Dans « Suivre mes tickets », saisissez la référence ou cliquez sur une ligne de la "
     "liste. La chronologie indique si la demande est reçue, en traitement ou résolue."),
    ("Que signifie le niveau d'urgence ?",
     "Il est estimé automatiquement (Faible, Moyenne, Haute) d'après les délais et la "
     "gravité décrits. Précisez vos échéances dans la description."),
    ("J'ai oublié mon mot de passe.",
     "La réinitialisation automatique n'est pas encore disponible : contactez l'assistance "
     "à l'adresse ci-dessous. Vous pouvez changer votre mot de passe depuis « Mon profil »."),
)


def page_aide() -> None:
    """Questions fréquentes, présentation et contact."""
    st.header("Aide et contact")
    for question, reponse in FAQ:
        with st.expander(question):
            st.write(reponse)
    gauche, droite = st.columns(2)
    with gauche, st.container(border=True):
        st.markdown("#### À propos")
        st.write(f"{ui.NOM_SITE} centralise les demandes des étudiants et les oriente vers "
                 "le bon service, pour des réponses plus rapides.")
    with droite, st.container(border=True):
        st.markdown("#### Contact")
        st.write("Assistance : support@unidesk.example")
        st.caption("Adresse d'exemple à remplacer par votre contact réel.")


def main() -> None:
    """Point d'entrée de l'application."""
    st.set_page_config(page_title=ui.NOM_SITE, page_icon="🎓", layout="wide")
    ui.appliquer_style()
    base = obtenir_base(lire_parametre("APP_DB_PATH", str(config.CHEMIN_BASE)))
    st.sidebar.markdown(f"### {ui.NOM_SITE}")
    pages = pages_disponibles()
    # Après une connexion ou une déconnexion, le menu change : on choisit la page
    # avant de créer le bouton radio (sa valeur ne peut plus être modifiée ensuite).
    cible = st.session_state.pop("espace_cible", None)
    if cible in pages:
        st.session_state["espace"] = cible
    elif st.session_state.get("espace") not in pages:
        st.session_state["espace"] = pages[0]
    espace = st.sidebar.radio("Navigation", pages, key="espace")
    barre_session()
    if espace != PAGE_CONNEXION:
        ui.bandeau()
    if espace == PAGE_ACCUEIL:
        page_accueil(base)
    elif espace == PAGE_CONNEXION:
        page_connexion(base)
    elif espace == ESPACE_ETUDIANT:
        espace_etudiant(base)
    elif espace == ESPACE_ADMIN:
        espace_admin(base)
    elif espace == ESPACE_SERVICE:
        espace_service(base)
    else:
        page_aide()


if __name__ == "__main__":
    main()
