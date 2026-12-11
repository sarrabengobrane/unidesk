"""Composants visuels d'UniDesk : style, bandeau, pastilles, chronologie, assistant."""

import html
import re
import unicodedata
from pathlib import Path

import streamlit as st

from src.delais import echeance, libelle_delai
from src.regles_metier import service_affiche
from src.validation import MAX_DESCRIPTION, MIN_DESCRIPTION

CHEMIN_CSS = Path(__file__).resolve().parent / "assets" / "style.css"
NOM_SITE = "UniDesk"
SLOGAN = "Votre espace de demandes et de réclamations"

LOGO = (
    '<svg width="46" height="46" viewBox="0 0 40 40" aria-hidden="true">'
    '<rect width="40" height="40" rx="11" fill="#52ab98"/>'
    '<path d="M12 11v11a8 8 0 0 0 16 0V11" stroke="#fff" stroke-width="4" '
    'fill="none" stroke-linecap="round"/></svg>'
)

_CLASSES_PASTILLE = {
    "Faible": "p-clair", "Moyenne": "p-accent", "Haute": "p-fonce",
    "Nouveau": "p-clair", "En cours": "p-accent", "Résolu": "p-fonce",
    "À vérifier": "p-alerte", "Doublon probable": "p-alerte",
    "En retard": "p-alerte",
}


def appliquer_style() -> None:
    """Injecte la feuille de style (fond animé, cartes, boutons)."""
    st.markdown(f"<style>{CHEMIN_CSS.read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)


def bandeau() -> None:
    """Affiche le logo et le nom du site."""
    st.markdown(
        f'<div class="bandeau">{LOGO}<div><div class="marque">{NOM_SITE}</div>'
        f'<div class="slogan">{SLOGAN}</div></div></div>',
        unsafe_allow_html=True)


def marque_connexion(sous_titre: str) -> None:
    """En-tête de la carte de connexion : logo, nom du site et sous-titre."""
    st.markdown(
        f'<div class="login-marque">{LOGO}<span>{NOM_SITE}</span></div>'
        f'<p class="login-sous-titre">{html.escape(sous_titre)}</p>',
        unsafe_allow_html=True)


def hero() -> None:
    """Grande bannière de la page d'accueil."""
    st.markdown(
        f'<div class="hero"><h1>Bienvenue sur {NOM_SITE}</h1>'
        "<p>Déposez vos réclamations en quelques clics. Elles sont orientées "
        "vers le bon service et vous suivez leur avancement en temps réel.</p></div>",
        unsafe_allow_html=True)


def etapes() -> None:
    """Les trois étapes du parcours, présentées en cartes."""
    cartes = (
        ("1", "Déposez", "Créez votre compte, choisissez votre classe et décrivez votre demande."),
        ("2", "Orientation", "Votre réclamation est dirigée vers le bon service avec un niveau d'urgence."),
        ("3", "Suivez", "Consultez l'avancement de chaque ticket jusqu'à sa résolution."),
    )
    contenu = "".join(
        f'<div class="carte"><span class="num">{n}</span><h4>{t}</h4><p>{d}</p></div>'
        for n, t, d in cartes)
    st.markdown(f'<div class="cartes">{contenu}</div>', unsafe_allow_html=True)


def pastille(texte: str) -> str:
    """Retourne le HTML d'une pastille colorée (le texte est échappé)."""
    classe = _CLASSES_PASTILLE.get(texte, "p-clair")
    return f'<span class="pastille {classe}">{html.escape(texte)}</span>'


def chronologie(statut: str, creation: str, maj: str) -> str:
    """Retourne le HTML de la frise « Reçue, En traitement, Résolue »."""
    etapes_ = (
        ("Reçue", True, creation),
        ("En traitement", statut in ("En cours", "Résolu"),
         maj if statut == "En cours" else ""),
        ("Résolue", statut == "Résolu", maj if statut == "Résolu" else ""),
    )
    blocs = "".join(
        f'<div class="etape{" fait" if fait else ""}">'
        f'<div class="point">{"✓" if fait else i}</div>'
        f'<div class="titre">{titre}</div><div class="date">{html.escape(date)}</div></div>'
        for i, (titre, fait, date) in enumerate(etapes_, start=1))
    return f'<div class="chrono">{blocs}</div>'


def echapper_markdown(texte: str) -> str:
    """Neutralise le balisage Markdown d'un texte saisi par un utilisateur."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~$:<])", r"\\\1", texte)


# ------------------------------------------------- Assistant étudiant (chat)
# Textes et règles de « UniDesk Bot » : fonctions pures, sans Streamlit ni base.
MESSAGE_ACCUEIL = (
    "Bonjour, je suis **UniDesk Bot**. Je peux vous aider de deux façons :\n\n"
    "- **décrivez-moi votre réclamation** en quelques phrases, je l'enregistre et "
    "je l'oriente ;\n"
    "- cliquez sur **« Suivre mes tickets »** pour voir où en sont vos demandes.\n\n"
    "Pensez à choisir votre classe dans le volet « Ma classe » avant d'envoyer "
    "votre demande.")
MOTS_SUIVI = ("mes tickets", "suivi", "statut")
LONGUEUR_MAX_COMMANDE = 40  # au-delà, c'est une réclamation, pas une commande
NB_TICKETS_CHAT = 10
_LONGUEUR_OBJET = 60


def _sans_accents(texte: str) -> str:
    decompose = unicodedata.normalize("NFKD", texte.lower())
    return "".join(c for c in decompose if not unicodedata.combining(c))


def veut_le_suivi(message: str) -> bool:
    """Détecte une demande de suivi : message court contenant un mot-clé."""
    texte = _sans_accents(message.strip())
    return len(texte) <= LONGUEUR_MAX_COMMANDE and any(m in texte for m in MOTS_SUIVI)


def verifier_message(message: str, classe: str | None) -> str | None:
    """Retourne la réponse d'erreur du bot si le message n'est pas exploitable."""
    if not classe:
        return ("Avant d'enregistrer votre demande, choisissez votre cycle, votre "
                "filière puis votre classe dans le volet **« Ma classe »**.")
    longueur = len(message.strip())
    if longueur < MIN_DESCRIPTION:
        return (f"Votre message est trop court : décrivez votre problème en au moins "
                f"{MIN_DESCRIPTION} caractères pour que je puisse l'orienter.")
    if longueur > MAX_DESCRIPTION:
        return f"Votre message est trop long (maximum {MAX_DESCRIPTION} caractères)."
    return None


def objet_depuis(message: str) -> str:
    """Déduit l'objet du ticket des premiers mots du message."""
    texte = " ".join(message.split())
    objet = texte[:_LONGUEUR_OBJET]
    if len(texte) > _LONGUEUR_OBJET and " " in objet:
        objet = objet.rsplit(" ", 1)[0] + "…"
    return objet


def reponse_enregistrement(ticket: dict, doublon: str = "", doublon_propre: bool = False) -> str:
    """Réponse du bot après enregistrement : jamais de score de confiance."""
    reference = ticket["reference"]
    if not ticket["route_valide"]:
        texte = (f"Votre demande (#{reference}) a bien été enregistrée. Elle est en "
                 "attente de vérification par un administrateur avant affectation à "
                 "un service.")
    else:
        limite = echeance(ticket)
        texte = (f"Votre demande (#{reference}) a bien été enregistrée et attribuée au "
                 f"service **{ticket['service']}** (urgence : **{ticket['urgence']}**). "
                 f"Délai cible de traitement : **{libelle_delai(ticket['delai_heures'])}**, "
                 f"soit avant le {limite:%d/%m/%Y à %H:%M}.")
    if doublon and doublon_propre:
        texte += f"\n\nVous avez déjà déposé une demande proche : **{doublon}**."
    elif doublon:
        texte += "\n\nUn problème proche a déjà été signalé : les agents en tiennent compte."
    return texte


def liste_tickets_chat(tickets: list[dict]) -> str:
    """Tableau Markdown des tickets de l'étudiant (les plus récents d'abord)."""
    if not tickets:
        return "Vous n'avez encore déposé aucune réclamation."
    lignes = ["| Référence | Objet | Service | Urgence | Statut |", "|---|---|---|---|---|"]
    for t in tickets[:NB_TICKETS_CHAT]:
        service = service_affiche(t["service"], bool(t["route_valide"]))
        lignes.append(f"| {t['reference']} | {echapper_markdown(t['objet'][:50])} | "
                      f"{service} | {t['urgence']} | {t['statut']} |")
    entete = f"Voici vos tickets ({len(tickets)} au total) :"
    if len(tickets) > NB_TICKETS_CHAT:
        entete = f"Voici vos {NB_TICKETS_CHAT} derniers tickets ({len(tickets)} au total) :"
    return entete + "\n\n" + "\n".join(lignes)
