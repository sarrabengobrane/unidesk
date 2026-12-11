"""Jeu de données de démonstration : comptes, tickets, corrections, délais.

Utilisation ::

    python -m src.seed            # peuple data/tickets.db
    python -m src.seed --reset    # supprime d'abord la base (efface tout)

L'opération est idempotente : les comptes déjà présents sont ignorés et les
tickets ne sont générés que si la base n'en contient aucun. Les tirages sont
reproductibles (graine fixe) ; seules les dates dépendent de l'instant de lancement.
"""

import argparse
import csv
import random
import textwrap
from datetime import datetime, timedelta
from typing import Any

from src import config
from src.database import BaseDeDonnees
from src.referentiel import CLASSES
from src.security import hacher_mot_de_passe

MOT_DE_PASSE_DEMO = "Demo@2026"
NB_ETUDIANTS, NB_TICKETS = 30, 72
GRAINE = 2026

# Délai cible (heures) et capacité journalière de démonstration.
PARAMETRES = {"Scolarité": (72, 8), "Bourse": (96, 6),
              "Technique": (24, 10), "Bibliothèque": (48, 5)}

PRENOMS = ("Amel", "Yassine", "Ines", "Mohamed", "Sarra", "Ahmed", "Nour", "Khalil",
           "Rim", "Walid", "Asma", "Omar", "Mariem", "Aymen", "Salma")
NOMS = ("Ben Salah", "Trabelsi", "Gharbi", "Mejri", "Jlassi", "Hamdi", "Bouazizi",
        "Chaabane", "Dridi", "Karray")
PREFIXE_AGENT = {"Scolarité": "scolarite", "Bourse": "bourse",
                 "Technique": "technique", "Bibliothèque": "bibliotheque"}


def _etudiants() -> list[tuple[str, str]]:
    """30 couples (matricule, nom) distincts : 15 prénoms × 10 noms, pas à pas."""
    return [(f"2026{n:04d}", f"{PRENOMS[n % len(PRENOMS)]} {NOMS[(n * 7) % len(NOMS)]}")
            for n in range(1, NB_ETUDIANTS + 1)]


def _agents() -> list[tuple[str, str, str]]:
    """12 agents : 3 par service, identifiants ``agent.<service><n>``."""
    return [(f"agent.{PREFIXE_AGENT[s]}{i}", f"Agent {s} {i}", s)
            for s in config.SERVICES for i in (1, 2, 3)]


def _creer_comptes(base: BaseDeDonnees) -> None:
    """Insère étudiants et agents ; un compte existant n'est jamais dupliqué."""
    hachage = hacher_mot_de_passe(MOT_DE_PASSE_DEMO)  # un seul calcul pour tous
    maintenant = datetime.now().isoformat(sep=" ", timespec="seconds")
    with base.connexion() as conn:
        services = {l["nom"]: l["id"] for l in conn.execute("SELECT id, nom FROM services")}
        conn.executemany(
            "INSERT OR IGNORE INTO utilisateurs (identifiant, nom_complet, "
            "mot_de_passe_hash, role, date_creation, service_id) VALUES (?, ?, ?, ?, ?, ?)",
            [(i, n, hachage, "etudiant", maintenant, None) for i, n in _etudiants()]
            + [(i, n, hachage, "agent", maintenant, services[s]) for i, n, s in _agents()])


def _textes() -> list[dict[str, str]]:
    """Réclamations réalistes : le jeu de données d'entraînement du classificateur."""
    with open(config.CHEMIN_DATASET, encoding="utf-8", newline="") as fichier:
        return list(csv.DictReader(fichier))


def _dater(base: BaseDeDonnees, reference: str, creation: datetime,
           maj: datetime, resolution: datetime | None) -> None:
    """Antidate un ticket et ses corrections (la base horodate à l'instant présent)."""
    def fmt(d: datetime) -> str:
        return d.isoformat(sep=" ", timespec="seconds")
    with base.connexion() as conn:
        conn.execute(
            "UPDATE tickets SET date_creation = ?, date_maj = ?, date_resolution = ? "
            "WHERE reference = ?",
            (fmt(creation), fmt(maj), fmt(resolution) if resolution else "", reference))
        conn.execute(
            "UPDATE corrections SET date_correction = ? WHERE ticket_id = "
            "(SELECT id FROM tickets WHERE reference = ?)", (fmt(maj), reference))


def peupler(base: BaseDeDonnees, maintenant: datetime | None = None) -> dict[str, int]:
    """Peuple la base de démonstration sans créer de doublon.

    Args:
        base: base initialisée (``initialiser`` a créé l'administrateur).
        maintenant: instant de référence des dates (par défaut, l'heure actuelle).

    Returns:
        Le nombre de tickets créés (0 si la base en contenait déjà).
    """
    maintenant = maintenant or datetime.now()
    _creer_comptes(base)
    if base.lister_tickets(limite=1):
        return {"tickets": 0}
    for service, (delai, capacite) in PARAMETRES.items():
        base.definir_parametres_service(service, delai, capacite)

    rng = random.Random(GRAINE)
    with base.connexion() as conn:
        etudiants = [l["id"] for l in conn.execute(
            "SELECT id FROM utilisateurs WHERE role = 'etudiant' ORDER BY id")]
        agents: dict[str, list[int]] = {}
        for l in conn.execute("SELECT u.id, s.nom FROM utilisateurs u "
                              "JOIN services s ON s.id = u.service_id ORDER BY u.id"):
            agents.setdefault(l["nom"], []).append(l["id"])
        admin = conn.execute(
            "SELECT id FROM utilisateurs WHERE role = 'admin' ORDER BY id").fetchone()["id"]
    textes = rng.sample(_textes(), NB_TICKETS)

    for i, ligne in enumerate(textes):
        service, urgence = ligne["categorie"], ligne["urgence"]
        faible = i % 4 == 3  # un ticket sur quatre est sous le seuil de 60 %
        confiance = rng.uniform(0.35, 0.59) if faible else rng.uniform(0.65, 0.97)
        # Sous le seuil, le modèle se trompe de service une fois sur deux.
        predit = rng.choice([s for s in config.SERVICES if s != service]) \
            if faible and i % 8 == 3 else service
        reference = base.creer_ticket(
            rng.choice(etudiants), rng.choice(CLASSES).code,
            textwrap.shorten(ligne["texte"], 60, placeholder="…"), ligne["texte"],
            predit, urgence, confiance, rng.uniform(0.5, 0.95),
            alerte=f"Confiance faible sur le service ({confiance:.0%})" if faible else "")

        age = timedelta(hours=rng.randint(2, 24 * 25))
        creation, maj, resolution = maintenant - age, maintenant - age, None
        if not (faible and i % 12 == 3):  # sinon : reste dans la file de validation
            if faible:  # l'admin assigne (parfois en corrigeant le service prédit)
                base.modifier_ticket(reference, service=service, valider=True,
                                     agent_id=admin)
            statut = rng.choices(config.STATUTS, weights=(4, 3, 3))[0]
            agent = rng.choice(agents[service])
            if not faible and i % 9 == 0:  # correction d'un agent (service ou urgence)
                if i % 2:
                    base.modifier_ticket(reference, urgence=rng.choice(
                        [u for u in config.URGENCES if u != urgence]), agent_id=agent)
                else:
                    autre = rng.choice([s for s in config.SERVICES if s != service])
                    base.modifier_ticket(reference, service=autre, agent_id=agent)
                    service = autre
                    agent = rng.choice(agents[service])
            if statut != "Nouveau":
                base.modifier_ticket(reference, statut="En cours", agent_id=agent)
            if statut == "Résolu":
                base.modifier_ticket(reference, statut="Résolu", agent_id=agent)
                if i % 6 == 0:  # quelques résolutions aujourd'hui (compteurs du jour)
                    resolution = maintenant - timedelta(minutes=rng.randint(1, 30))
                    creation = resolution - timedelta(hours=rng.randint(5, 40))
                else:
                    resolution = min(maintenant, creation + timedelta(
                        hours=rng.randint(4, 60)))
                maj = resolution
            elif statut == "En cours":
                maj = min(maintenant, creation + timedelta(hours=rng.randint(1, 12)))
        _dater(base, reference, creation, maj, resolution)
    return {"tickets": len(textes)}


def main() -> None:
    """Initialise la base (administrateur compris) puis la peuple."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reset", action="store_true",
                        help="supprime la base existante avant de la recréer")
    arguments = parser.parse_args()
    if arguments.reset:
        config.CHEMIN_BASE.unlink(missing_ok=True)
    base = BaseDeDonnees()
    base.initialiser()
    resultat: dict[str, Any] = peupler(base)
    print(f"Base : {config.CHEMIN_BASE} — {resultat['tickets']} ticket(s) créé(s).")
    print(f"Comptes : admin / {config.ADMIN_MOT_DE_PASSE_DEFAUT} ; étudiants et agents / "
          f"{MOT_DE_PASSE_DEMO} (ex. 20260001, agent.bourse1).")


if __name__ == "__main__":
    main()
