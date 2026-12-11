"""Couche de persistance SQLite.

Tables : ``services``, ``classes``, ``utilisateurs`` (étudiants et personnel),
``tickets`` et ``corrections`` (journal des corrections d'un agent). Les requêtes
sont paramétrées et les clés étrangères sont activées sur chaque connexion.
"""

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from functools import cache
from pathlib import Path
from typing import Any

from src import config
from src.referentiel import CLASSES
from src.security import hacher_mot_de_passe, verifier_mot_de_passe

ROLES_PERSONNEL: tuple[str, ...] = ("admin", "agent")
ROLE_ETUDIANT = "etudiant"
TOUS_LES_ROLES: tuple[str, ...] = (*ROLES_PERSONNEL, ROLE_ETUDIANT)

# Colonnes ajoutées après la première version du schéma : elles sont créées
# automatiquement sur une base existante (voir ``_migrer``).
NOUVELLES_COLONNES_TICKETS: dict[str, str] = {
    "alerte": "TEXT NOT NULL DEFAULT ''",
    "similaire_a": "TEXT NOT NULL DEFAULT ''",
    "score_similarite": "REAL NOT NULL DEFAULT 0",
    # 1 = orientation confirmée (confiance suffisante ou assignée par l'admin).
    # Les tickets d'une ancienne base restent donc visibles des services.
    "route_valide": "INTEGER NOT NULL DEFAULT 1",
    "date_resolution": "TEXT NOT NULL DEFAULT ''",
}
NOUVELLES_COLONNES_SERVICES: dict[str, str] = {
    "delai_heures": f"INTEGER NOT NULL DEFAULT {config.DELAI_DEFAUT_HEURES}",
    "capacite_jour": f"INTEGER NOT NULL DEFAULT {config.CAPACITE_DEFAUT}",
}
NOUVELLES_COLONNES_UTILISATEURS: dict[str, str] = {
    "service_id": "INTEGER REFERENCES services(id)",  # service d'un agent
}
NOUVELLES_COLONNES: dict[str, dict[str, str]] = {
    "tickets": NOUVELLES_COLONNES_TICKETS,
    "services": NOUVELLES_COLONNES_SERVICES,
    "utilisateurs": NOUVELLES_COLONNES_UTILISATEURS,
}
DELAI_MAX_HEURES, CAPACITE_MAX = 24 * 60, 1000


def _liste_sql(valeurs: tuple[str, ...]) -> str:
    """Formate des constantes internes pour une contrainte CHECK."""
    return ", ".join(f"'{valeur}'" for valeur in valeurs)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS services (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    nom  TEXT NOT NULL UNIQUE,
    delai_heures  INTEGER NOT NULL DEFAULT {config.DELAI_DEFAUT_HEURES},
    capacite_jour INTEGER NOT NULL DEFAULT {config.CAPACITE_DEFAUT}
);

CREATE TABLE IF NOT EXISTS classes (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    code      TEXT NOT NULL UNIQUE,
    libelle   TEXT NOT NULL,
    annee     INTEGER NOT NULL,
    formation TEXT NOT NULL,
    cycle     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS utilisateurs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    identifiant       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    nom_complet       TEXT NOT NULL,
    mot_de_passe_hash TEXT NOT NULL,
    role              TEXT NOT NULL CHECK (role IN ('admin', 'agent', 'etudiant')),
    date_creation     TEXT NOT NULL,
    service_id        INTEGER REFERENCES services(id)
);

CREATE TABLE IF NOT EXISTS tickets (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    reference         TEXT NOT NULL UNIQUE,
    etudiant_id       INTEGER NOT NULL REFERENCES utilisateurs(id),
    classe_id         INTEGER NOT NULL REFERENCES classes(id),
    objet             TEXT NOT NULL,
    description       TEXT NOT NULL,
    service_id        INTEGER NOT NULL REFERENCES services(id),
    urgence           TEXT NOT NULL CHECK (urgence IN ({_liste_sql(config.URGENCES)})),
    confiance_service REAL NOT NULL CHECK (confiance_service BETWEEN 0 AND 1),
    confiance_urgence REAL NOT NULL CHECK (confiance_urgence BETWEEN 0 AND 1),
    service_predit_id INTEGER NOT NULL REFERENCES services(id),
    urgence_predite   TEXT NOT NULL CHECK (urgence_predite IN ({_liste_sql(config.URGENCES)})),
    statut            TEXT NOT NULL DEFAULT 'Nouveau'
                      CHECK (statut IN ({_liste_sql(config.STATUTS)})),
    traite_par        INTEGER REFERENCES utilisateurs(id),
    date_creation     TEXT NOT NULL,
    date_maj          TEXT NOT NULL,
    alerte            TEXT NOT NULL DEFAULT '',
    similaire_a       TEXT NOT NULL DEFAULT '',
    score_similarite  REAL NOT NULL DEFAULT 0,
    route_valide      INTEGER NOT NULL DEFAULT 1,
    date_resolution   TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS corrections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id       INTEGER NOT NULL REFERENCES tickets(id),
    agent_id        INTEGER REFERENCES utilisateurs(id),
    champ           TEXT NOT NULL CHECK (champ IN ('service', 'urgence')),
    ancienne_valeur TEXT NOT NULL,
    nouvelle_valeur TEXT NOT NULL,
    date_correction TEXT NOT NULL
);
"""

SELECTION_TICKETS = """
SELECT t.reference, e.identifiant AS identifiant_etudiant,
       e.nom_complet AS nom_etudiant,
       c.cycle, c.formation, c.code AS classe,
       t.objet, t.description,
       s.nom AS service, t.urgence, t.statut,
       t.confiance_service, t.confiance_urgence,
       p.nom AS service_predit, t.urgence_predite,
       a.identifiant AS traite_par, t.date_creation, t.date_maj,
       t.alerte, t.similaire_a, t.score_similarite,
       t.route_valide, t.date_resolution, s.delai_heures
FROM tickets t
JOIN utilisateurs e ON e.id = t.etudiant_id
JOIN classes c ON c.id = t.classe_id
JOIN services s ON s.id = t.service_id
JOIN services p ON p.id = t.service_predit_id
LEFT JOIN utilisateurs a ON a.id = t.traite_par
"""


def _maintenant() -> str:
    """Retourne l'horodatage local au format ISO."""
    return datetime.now().isoformat(sep=" ", timespec="seconds")


@cache
def _hachage_factice() -> str:
    """Hachage utilisé pour garder un temps de réponse constant (identifiant inconnu)."""
    return hacher_mot_de_passe("mot de passe factice")


class BaseDeDonnees:
    """Point d'accès unique à la base relationnelle de l'application."""

    def __init__(self, chemin: Path | str = config.CHEMIN_BASE) -> None:
        """Mémorise le chemin du fichier SQLite."""
        self.chemin = Path(chemin)

    @contextmanager
    def connexion(self) -> Iterator[sqlite3.Connection]:
        """Ouvre une transaction : commit si succès, rollback sinon.

        La connexion est toujours fermée, ce qui évite les fichiers verrouillés
        sous Windows.
        """
        conn = sqlite3.connect(self.chemin, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _sauvegarder_ancienne_base(self) -> Path | None:
        """Met de côté une base issue de la version 1 (sans comptes étudiants).

        Returns:
            Le chemin de la sauvegarde, ou ``None`` si rien n'a été déplacé.
        """
        if not self.chemin.exists():
            return None
        conn = sqlite3.connect(self.chemin)
        try:
            colonnes = {ligne[1] for ligne in conn.execute("PRAGMA table_info(tickets)")}
        finally:
            conn.close()
        if not colonnes or "etudiant_id" in colonnes:
            return None
        sauvegarde = self.chemin.with_name(f"{self.chemin.stem}.v1-sauvegarde.db")
        compteur = 1
        while sauvegarde.exists():
            compteur += 1
            sauvegarde = self.chemin.with_name(
                f"{self.chemin.stem}.v1-sauvegarde{compteur}.db")
        self.chemin.rename(sauvegarde)
        return sauvegarde

    def initialiser(
        self,
        admin_identifiant: str = config.ADMIN_IDENTIFIANT_DEFAUT,
        admin_mot_de_passe: str = config.ADMIN_MOT_DE_PASSE_DEFAUT,
    ) -> None:
        """Crée le schéma, les services, les classes et le premier administrateur.

        L'opération est idempotente : un compte existant n'est jamais écrasé.
        Une ancienne base de la version 1 est conservée sous un autre nom.
        """
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        self._sauvegarder_ancienne_base()
        with self.connexion() as conn:
            conn.executescript(SCHEMA)
            self._migrer(conn)
            conn.executemany(
                "INSERT OR IGNORE INTO services (nom) VALUES (?)",
                [(nom,) for nom in config.SERVICES],
            )
            conn.executemany(
                "INSERT OR IGNORE INTO classes (code, libelle, annee, formation, cycle) "
                "VALUES (?, ?, ?, ?, ?)",
                [tuple(classe) for classe in CLASSES],
            )
            existe = conn.execute(
                "SELECT 1 FROM utilisateurs WHERE role IN ('admin', 'agent') LIMIT 1"
            ).fetchone()
            if existe is None:
                conn.execute(
                    "INSERT INTO utilisateurs "
                    "(identifiant, nom_complet, mot_de_passe_hash, role, date_creation) "
                    "VALUES (?, 'Administrateur', ?, 'admin', ?)",
                    (admin_identifiant, hacher_mot_de_passe(admin_mot_de_passe),
                     _maintenant()),
                )

    @staticmethod
    def _migrer(conn: sqlite3.Connection) -> None:
        """Ajoute à une base existante les colonnes apparues dans les versions suivantes."""
        for table, colonnes in NOUVELLES_COLONNES.items():  # noms internes
            presentes = {ligne["name"] for ligne in conn.execute(f"PRAGMA table_info({table})")}
            for nom, definition in colonnes.items():
                if nom not in presentes:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {nom} {definition}")
        conn.execute("UPDATE tickets SET date_resolution = date_maj "
                     "WHERE statut = 'Résolu' AND date_resolution = ''")

    # ------------------------------------------------------------ Comptes
    def creer_etudiant(self, identifiant: str, nom_complet: str, mot_de_passe: str) -> int:
        """Crée un compte étudiant.

        Returns:
            L'identifiant numérique du nouveau compte.

        Raises:
            ValueError: identifiant déjà utilisé ou mot de passe vide.
        """
        hachage = hacher_mot_de_passe(mot_de_passe)
        try:
            with self.connexion() as conn:
                curseur = conn.execute(
                    "INSERT INTO utilisateurs "
                    "(identifiant, nom_complet, mot_de_passe_hash, role, date_creation) "
                    "VALUES (?, ?, ?, 'etudiant', ?)",
                    (identifiant.strip(), nom_complet.strip(), hachage, _maintenant()),
                )
                return int(curseur.lastrowid)
        except sqlite3.IntegrityError as erreur:
            raise ValueError("Ce matricule ou cet e-mail possède déjà un compte.") from erreur

    def creer_agent(
        self, identifiant: str, nom_complet: str, mot_de_passe: str, service: str
    ) -> int:
        """Crée un agent rattaché à un service (les comptes du personnel ne passent
        pas par l'interface).

        Raises:
            ValueError: service inconnu, identifiant déjà utilisé ou mot de passe vide.
        """
        hachage = hacher_mot_de_passe(mot_de_passe)
        try:
            with self.connexion() as conn:
                curseur = conn.execute(
                    "INSERT INTO utilisateurs (identifiant, nom_complet, mot_de_passe_hash, "
                    "role, date_creation, service_id) VALUES (?, ?, ?, 'agent', ?, ?)",
                    (identifiant.strip(), nom_complet.strip(), hachage, _maintenant(),
                     self._id_service(conn, service)),
                )
                return int(curseur.lastrowid)
        except sqlite3.IntegrityError as erreur:
            raise ValueError("Cet identifiant possède déjà un compte.") from erreur

    def authentifier(
        self,
        identifiant: str,
        mot_de_passe: str,
        roles: tuple[str, ...] = ROLES_PERSONNEL,
    ) -> dict[str, Any] | None:
        """Retourne l'utilisateur (sans son hachage) ou ``None`` si refusé.

        Args:
            identifiant: identifiant saisi (insensible à la casse).
            mot_de_passe: mot de passe en clair.
            roles: rôles autorisés à se connecter ; un étudiant ne peut donc pas
                entrer dans l'espace du personnel, et inversement.
        """
        with self.connexion() as conn:
            ligne = conn.execute(
                "SELECT u.*, s.nom AS service FROM utilisateurs u "
                "LEFT JOIN services s ON s.id = u.service_id WHERE u.identifiant = ?",
                (identifiant.strip(),),
            ).fetchone()
        hachage = ligne["mot_de_passe_hash"] if ligne else _hachage_factice()
        valide = verifier_mot_de_passe(mot_de_passe, hachage)
        if ligne is None or not valide or ligne["role"] not in roles:
            return None
        return {
            "id": ligne["id"],
            "identifiant": ligne["identifiant"],
            "nom_complet": ligne["nom_complet"],
            "role": ligne["role"],
            "service": ligne["service"],  # None sauf pour un agent de service
        }

    def obtenir_utilisateur(self, utilisateur_id: int) -> dict[str, Any] | None:
        """Retourne les informations publiques d'un compte (sans le hachage)."""
        with self.connexion() as conn:
            ligne = conn.execute(
                "SELECT id, identifiant, nom_complet, role, date_creation "
                "FROM utilisateurs WHERE id = ?", (utilisateur_id,)).fetchone()
        return dict(ligne) if ligne else None

    def changer_mot_de_passe(
        self, utilisateur_id: int, ancien: str, nouveau: str
    ) -> bool:
        """Change le mot de passe après vérification de l'ancien.

        Returns:
            ``True`` si le changement est effectué, ``False`` si l'ancien mot de
            passe est incorrect ou si le compte n'existe pas.

        Raises:
            ValueError: si le nouveau mot de passe est vide.
        """
        nouveau_hachage = hacher_mot_de_passe(nouveau)
        with self.connexion() as conn:
            ligne = conn.execute(
                "SELECT mot_de_passe_hash FROM utilisateurs WHERE id = ?",
                (utilisateur_id,)).fetchone()
            if ligne is None or not verifier_mot_de_passe(
                    ancien, ligne["mot_de_passe_hash"]):
                return False
            conn.execute("UPDATE utilisateurs SET mot_de_passe_hash = ? WHERE id = ?",
                         (nouveau_hachage, utilisateur_id))
        return True

    # ------------------------------------------------------------ Tickets
    def creer_ticket(
        self,
        etudiant_id: int,
        classe: str,
        objet: str,
        description: str,
        service: str,
        urgence: str,
        confiance_service: float,
        confiance_urgence: float,
        alerte: str = "",
        similaire_a: str = "",
        score_similarite: float = 0.0,
    ) -> str:
        """Enregistre un ticket au statut ``Nouveau``.

        Sous ``config.SEUIL_CONFIANCE`` de confiance sur le service, le ticket
        n'est pas routé (``route_valide`` = 0) : il attend l'assignation de l'admin.

        La référence est dérivée de la clé primaire, dans la même transaction,
        ce qui garantit son unicité même avec des soumissions simultanées.
        ``alerte`` contient les motifs de « vérification recommandée » (vide si
        aucun) ; ``similaire_a`` et ``score_similarite`` désignent le ticket récent
        le plus proche, s'il dépasse le seuil de similarité.

        Returns:
            La référence générée, par exemple ``TCK-0001``.

        Raises:
            ValueError: service, urgence ou classe inconnu.
        """
        self._verifier(urgence, config.URGENCES, "Urgence")
        maintenant = _maintenant()
        with self.connexion() as conn:
            service_id = self._id_service(conn, service)
            ligne = conn.execute(
                "SELECT id FROM classes WHERE code = ?", (classe,)).fetchone()
            if ligne is None:
                raise ValueError(f"Classe invalide : {classe!r}")
            curseur = conn.execute(
                """INSERT INTO tickets (
                       reference, etudiant_id, classe_id, objet, description,
                       service_id, urgence, confiance_service, confiance_urgence,
                       service_predit_id, urgence_predite, date_creation, date_maj,
                       alerte, similaire_a, score_similarite, route_valide)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    uuid.uuid4().hex,  # référence provisoire
                    etudiant_id, ligne["id"], objet.strip(), description.strip(),
                    service_id, urgence, confiance_service, confiance_urgence,
                    service_id, urgence, maintenant, maintenant,
                    alerte, similaire_a, score_similarite,
                    int(confiance_service >= config.SEUIL_CONFIANCE),
                ),
            )
            reference = f"TCK-{curseur.lastrowid:04d}"
            conn.execute(
                "UPDATE tickets SET reference = ? WHERE id = ?",
                (reference, curseur.lastrowid),
            )
        return reference

    def rechercher_ticket(
        self, reference: str, etudiant_id: int | None = None
    ) -> dict[str, Any] | None:
        """Recherche un ticket par référence (insensible à la casse).

        Si ``etudiant_id`` est fourni, seuls les tickets de cet étudiant sont visibles.
        """
        requete = SELECTION_TICKETS + " WHERE t.reference = ?"
        parametres: list[Any] = [reference.strip().upper()]
        if etudiant_id is not None:
            requete += " AND t.etudiant_id = ?"
            parametres.append(etudiant_id)
        with self.connexion() as conn:
            ligne = conn.execute(requete, parametres).fetchone()
        return dict(ligne) if ligne else None

    def lister_tickets(
        self,
        service: str | None = None,
        urgence: str | None = None,
        statut: str | None = None,
        etudiant_id: int | None = None,
        formation: str | None = None,
        limite: int | None = None,
        route_valide: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Liste les tickets, du plus récent au plus ancien, avec filtres optionnels.

        ``limite`` ne garde que les ``limite`` tickets les plus récents.
        ``route_valide=False`` donne la file de validation de l'admin, ``True`` les
        tickets visibles des services.
        """
        conditions: list[str] = []
        parametres: list[Any] = []
        for colonne, valeur in (
            ("s.nom", service), ("t.urgence", urgence), ("t.statut", statut),
            ("t.etudiant_id", etudiant_id), ("c.formation", formation),
            ("t.route_valide", None if route_valide is None else int(route_valide)),
        ):
            if valeur is not None:
                conditions.append(f"{colonne} = ?")  # noms de colonnes internes
                parametres.append(valeur)
        requete = SELECTION_TICKETS
        if conditions:
            requete += " WHERE " + " AND ".join(conditions)
        requete += " ORDER BY t.id DESC"
        if limite is not None:
            requete += " LIMIT ?"
            parametres.append(limite)
        with self.connexion() as conn:
            lignes = conn.execute(requete, parametres).fetchall()
        return [dict(ligne) for ligne in lignes]

    def modifier_ticket(
        self,
        reference: str,
        *,
        statut: str | None = None,
        service: str | None = None,
        urgence: str | None = None,
        agent_id: int | None = None,
        valider: bool = False,
    ) -> bool:
        """Met à jour le statut et/ou corrige la classification.

        ``valider=True`` confirme l'orientation (assignation par l'admin) : le
        ticket devient visible du service. ``date_resolution`` est posée au passage
        à « Résolu » et effacée à la réouverture.

        La prédiction initiale du modèle reste conservée pour pouvoir mesurer
        ses erreurs. Chaque changement réel de service ou d'urgence est aussi
        inscrit dans le journal ``corrections`` (ancienne et nouvelle valeur).

        Returns:
            ``True`` si le ticket existe et a été modifié, sinon ``False``.

        Raises:
            ValueError: valeur inconnue ou aucune modification demandée.
        """
        if statut is None and service is None and urgence is None and not valider:
            raise ValueError("Aucune modification demandée.")
        if statut is not None:
            self._verifier(statut, config.STATUTS, "Statut")
        if urgence is not None:
            self._verifier(urgence, config.URGENCES, "Urgence")
        reference = reference.strip().upper()
        maintenant = _maintenant()
        with self.connexion() as conn:
            service_id = None if service is None else self._id_service(conn, service)
            avant = conn.execute(
                "SELECT t.id, s.nom AS service, t.urgence, t.statut, t.date_resolution "
                "FROM tickets t "
                "JOIN services s ON s.id = t.service_id WHERE t.reference = ?",
                (reference,)).fetchone()
            resolution = None  # None = inchangée
            if statut is not None and avant is not None:
                if statut != "Résolu":
                    resolution = ""
                elif avant["statut"] != "Résolu":
                    resolution = maintenant
            curseur = conn.execute(
                """UPDATE tickets SET
                       statut = COALESCE(?, statut),
                       service_id = COALESCE(?, service_id),
                       urgence = COALESCE(?, urgence),
                       traite_par = COALESCE(?, traite_par),
                       date_resolution = COALESCE(?, date_resolution),
                       route_valide = CASE WHEN ? THEN 1 ELSE route_valide END,
                       date_maj = ?
                   WHERE reference = ?""",
                (statut, service_id, urgence, agent_id, resolution, int(valider),
                 maintenant, reference),
            )
            if avant is not None:
                for champ, ancienne, nouvelle in (
                    ("service", avant["service"], service),
                    ("urgence", avant["urgence"], urgence),
                ):
                    if nouvelle is not None and nouvelle != ancienne:
                        conn.execute(
                            "INSERT INTO corrections (ticket_id, agent_id, champ, "
                            "ancienne_valeur, nouvelle_valeur, date_correction) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (avant["id"], agent_id, champ, ancienne, nouvelle, maintenant))
            return curseur.rowcount == 1

    def lister_corrections(self, reference: str | None = None) -> list[dict[str, Any]]:
        """Retourne le journal des corrections, de la plus récente à la plus ancienne.

        Args:
            reference: si fourni, limite le journal à ce ticket.
        """
        requete = (
            "SELECT t.reference, k.champ, k.ancienne_valeur, k.nouvelle_valeur, "
            "a.identifiant AS agent, k.date_correction "
            "FROM corrections k JOIN tickets t ON t.id = k.ticket_id "
            "LEFT JOIN utilisateurs a ON a.id = k.agent_id")
        parametres: list[Any] = []
        if reference is not None:
            requete += " WHERE t.reference = ?"
            parametres.append(reference.strip().upper())
        with self.connexion() as conn:
            lignes = conn.execute(requete + " ORDER BY k.id DESC", parametres).fetchall()
        return [dict(ligne) for ligne in lignes]

    # ------------------------------------------- Délais et capacités par service
    def lister_parametres_services(self) -> dict[str, dict[str, int]]:
        """Délai cible (heures) et capacité journalière de chaque service."""
        with self.connexion() as conn:
            lignes = conn.execute(
                "SELECT nom, delai_heures, capacite_jour FROM services ORDER BY id"
            ).fetchall()
        return {l["nom"]: {"delai_heures": l["delai_heures"],
                           "capacite_jour": l["capacite_jour"]} for l in lignes}

    def definir_parametres_service(
        self, service: str, delai_heures: int, capacite_jour: int
    ) -> None:
        """Règle le délai cible et la capacité journalière d'un service.

        Raises:
            ValueError: service inconnu ou valeur hors limites.
        """
        if not 1 <= delai_heures <= DELAI_MAX_HEURES:
            raise ValueError(f"Le délai doit être compris entre 1 et {DELAI_MAX_HEURES} h.")
        if not 1 <= capacite_jour <= CAPACITE_MAX:
            raise ValueError(f"La capacité doit être comprise entre 1 et {CAPACITE_MAX}.")
        with self.connexion() as conn:
            self._id_service(conn, service)
            conn.execute("UPDATE services SET delai_heures = ?, capacite_jour = ? "
                         "WHERE nom = ?", (delai_heures, capacite_jour, service))

    def resolus_du_jour(self, service: str, jour: date | None = None) -> int:
        """Nombre de tickets du service passés à « Résolu » le jour donné (aujourd'hui)."""
        with self.connexion() as conn:
            ligne = conn.execute(
                "SELECT COUNT(*) FROM tickets t JOIN services s ON s.id = t.service_id "
                "WHERE s.nom = ? AND t.statut = 'Résolu' "
                "AND substr(t.date_resolution, 1, 10) = ?",
                (service, (jour or date.today()).isoformat())).fetchone()
        return int(ligne[0])

    @staticmethod
    def _verifier(valeur: str, autorisees: tuple[str, ...], libelle: str) -> None:
        """Lève ``ValueError`` si la valeur n'est pas autorisée."""
        if valeur not in autorisees:
            raise ValueError(f"{libelle} invalide : {valeur!r}")

    @staticmethod
    def _id_service(conn: sqlite3.Connection, nom: str) -> int:
        """Traduit un nom de service en clé primaire."""
        ligne = conn.execute("SELECT id FROM services WHERE nom = ?", (nom,)).fetchone()
        if ligne is None:
            raise ValueError(f"Service invalide : {nom!r}")
        return ligne["id"]
