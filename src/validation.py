"""Validation des saisies (réclamation et création de compte)."""

import re

MIN_OBJET, MAX_OBJET = 5, 120
MIN_DESCRIPTION, MAX_DESCRIPTION = 20, 2000
MIN_NOM, MAX_NOM = 3, 80
MIN_MOT_DE_PASSE = 8

_EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")
# Matricule : 5 à 20 lettres, chiffres ou tirets, avec au moins 4 chiffres.
_MATRICULE = re.compile(r"^(?=(?:[^0-9]*[0-9]){4})[A-Za-z0-9-]{5,20}$")


def identifiant_valide(identifiant: str) -> bool:
    """Indique si la chaîne est un e-mail ou un matricule plausible."""
    identifiant = identifiant.strip()
    return bool(_EMAIL.match(identifiant) or _MATRICULE.match(identifiant))


def valider_reclamation(objet: str, description: str, classe: str | None) -> list[str]:
    """Contrôle le contenu d'une réclamation.

    Args:
        objet: objet de la réclamation.
        description: description détaillée.
        classe: code de la classe choisie, ou ``None`` si rien n'est choisi.

    Returns:
        Liste des messages d'erreur ; elle est vide si la saisie est valide.
    """
    erreurs: list[str] = []
    objet, description = objet.strip(), description.strip()
    if not classe:
        erreurs.append("Choisissez votre cycle, votre filière puis votre classe.")
    if not MIN_OBJET <= len(objet) <= MAX_OBJET:
        erreurs.append(
            f"L'objet doit contenir entre {MIN_OBJET} et {MAX_OBJET} caractères."
        )
    if not MIN_DESCRIPTION <= len(description) <= MAX_DESCRIPTION:
        erreurs.append(
            "La description doit contenir entre "
            f"{MIN_DESCRIPTION} et {MAX_DESCRIPTION} caractères."
        )
    return erreurs


def valider_inscription(
    identifiant: str, nom: str, mot_de_passe: str, confirmation: str
) -> list[str]:
    """Contrôle les champs de création d'un compte étudiant.

    Returns:
        Liste des messages d'erreur ; elle est vide si la saisie est valide.
    """
    erreurs: list[str] = []
    if not identifiant_valide(identifiant):
        erreurs.append("Saisissez un e-mail ou un matricule valide.")
    if not MIN_NOM <= len(nom.strip()) <= MAX_NOM:
        erreurs.append(f"Le nom doit contenir entre {MIN_NOM} et {MAX_NOM} caractères.")
    if len(mot_de_passe) < MIN_MOT_DE_PASSE:
        erreurs.append(
            f"Le mot de passe doit contenir au moins {MIN_MOT_DE_PASSE} caractères."
        )
    elif mot_de_passe != confirmation:
        erreurs.append("Les deux mots de passe ne correspondent pas.")
    return erreurs


def valider_nouveau_mot_de_passe(ancien: str, nouveau: str, confirmation: str) -> list[str]:
    """Contrôle un changement de mot de passe.

    Returns:
        Liste des messages d'erreur ; elle est vide si la saisie est valide.
    """
    if not ancien:
        return ["Saisissez votre mot de passe actuel."]
    if len(nouveau) < MIN_MOT_DE_PASSE:
        return [f"Le nouveau mot de passe doit contenir au moins {MIN_MOT_DE_PASSE} caractères."]
    if nouveau == ancien:
        return ["Le nouveau mot de passe doit être différent de l'ancien."]
    if nouveau != confirmation:
        return ["Les deux mots de passe ne correspondent pas."]
    return []
