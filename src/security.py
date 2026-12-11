"""Hachage et vérification des mots de passe (PBKDF2-HMAC-SHA256)."""

import hashlib
import hmac
import secrets

ALGORITHME = "pbkdf2_sha256"
ITERATIONS = 600_000


def hacher_mot_de_passe(mot_de_passe: str) -> str:
    """Hache un mot de passe avec un sel aléatoire.

    Args:
        mot_de_passe: mot de passe en clair, non vide.

    Returns:
        Chaîne au format ``algorithme$iterations$sel$empreinte``.

    Raises:
        ValueError: si le mot de passe est vide.
    """
    if not mot_de_passe:
        raise ValueError("Le mot de passe ne peut pas être vide.")
    sel = secrets.token_hex(16)
    empreinte = _deriver(mot_de_passe, sel, ITERATIONS)
    return f"{ALGORITHME}${ITERATIONS}${sel}${empreinte}"


def verifier_mot_de_passe(mot_de_passe: str, hachage: str) -> bool:
    """Indique si un mot de passe correspond au hachage stocké."""
    try:
        algorithme, iterations, sel, empreinte = hachage.split("$")
        if algorithme != ALGORITHME:
            return False
        calcul = _deriver(mot_de_passe, sel, int(iterations))
    except ValueError:
        return False
    # Comparaison en temps constant pour éviter les attaques temporelles.
    return hmac.compare_digest(calcul, empreinte)


def _deriver(mot_de_passe: str, sel: str, iterations: int) -> str:
    """Calcule l'empreinte hexadécimale PBKDF2."""
    return hashlib.pbkdf2_hmac(
        "sha256", mot_de_passe.encode("utf-8"), bytes.fromhex(sel), iterations
    ).hex()
