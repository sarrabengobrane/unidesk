# UniDesk — système de tri automatique de réclamations étudiantes

Mini-projet de Génie Logiciel. Une application Streamlit reçoit les réclamations
d'étudiants connectés, prédit le **service** (Scolarité, Bourse, Technique,
Bibliothèque) et l'**urgence** (Faible, Moyenne, Haute), puis permet aux agents
de les traiter.

## Fonctionnalités

- **Site complet** : page d'accueil, aide (FAQ, à propos, contact), fond animé en
  CSS pur (désactivé si le navigateur demande de réduire les animations).
- **Page de connexion unique** : un identifiant et un mot de passe ouvrent
  automatiquement l'espace étudiant ou l'espace administrateur selon le rôle du
  compte. La même page propose la **création de compte, réservée aux étudiants**
  (les comptes du personnel ne se créent pas depuis l'interface). Chaque étudiant
  ne voit que ses propres tickets.
- **Sélection en cascade** : cycle (Ingénierie, Licence, Mastère), puis filière,
  puis classe. Chaque étape n'apparaît qu'après la précédente.
- **Aperçu en direct** de la classification (service, urgence, confiance) avant l'envoi.
- **Suivi** : recherche par référence, liste de ses tickets, détail avec chronologie
  (Reçue, En traitement, Résolue).
- **Mon profil** : informations du compte et changement de mot de passe.
- **Assistant conversationnel (étudiant)** : « UniDesk Bot », 100 % local (sans API
  externe), construit avec `st.chat_message` et `st.chat_input`. L'étudiant choisit sa
  classe puis décrit sa réclamation dans le chat ; le bot l'enregistre, indique le
  service et le délai cible (ou l'attente de validation) et affiche le suivi des tickets
  (bouton « Suivre mes tickets » ou mots-clés courts : « mes tickets », « suivi »,
  « statut »). L'historique est vidé à la déconnexion.
- **Confiance masquée côté étudiant** : aucun score n'est affiché. Sous 60 % de
  confiance sur le service, le ticket indique « En attente de vérification par
  l'admin » à la place du service, jusqu'à son assignation.
- **File de validation (admin)** : les tickets sous 60 % restent invisibles des
  services ; l'admin les assigne au bon service (onglet « À valider »).
- **Espace service (agents)** : une seule vue Kanban (À traiter, En cours, Résolu)
  paramétrée par le service de l'agent connecté ; l'admin utilise la même vue sans
  filtre de service.
- **Délais et capacités** : délai cible et capacité journalière par service
  (onglet « Délais et capacités »). Échéance = création + délai ; indicateur « En
  retard » sur les tickets non résolus ; compteur « résolus aujourd'hui / capacité ».
  Pas de jours fériés, la capacité est informative (elle ne bloque rien).
- **Espace administrateur** : tableau filtrable (service, urgence, statut, filière,
  recherche texte), **vue Kanban** (boutons pour déplacer un ticket entre les
  statuts), traitement et correction des tickets, export CSV.
- **IA + règles métier (hybride)** : sous 60 % de confiance, ou si le texte contient
  un indice d'urgence (« examen », « demain », « bloqué »...) que le modèle n'a pas
  pris en compte, le ticket reçoit une alerte **Vérification recommandée** (badge
  dans le Kanban, colonne et filtre « À vérifier uniquement » dans la liste, détail
  des motifs dans « Traiter un ticket »).
- **Réclamations similaires** : chaque nouveau ticket est comparé aux 200 plus
  récents (TF-IDF + similarité cosinus). Si le score dépasse 0,30, l'agent voit
  « Réclamation similaire détectée (ex. TCK-0001) ». L'étudiant n'est informé du
  numéro que s'il s'agit de l'un de ses propres tickets.
- **Journal des corrections** : tout changement de service ou d'urgence par un
  agent est enregistré (ancienne valeur, nouvelle valeur, agent, date) ; onglet
  dédié et historique par ticket.
- **Tableau de bord dynamique** : filtres par période, service, urgence et filière ;
  graphiques Plotly interactifs (survol, zoom, clic sur la légende) ; actualisation
  automatique optionnelle toutes les 10 secondes.

## Architecture

```
tickets-etudiants/
├── app.py                  # Pages et navigation (Streamlit)
├── ui.py                   # Composants visuels (bandeau, pastilles, chronologie)
├── assets/style.css        # Thème : fond animé, cartes, boutons
├── src/
│   ├── config.py           # Constantes et chemins
│   ├── database.py         # Persistance SQLite et authentification
│   ├── referentiel.py      # Cycles, filières et classes
│   ├── security.py         # Hachage PBKDF2 des mots de passe
│   ├── validation.py       # Règles de saisie
│   ├── nlp_classifier.py   # Pipeline NLP
│   ├── regles_metier.py    # Seuil de confiance et règles d'urgence (hybride)
│   ├── delais.py           # Échéance et retard d'un ticket
│   ├── seed.py             # Jeu de données de démonstration
│   └── similarite.py       # Détection de réclamations similaires
├── data/tickets_dataset.csv
├── models/                 # Modèle généré (non versionné)
├── tests/test_app.py
├── .streamlit/config.toml
├── pytest.ini
├── requirements.txt
└── README.md
```

L'interface (`app.py`, `ui.py`) dépend de la couche métier ; `src/` ne dépend pas de Streamlit.

### Modèle de données

- `services (id, nom, delai_heures, capacite_jour)`
- `classes (id, code, libelle, annee, formation, cycle)`
- `utilisateurs (id, identifiant, nom_complet, mot_de_passe_hash, role, date_creation,
  service_id)` (`service_id` : service d'un agent, vide sinon)
  avec `role` = `admin`, `agent` ou `etudiant`
- `tickets (id, reference, etudiant_id, classe_id, objet, description, service_id,
  urgence, confiance_service, confiance_urgence, service_predit_id,
  urgence_predite, statut, traite_par, date_creation, date_maj, alerte,
  similaire_a, score_similarite, route_valide, date_resolution)`
  (`route_valide` = 0 tant qu'un ticket sous 60 % n'est pas assigné par l'admin)
- `corrections (id, ticket_id, agent_id, champ, ancienne_valeur, nouvelle_valeur,
  date_correction)` avec `champ` = `service` ou `urgence`

`etudiant_id`, `classe_id`, `service_id`, `service_predit_id` et `traite_par` sont
des clés étrangères. La prédiction initiale est conservée quand un agent corrige
un ticket. `traite_par` désigne le dernier agent ayant enregistré une modification.
Le référentiel des 29 classes est dans `src/referentiel.py` et alimente la table
`classes` au démarrage.

**Mise à jour depuis la version précédente** : les colonnes `alerte`, `similaire_a`
et `score_similarite` sont ajoutées automatiquement à une base existante, sans perte
de tickets. `urgence_predite` contient la sortie du système complet (modèle + règles).

**Mise à jour depuis la version 1** : une ancienne base `data/tickets.db` (sans
comptes étudiants) est automatiquement renommée en `tickets.v1-sauvegarde.db`,
puis une base neuve est créée. Les anciens tickets ne sont pas migrés.

## Données de démonstration

```powershell
python -m src.seed            # 30 étudiants, 1 admin, 12 agents, 72 tickets
python -m src.seed --reset    # repart d'une base vide (efface tout)
```

Idempotent : aucun compte dupliqué, tickets générés seulement si la base n'en
contient pas. Mots de passe : `admin` / `Admin@2026` ; étudiants (`20260001` à
`20260030`) et agents (`agent.scolarite1`, `agent.bourse2`, `agent.technique3`,
`agent.bibliotheque1`...) / `Demo@2026`. Sur un hébergement éphémère, la variable
`APP_SEED_DEMO=1` peuple la base au démarrage.

## Installation (Windows, PowerShell)

Prérequis : Python 3.11 ou plus récent. Ouvrir un terminal dans le dossier du projet.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si l'activation est bloquée :
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
Dans l'invite de commandes (cmd), utiliser `.venv\Scripts\activate.bat`.
Après activation, `(.venv)` apparaît au début de la ligne. Utiliser ensuite
`python -m pytest -v` si la commande `pytest` n'est pas reconnue.

## Utilisation

```powershell
python -m src.nlp_classifier   # évaluation, entraînement et sauvegarde
pytest -v                      # tests
streamlit run app.py           # application : http://localhost:8501
```

Sans modèle sauvegardé, l'application l'entraîne au premier besoin.
**Après une modification du dataset, du code NLP ou de la version de
scikit-learn**, relancer l'entraînement puis redémarrer l'application.

## Compte administrateur par défaut

| Identifiant | Mot de passe |
|-------------|--------------|
| `admin`     | `Admin@2026` |

Ce mot de passe est public : il sert à la démonstration locale. Pour le changer,
définir les variables **avant la création de la base** :

```powershell
$env:ADMIN_USERNAME = "responsable"
$env:ADMIN_PASSWORD = "UnMotDePasseLongEtUnique"
streamlit run app.py
```

Si la base existe déjà, la supprimer (`data\tickets.db`, ce qui efface les
tickets) : un compte existant n'est jamais écrasé.

## NLP : méthode et résultats

1. Nettoyage : minuscules, suppression des accents, de la ponctuation et de
   quelques mots vides (les négations sont conservées).
2. Deux modèles indépendants : TF-IDF (mots 1-2 et caractères 3-5) +
   régression logistique.
3. Confiance : probabilité de la classe retenue (probabilités non calibrées).
4. Règles métier (`src/regles_metier.py`) par-dessus le modèle : sous 60 % de
   confiance sur le service ou l'urgence, alerte ; si le texte contient un indice
   fort (urgent, bloqué, aujourd'hui, demain, ce soir, immédiat) l'urgence est
   relevée au moins à Haute, un indice moyen (examen, soutenance, délai, date
   limite, cette semaine) au moins à Moyenne. Les règles ne baissent jamais
   l'urgence et chaque intervention est consignée dans l'alerte. Limite : seule la
   négation simple « pas urgent » est gérée.
5. Similarité (`src/similarite.py`) : TF-IDF (mots 1-2) et similarité cosinus ; le
   seuil de 0,30 vient d'essais sur le dataset (textes sans rapport sous 0,11,
   reformulations d'un même problème entre 0,34 et 0,42). Il reste à valider sur
   de vraies réclamations.

Dataset : 288 textes synthétiques distincts, 24 pour chacune des 12 combinaisons
service × urgence.

| Validation croisée stratifiée, 5 plis | Exactitude | F1 macro |
|---------------------------------------|------------|----------|
| Service                               | 87,5 %     | 87,5 %   |
| Urgence                               | 85,4 %     | 85,4 %   |

Ces valeurs correspondent à un découpage (graine 42) avec scikit-learn 1.9.1 ;
elles peuvent varier légèrement avec une autre version.

**Limites** : les données sont synthétiques et rédigées dans un style homogène.
La représentation TF-IDF a été choisie en comparant des scores de validation
croisée sur ces mêmes données, sans jeu de test indépendant. Les performances
sur de vraies réclamations seront probablement plus faibles. Un texte hors sujet
est tout de même rangé dans l'une des quatre catégories. L'arabe, le dialecte et
l'anglais ne sont pas pris en charge.

## Tests

| Type | Exemples |
|------|----------|
| Unitaires | nettoyage, prédiction, entrées vides, validation, hachage, référentiel |
| Base de données | création, recherche, statut, correction, filtres, clés étrangères, migration |
| Sécurité | authentification, séparation étudiant/personnel, ticket d'un autre étudiant, injection SQL, formules dans le CSV |
| Hybride et doublons | relèvement d'urgence, négation, seuil de confiance, similarité, journal de corrections, migration de base |
| Intégration | connexion unique selon le rôle, création de compte étudiant seulement, création de compte, cascade cycle/filière/classe, envoi, profil et changement de mot de passe, Kanban, accueil et FAQ, parcours administrateur avec `streamlit.testing` |

Les tests utilisent des bases temporaires. Quelques « cas évidents » vérifient
le comportement du modèle ; ils ne remplacent pas l'évaluation.

## Thème

Les couleurs sont dans `.streamlit/config.toml` (thème Streamlit) et
`assets/style.css` (fond, cartes, boutons ; variables `--principal`, `--accent`...).
Le contenu d'accueil, la FAQ et l'adresse de contact (`support@unidesk.example`,
fictive) sont dans `app.py`. La palette de départ : `#2b6777` (couleur
principale), `#c8d8e4` (barre latérale), `#ffffff` et `#f2f2f2` (fonds),
`#52ab98` (accent des graphiques). Le texte utilise `#1e3a43`, un bleu très foncé
dérivé de la palette pour rester lisible. Les couleurs des graphiques sont dans
`app.py` (constantes `PRINCIPAL`, `CLAIR`, `ACCENT`).

## Déploiement

### GitHub

Créer un dépôt vide sur GitHub, puis :

```powershell
git init
git add .
git commit -m "Version initiale du système de réclamations"
git branch -M main
git remote add origin https://github.com/VOTRE_COMPTE/tickets-etudiants.git
git push -u origin main
```

### Streamlit Community Cloud

1. Sur https://share.streamlit.io, créer une application depuis le dépôt.
2. Choisir la branche `main` et le fichier `app.py`.
3. Dans les réglages avancés, choisir la version de Python et ajouter les secrets
   **avant le premier déploiement** :

```toml
ADMIN_USERNAME = "responsable"
ADMIN_PASSWORD = "UnMotDePasseLongEtUnique"
```

**Persistance** : le disque de Streamlit Community Cloud n'est pas durable. La
base SQLite peut être réinitialisée après un redémarrage ou un redéploiement.
C'est acceptable pour une démonstration, pas pour une exploitation réelle.

## Sécurité : choix et limites

- Requêtes paramétrées et mots de passe hachés avec sel (PBKDF2).
- Un étudiant ne peut consulter que ses tickets, et un compte étudiant ne donne
  pas accès à l'espace administrateur.
- Non couverts : limitation des tentatives de connexion, vérification que le
  matricule appartient bien à la personne qui crée le compte, réinitialisation
  de mot de passe, gestion des comptes agents depuis l'interface.
- Ne pas saisir de données personnelles réelles dans une démonstration en ligne.

## Perspectives

Données réelles anonymisées, réentraînement à partir des corrections des agents,
exploitation du journal de corrections pour le réentraînement, base PostgreSQL, réinitialisation de mot de passe, validation des matricules
contre la liste officielle, commentaires entre agent et étudiant, notifications
par e-mail, prise en charge de l'arabe.
