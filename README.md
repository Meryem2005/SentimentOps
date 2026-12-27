\# SentimentOps — Plateforme intelligente d'analyse de sentiments



!\[CI](https://github.com/Meryem2005/SentimentOps/actions/workflows/ci.yml/badge.svg)



\*\*SentimentOps\*\* est une application d'analyse automatique de sentiments basée sur le Machine Learning. Elle permet d'analyser des avis textuels, de prédire leur polarité (positive ou négative), d'afficher un score de confiance et de conserver l'historique des prédictions.



Le projet met en œuvre une architecture complète intégrant le développement logiciel, le Machine Learning, la conteneurisation et les pratiques DevOps/MLOps.



\## 1. Objectifs du projet



\- Développer un modèle de classification automatique de sentiments.

\- Exposer les prédictions à travers une API REST.

\- Proposer une interface web interactive.

\- Enregistrer les résultats dans une base de données PostgreSQL.

\- Conteneuriser les services avec Docker et Docker Compose.

\- Automatiser les tests et l'analyse de qualité du code avec GitHub Actions et SonarCloud.



\## 2. Architecture technique



L'application repose sur trois services principaux :



| Service | Technologie | Rôle |

|---|---|---|

| Frontend | React, TypeScript, Vite | Interface utilisateur |

| Backend | Python, FastAPI | API REST et prédictions |

| Database | PostgreSQL 16 | Stockage de l'historique |



Le modèle de Machine Learning est intégré au backend sous forme d'artefact.



\### Architecture générale



```text

&#x20;             UTILISATEUR

&#x20;                  |

&#x20;                  v

&#x20;         REACT + TYPESCRIPT

&#x20;            (Frontend)

&#x20;                  |

&#x20;                  v

&#x20;            NGINX PROXY

&#x20;                  |

&#x20;                  v

&#x20;            FASTAPI

&#x20;            (Backend)

&#x20;                  |

&#x20;            +-----+------+

&#x20;            |            |

&#x20;            v            v

&#x20;      MODELE ML       POSTGRESQL

&#x20;      TF-IDF +        Historique

&#x20;      Logistic       des prédictions

&#x20;      Regression

```



Les services sont orchestrés avec Docker Compose.



\## 3. Modèle de Machine Learning



Le projet utilise le dataset IMDb pour entraîner et évaluer un modèle de classification binaire des sentiments.



\*\*Algorithme :\*\*

\- Logistic Regression

\- TF-IDF pour la représentation vectorielle des textes

\- Classification : Positive / Negative



\### Résultats expérimentaux



| Indicateur | Résultat |

|---|---:|

| Nombre d'échantillons d'entraînement | 24 904 |

| Nombre d'échantillons de test | 24 801 |

| Accuracy sur le test | 88,35 % |

| Temps moyen du benchmark | 0,2746 ms |



\*Les résultats correspondent aux mesures réalisées pendant le développement du projet.\*



\## 4. Fonctionnalités



\- Saisie d'un avis textuel.

\- Prédiction automatique du sentiment.

\- Affichage de la classe prédite.

\- Affichage du score de confiance.

\- Consultation de l'historique des prédictions.

\- Persistance des résultats dans PostgreSQL.

\- Interface web connectée à l'API FastAPI.



\## 5. Technologies utilisées



\*\*Machine Learning\*\*

\- Python

\- Scikit-learn

\- TF-IDF

\- Logistic Regression



\*\*Backend\*\*

\- FastAPI

\- Uvicorn

\- SQLAlchemy

\- Psycopg



\*\*Frontend\*\*

\- React

\- TypeScript

\- Vite

\- Nginx



\*\*Base de données et DevOps\*\*

\- PostgreSQL 16

\- Docker

\- Docker Compose

\- Git et GitHub

\- GitHub Actions

\- SonarCloud

\- Pytest



\## 6. Installation et lancement



\### Prérequis



\- Docker Desktop

\- Docker Compose

\- Git



\### Cloner le dépôt



```bash

git clone https://github.com/Meryem2005/SentimentOps.git

cd SentimentOps

```



\### Configurer les variables d'environnement



Créer un fichier `.env` à la racine du projet :



```env

POSTGRES\_DB=sentimentops

POSTGRES\_USER=sentimentops\_user

POSTGRES\_PASSWORD=change\_this\_password

POSTGRES\_PORT=5433

```



Remplacer le mot de passe par une valeur personnelle sécurisée.



\*\*Important :\*\* le fichier `.env` ne doit jamais être publié sur GitHub.



\### Construire et démarrer les services



```bash

docker compose build

docker compose up -d

```



\### Vérifier les conteneurs



```bash

docker compose ps

```



Les services attendus sont :

\- db

\- backend

\- frontend



La base de données doit afficher l'état `healthy`.



\### Accéder à l'application



| Composant | Adresse |

|---|---|

| Interface web | http://localhost:8081 |

| API FastAPI | http://localhost:8000 |

| Documentation Swagger | http://localhost:8000/docs |

| Vérification de santé | http://localhost:8000/health |



\## 7. API REST



Les principales opérations exposées par le backend sont :



| Méthode | Endpoint | Description |

|---|---|---|

| GET | `/health` | Vérifier l'état de l'API et du modèle |

| POST | `/predict` | Effectuer une prédiction |

| GET | `/history` | Consulter l'historique |



La documentation interactive des endpoints est accessible via `/docs`.



\## 8. Tests et qualité du code



Le projet intègre une démarche de validation continue.



\*\*Tests backend\*\*

\- Pytest

\- Tests des fonctionnalités de l'API et de la logique applicative

\- Tests de couverture avec pytest-cov



\*\*Tests frontend\*\*

\- Tests automatisés de l'interface

\- Vérification de la compilation de production



\*\*SonarCloud\*\*

\- Analyse statique du code

\- Détection des problèmes de qualité

\- Suivi de la maintenabilité et de la sécurité



\## 9. Intégration continue — CI/CD



GitHub Actions automatise les vérifications à chaque modification publiée sur les branches configurées.



Le workflow comprend notamment :

1\. Récupération du code source.

2\. Installation des dépendances.

3\. Exécution des tests backend.

4\. Vérifications frontend.

5\. Analyse de qualité avec SonarCloud.



\*\*Workflow :\*\* \[Consulter les exécutions GitHub Actions](https://github.com/Meryem2005/SentimentOps/actions)



\*\*SonarCloud :\*\* \[Consulter l'analyse du projet](https://sonarcloud.io/project/overview?id=Meryem2005\_SentimentOps)



\## 10. Structure du projet



```text

SentimentOps/

│

├── .github/

│   └── workflows/

│

├── backend/

│   ├── app/

│   ├── tests/

│   ├── Dockerfile

│   ├── init\_db.py

│   ├── requirements.txt

│   └── requirements.lock

│

├── frontend/

│   ├── public/

│   ├── src/

│   ├── Dockerfile

│   ├── nginx.conf

│   └── package.json

│

├── ml/

│   ├── artifacts/

│   ├── data/

│   ├── evaluation/

│   └── training/

│

├── .dockerignore

├── docker-compose.yml

└── sonar-project.properties

```



\## 11. Arrêter l'application



```bash

docker compose stop

```



Pour redémarrer :



```bash

docker compose start

```



Pour arrêter et supprimer les conteneurs sans supprimer les données persistées :



```bash

docker compose down

```



Le volume PostgreSQL est conservé tant que l'option `-v` n'est pas utilisée.



\## 12. Auteur



\*\*Projet académique : SentimentOps\*\*



Développé dans le cadre du parcours ingénieur en Intelligence Artificielle à l'ENIAD de Berkane.



\*\*GitHub :\*\* \[Meryem2005](https://github.com/Meryem2005)



\---



\*SentimentOps — From Machine Learning to Production with DevOps \& MLOps.\*

