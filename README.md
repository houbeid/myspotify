# Myspotify - Système de Recommandation Musicale

## 📖 Description

Myspotify est un projet de système de recommandation musicale s'appuyant sur le 
**Million Songs Dataset (MSD)**. L'objectif est d'aider les utilisateurs à découvrir 
de nouveaux morceaux à partir de trois grandes familles d'algorithmes de recommandation :

- **Non-personnalisé** : recommandations basées sur la popularité globale (top tracks, 
  top par genre), utile pour les nouveaux utilisateurs (cold start).
- **Content-based** : recommandations basées sur le contenu des morceaux (paroles), 
  regroupées en collections thématiques (amour, guerre, bonheur, solitude, argent).
- **Collaborative filtering** : recommandations personnalisées basées sur le comportement 
  des utilisateurs (user-to-user et item-to-item).

## 🎯 Fonctionnalités

| Module | Approche | Description |
|---|---|---|
| Top-250 tracks | Non-personnalisé | Les 250 morceaux les plus écoutés |
| Top-100 par genre | Non-personnalisé | Top 100 morceaux pour chaque genre musical |
| Collections thématiques | Content-based | 50 morceaux par thème (amour, guerre, bonheur, solitude, argent) |
| People similar to you listen | Collaborative filtering (user-to-user) | 10 recommandations personnalisées par utilisateur |
| People who listen to this track usually listen | Collaborative filtering (item-to-item) | 10 recommandations similaires par morceau |

## 📊 Dataset

Le projet utilise plusieurs sous-ensembles du Million Songs Dataset :
- **Echo Nest Taste Profile Subset** : historique d'écoute (user_id, song_id, play_count)
- **musiXmatch Dataset** : paroles des morceaux au format bag-of-words
- **Tagtraum genre annotations** : genres musicaux (majoritaire/minoritaire) par morceau
- **Unique tracks mapping** : correspondance entre identifiants, artistes et titres

## 🛠️ Technologies

- Python 3
- Pandas / NumPy
- Scikit-learn (similarité, filtrage collaboratif)
- Jupyter Notebook

## 📈 Évaluation

Les modules de filtrage collaboratif sont évalués avec la métrique **p@k (precision at k)**, 
mesurant le pourcentage de recommandations pertinentes parmi les k proposées, via une 
approche train/test split.

## 📁 Structure du projet

\`\`\`
myspotify/
├── data/                   # Données brutes (non versionnées)
├── notebooks/              # Notebook de recherche/exploration
├── src/                    # Code source (classes et méthodes)
├── myspotify.py            # Script principal
└── README.md
\`\`\`