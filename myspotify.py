import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------------------
# Exceptions personnalisees
# ---------------------------------------------------------------------------

class MyspotifyError(Exception):
    """Exception de base pour toutes les erreurs propres au projet Myspotify."""
    pass


class DataNotLoadedError(MyspotifyError):
    """Levee quand une methode est appelee avant le chargement des donnees necessaires."""
    pass


class InvalidGenreError(MyspotifyError):
    """Levee quand un genre demande n'existe pas dans la liste autorisee."""
    pass


class InvalidThemeError(MyspotifyError):
    """Levee quand un theme demande n'existe pas dans la liste autorisee."""
    pass


class UnknownUserError(MyspotifyError):
    """Levee quand un user_id demande n'existe pas dans le dataset."""
    pass


class UnknownTrackError(MyspotifyError):
    """Levee quand un track_id/song_id demande n'existe pas dans le dataset."""
    pass


# ---------------------------------------------------------------------------
# Chargement des donnees
# ---------------------------------------------------------------------------

class DataLoader:
    """Charge et prepare les 4 fichiers sources du Million Songs Dataset.

    Fichiers attendus dans `data_dir` :
        - p02_unique_tracks.txt   (track_id, song_id, artist, title)
        - p02_msd_tagtraum_cd2.cls (track_id, majority_genre, minority_genre)
        - train_triplets.txt      (user_id, song_id, play_count) - fichier volumineux
        - mxm_dataset_train.txt   (paroles au format bag-of-words)
    """

    def __init__(self, data_dir="data/raw/", chunk_size=1_000_000):
        self.data_dir = data_dir
        self.chunk_size = chunk_size

        self.unique_tracks_path = os.path.join(data_dir, "p02_unique_tracks.txt")
        self.tagtraum_path = os.path.join(data_dir, "p02_msd_tagtraum_cd2.cls")
        self.triplets_path = os.path.join(data_dir, "train_triplets.txt")
        self.mxm_path = os.path.join(data_dir, "mxm_dataset_train.txt")

        self.unique_tracks = None
        self.tagtraum = None
        self.song_counts_df = None
        self.tracks_with_genre = None
        self.vocabulary = None

    def _check_file_exists(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Fichier introuvable : '{path}'. "
                f"Verifiez que le dataset est bien present dans '{self.data_dir}'."
            )

    def load_unique_tracks(self):
        """Charge le mapping track_id / song_id / artist / title."""
        self._check_file_exists(self.unique_tracks_path)
        try:
            self.unique_tracks = pd.read_csv(
                self.unique_tracks_path,
                sep="<SEP>",
                engine="python",
                header=None,
                names=["track_id", "song_id", "artist", "title"],
            )
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors du chargement de unique_tracks : {exc}") from exc
        return self.unique_tracks

    def load_tagtraum(self):
        """Charge les genres (majoritaire / minoritaire) par morceau."""
        self._check_file_exists(self.tagtraum_path)
        try:
            self.tagtraum = pd.read_csv(
                self.tagtraum_path,
                sep="\t",
                comment="#",
                header=None,
                names=["track_id", "majority_genre", "minority_genre"],
            )
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors du chargement de tagtraum : {exc}") from exc
        return self.tagtraum

    def aggregate_play_counts(self):
        """Parcourt train_triplets.txt par chunks et agrege le nombre total
        d'ecoutes par song_id, sans jamais charger le fichier entier en RAM."""
        self._check_file_exists(self.triplets_path)

        song_play_counts = defaultdict(int)
        try:
            chunk_iter = pd.read_csv(
                self.triplets_path,
                sep="\t",
                header=None,
                names=["user_id", "song_id", "play_count"],
                chunksize=self.chunk_size,
            )
            for chunk in chunk_iter:
                grouped = chunk.groupby("song_id")["play_count"].sum()
                for song_id, count in grouped.items():
                    song_play_counts[song_id] += count
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors de l'agregation des play counts : {exc}") from exc

        self.song_counts_df = pd.DataFrame(
            list(song_play_counts.items()), columns=["song_id", "total_play_count"]
        )
        return self.song_counts_df

    def build_tracks_with_genre(self):
        """Construit la table complete : song_id / track_id / artist / title
        / total_play_count / majority_genre, en joignant les tables deja chargees."""
        if self.song_counts_df is None or self.unique_tracks is None or self.tagtraum is None:
            raise DataNotLoadedError(
                "Il faut d'abord appeler load_unique_tracks(), load_tagtraum() "
                "et aggregate_play_counts() avant build_tracks_with_genre()."
            )

        tracks_with_counts = self.song_counts_df.merge(
            self.unique_tracks[["track_id", "song_id", "artist", "title"]].drop_duplicates(
                subset="song_id"
            ),
            on="song_id",
            how="left",
        )

        self.tracks_with_genre = tracks_with_counts.merge(
            self.tagtraum[["track_id", "majority_genre"]], on="track_id", how="left"
        )
        return self.tracks_with_genre

    def load_vocabulary(self):
        """Charge la liste des 5000 mots (vocabulaire) du fichier musiXmatch."""
        self._check_file_exists(self.mxm_path)
        try:
            with open(self.mxm_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("%"):
                        self.vocabulary = line.strip().lstrip("%").split(",")
                        break
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors du chargement du vocabulaire mxm : {exc}") from exc

        if self.vocabulary is None:
            raise MyspotifyError("Aucune ligne de vocabulaire (commencant par '%') trouvee dans le fichier mxm.")
        return self.vocabulary


# ---------------------------------------------------------------------------
# Module 1 : Top-250 tracks (non-personnalise)
# ---------------------------------------------------------------------------

class TopTracksRecommender:
    """Module 1 : les 250 morceaux les plus ecoutes, tous utilisateurs confondus."""

    def __init__(self, song_counts_df, unique_tracks):
        if song_counts_df is None or unique_tracks is None:
            raise DataNotLoadedError("song_counts_df et unique_tracks doivent etre charges avant utilisation.")
        self.song_counts_df = song_counts_df
        self.unique_tracks = unique_tracks
        self._top_tracks_cache = None

    def _build_top_tracks(self):
        if self._top_tracks_cache is not None:
            return self._top_tracks_cache

        merged = self.song_counts_df.merge(
            self.unique_tracks[["song_id", "artist", "title"]].drop_duplicates(subset="song_id"),
            on="song_id",
            how="left",
        )
        self._top_tracks_cache = merged.sort_values(
            "total_play_count", ascending=False
        ).reset_index(drop=True)
        return self._top_tracks_cache

    def get_top_250(self):
        """Retourne un DataFrame (index, artist, title, total_play_count) des 250
        morceaux les plus ecoutes, tries par popularite decroissante."""
        top_tracks = self._build_top_tracks()
        top_250 = top_tracks.head(250)[["artist", "title", "total_play_count"]].reset_index(drop=True)
        top_250.index.name = "index"
        return top_250


# ---------------------------------------------------------------------------
# Module 2 : Top-100 tracks par genre (non-personnalise)
# ---------------------------------------------------------------------------

class GenreRecommender:
    """Module 2 : les 100 morceaux les plus ecoutes pour chaque genre majoritaire."""

    ALLOWED_GENRES = [
        "Rock", "Rap", "Jazz", "Electronic", "Pop",
        "Blues", "Country", "Reggae", "New Age",
    ]

    def __init__(self, tracks_with_genre):
        if tracks_with_genre is None:
            raise DataNotLoadedError("tracks_with_genre doit etre construit avant utilisation (DataLoader.build_tracks_with_genre).")
        self.tracks_with_genre = tracks_with_genre

    def get_top_100_by_genre(self, genre):
        """Retourne un DataFrame (index, artist, title, total_play_count) des 100
        morceaux les plus ecoutes pour un genre donne (genre majoritaire uniquement)."""
        if genre not in self.ALLOWED_GENRES:
            raise InvalidGenreError(
                f"Genre '{genre}' invalide. Genres autorises : {self.ALLOWED_GENRES}"
            )

        filtered = self.tracks_with_genre[self.tracks_with_genre["majority_genre"] == genre]
        top_100 = filtered.sort_values("total_play_count", ascending=False).head(100)
        top_100 = top_100[["artist", "title", "total_play_count"]].reset_index(drop=True)
        top_100.index.name = "index"
        return top_100

    def get_all_genres(self):
        """Retourne un dictionnaire {genre: DataFrame} pour les 9 genres du sujet."""
        return {genre: self.get_top_100_by_genre(genre) for genre in self.ALLOWED_GENRES}


# ---------------------------------------------------------------------------
# Module 3 : Collections thematiques (content-based)
# ---------------------------------------------------------------------------

class ThematicCollectionsRecommender:
    """Module 3 : pour un theme donne, les 50 morceaux les plus ecoutes dont
    les paroles contiennent le mot-cle associe (approche baseline)."""

    # Mapping theme demande par le sujet -> mot-cle reellement present dans le
    # vocabulaire mxm (certains mots sont stemmes, ex: happiness -> "happi").
    THEME_KEYWORDS = {
        "love": "love",
        "war": "war",
        "happiness": "happi",
        "loneliness": "loneli",
        "money": "money",
    }

    def __init__(self, mxm_path, vocabulary, tracks_with_genre):
        if vocabulary is None or tracks_with_genre is None:
            raise DataNotLoadedError("vocabulary et tracks_with_genre doivent etre charges avant utilisation.")
        self.mxm_path = mxm_path
        self.vocabulary = vocabulary
        self.tracks_with_genre = tracks_with_genre

    def _extract_word_counts(self, target_word):
        if target_word not in self.vocabulary:
            raise MyspotifyError(f"Le mot '{target_word}' n'existe pas dans le vocabulaire mxm.")

        target_idx = str(self.vocabulary.index(target_word) + 1)
        results = []

        try:
            with open(self.mxm_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#") or line.startswith("%"):
                        continue
                    parts = line.strip().split(",")
                    if len(parts) < 3:
                        continue
                    track_id = parts[0]
                    word_counts = parts[2:]
                    for wc in word_counts:
                        try:
                            idx, cnt = wc.split(":")
                        except ValueError:
                            continue
                        if idx == target_idx:
                            results.append({"track_id": track_id, "word_count": int(cnt)})
                            break
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Fichier mxm introuvable : '{self.mxm_path}'") from exc
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors de la lecture du fichier mxm : {exc}") from exc

        return pd.DataFrame(results)

    def get_theme_collection(self, theme, top_n=50, min_occurrences=1):
        """Retourne un DataFrame (index, artist, title, total_play_count) des
        top_n morceaux les plus ecoutes dont les paroles evoquent le theme donne."""
        if theme not in self.THEME_KEYWORDS:
            raise InvalidThemeError(
                f"Theme '{theme}' invalide. Themes autorises : {list(self.THEME_KEYWORDS)}"
            )

        keyword = self.THEME_KEYWORDS[theme]
        word_counts = self._extract_word_counts(keyword)

        if word_counts.empty:
            return pd.DataFrame(columns=["artist", "title", "total_play_count"])

        filtered = word_counts[word_counts["word_count"] >= min_occurrences]
        merged = filtered.merge(
            self.tracks_with_genre[["track_id", "artist", "title", "total_play_count"]],
            on="track_id",
            how="inner",
        )

        result = merged.sort_values("total_play_count", ascending=False).head(top_n)
        result = result[["artist", "title", "total_play_count"]].reset_index(drop=True)
        result.index.name = "index"
        return result

    def get_all_collections(self):
        """Retourne un dictionnaire {theme: DataFrame} pour les 5 themes du sujet."""
        return {theme: self.get_theme_collection(theme) for theme in self.THEME_KEYWORDS}


# ---------------------------------------------------------------------------
# Preparation commune au Collaborative Filtering (Modules 4 et 5)
# ---------------------------------------------------------------------------

class CollaborativeFilteringData:
    """Construit la matrice user-item (sparse) et le train/test split
    partages par les modules 4 (user-to-user) et 5 (item-to-item)."""

    def __init__(self, triplets_path, chunk_size=1_000_000, test_ratio=0.2, random_seed=42):
        self.triplets_path = triplets_path
        self.chunk_size = chunk_size
        self.test_ratio = test_ratio
        self.random_seed = random_seed

        self.user_to_idx = {}
        self.song_to_idx = {}
        self.idx_to_song = {}

        self.train_matrix = None
        self.train_matrix_T_normalized = None
        self.train_matrix_T_binary = None
        self.test_set = None

    def build(self):
        """Construit la matrice complete, effectue le train/test split, et
        prepare les structures optimisees utilisees par les modules 4 et 5."""
        if not os.path.isfile(self.triplets_path):
            raise FileNotFoundError(f"Fichier introuvable : '{self.triplets_path}'")

        rows, cols, data = [], [], []

        try:
            chunk_iter = pd.read_csv(
                self.triplets_path,
                sep="\t",
                header=None,
                names=["user_id", "song_id", "play_count"],
                chunksize=self.chunk_size,
            )
            for chunk in chunk_iter:
                for row in chunk.itertuples(index=False):
                    if row.user_id not in self.user_to_idx:
                        self.user_to_idx[row.user_id] = len(self.user_to_idx)
                    if row.song_id not in self.song_to_idx:
                        self.song_to_idx[row.song_id] = len(self.song_to_idx)

                    rows.append(self.user_to_idx[row.user_id])
                    cols.append(self.song_to_idx[row.song_id])
                    data.append(row.play_count)
        except Exception as exc:
            raise MyspotifyError(f"Erreur lors de la construction de la matrice user-item : {exc}") from exc

        self.idx_to_song = {idx: song_id for song_id, idx in self.song_to_idx.items()}
        n_users = len(self.user_to_idx)
        n_songs = len(self.song_to_idx)

        interactions = pd.DataFrame({
            "user_idx": np.array(rows, dtype=np.int32),
            "song_idx": np.array(cols, dtype=np.int32),
            "play_count": np.array(data, dtype=np.int32),
        })

        rng = np.random.default_rng(self.random_seed)
        mask = rng.random(len(interactions)) < self.test_ratio

        self.test_set = interactions[mask].reset_index(drop=True)
        train_set = interactions[~mask].reset_index(drop=True)

        self.train_matrix = csr_matrix(
            (train_set["play_count"], (train_set["user_idx"], train_set["song_idx"])),
            shape=(n_users, n_songs),
        )

        # Precalculs pour le module item-to-item (matrice transposee,
        # normalisee et binarisee une seule fois pour accelerer les calculs)
        train_matrix_T = self.train_matrix.T.tocsr()
        self.train_matrix_T_normalized = normalize(train_matrix_T, norm="l2", axis=1)
        train_matrix_T_binary = train_matrix_T.copy()
        train_matrix_T_binary.data = np.ones_like(train_matrix_T_binary.data)
        self.train_matrix_T_binary = train_matrix_T_binary

        return self

    @property
    def n_users(self):
        return len(self.user_to_idx)

    @property
    def n_songs(self):
        return len(self.song_to_idx)


# ---------------------------------------------------------------------------
# Module 4 : People similar to you listen (user-to-user)
# ---------------------------------------------------------------------------

class UserBasedRecommender:
    """Module 4 : recommandations personnalisees basees sur des utilisateurs
    aux gouts similaires (collaborative filtering, user-to-user)."""

    def __init__(self, cf_data, unique_tracks, top_n_users=600, min_common_songs=3):
        if cf_data.train_matrix is None:
            raise DataNotLoadedError("CollaborativeFilteringData.build() doit etre appele avant utilisation.")
        self.cf_data = cf_data
        self.unique_tracks = unique_tracks
        self.top_n_users = top_n_users
        self.min_common_songs = min_common_songs

    def _get_similar_users(self, user_idx, top_n, min_common_songs):
        train_matrix = self.cf_data.train_matrix
        user_vector = train_matrix[user_idx]
        user_songs = set(user_vector.indices)

        similarities = cosine_similarity(user_vector, train_matrix).flatten()
        similarities[user_idx] = -1

        candidate_indices = np.argsort(similarities)[::-1][: top_n * 3]

        filtered = []
        for idx in candidate_indices:
            other_songs = set(train_matrix[idx].indices)
            common = len(user_songs & other_songs)
            if common >= min_common_songs:
                filtered.append((idx, similarities[idx]))
            if len(filtered) >= top_n:
                break

        if len(filtered) == 0:
            return np.array([]), np.array([])

        indices, scores = zip(*filtered)
        return np.array(indices), np.array(scores)

    def _recommend_song_indices(self, user_idx, top_n_recommendations=10):
        similar_users, sim_scores = self._get_similar_users(
            user_idx, self.top_n_users, self.min_common_songs
        )
        if len(similar_users) == 0:
            return []

        train_matrix = self.cf_data.train_matrix
        already_listened = set(train_matrix[user_idx].indices)
        song_scores = defaultdict(float)

        for sim_user_idx, sim_score in zip(similar_users, sim_scores):
            user_row = train_matrix[sim_user_idx]
            for song_idx, play_count in zip(user_row.indices, user_row.data):
                if song_idx not in already_listened:
                    song_scores[song_idx] += sim_score * play_count

        return sorted(song_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_recommendations]

    def recommend_for_user(self, user_id, top_n_recommendations=10):
        """Retourne un DataFrame (index, artist, title) des morceaux recommandes
        pour un user_id donne, bases sur des utilisateurs aux gouts similaires."""
        if user_id not in self.cf_data.user_to_idx:
            raise UnknownUserError(f"user_id '{user_id}' introuvable dans le dataset.")

        user_idx = self.cf_data.user_to_idx[user_id]
        recommendations = self._recommend_song_indices(user_idx, top_n_recommendations)

        if not recommendations:
            return pd.DataFrame(columns=["artist", "title"])

        return self._format_recommendations(recommendations)

    def _format_recommendations(self, recommendations):
        song_ids = [self.cf_data.idx_to_song[song_idx] for song_idx, _score in recommendations]
        rec_df = pd.DataFrame({"song_id": song_ids})
        rec_df = rec_df.merge(
            self.unique_tracks[["song_id", "artist", "title"]].drop_duplicates(subset="song_id"),
            on="song_id",
            how="left",
        )
        rec_df = rec_df[["artist", "title"]].reset_index(drop=True)
        rec_df.index.name = "index"
        return rec_df

    def evaluate_precision_at_k(self, sample_user_indices, k=10):
        """Calcule le p@k moyen sur un echantillon d'indices utilisateurs
        (evaluation train/test, comme demande par le sujet)."""
        scores = []
        for user_idx in sample_user_indices:
            true_songs = set(
                self.cf_data.test_set[self.cf_data.test_set["user_idx"] == user_idx]["song_idx"]
            )
            if len(true_songs) == 0:
                continue
            recommendations = self._recommend_song_indices(user_idx, top_n_recommendations=k)
            recommended_songs = set(song_idx for song_idx, _score in recommendations)
            scores.append(len(recommended_songs & true_songs) / k)

        if not scores:
            return None
        return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Module 5 : People who listen to this track usually listen (item-to-item)
# ---------------------------------------------------------------------------

class ItemBasedRecommender:
    """Module 5 : recommandations de morceaux similaires basees sur les
    utilisateurs qui les ecoutent en commun (collaborative filtering, item-to-item)."""

    def __init__(self, cf_data, unique_tracks, top_n_items=600, min_common_users=3, max_seed_songs=40):
        if cf_data.train_matrix_T_normalized is None:
            raise DataNotLoadedError("CollaborativeFilteringData.build() doit etre appele avant utilisation.")
        self.cf_data = cf_data
        self.unique_tracks = unique_tracks
        self.top_n_items = top_n_items
        self.min_common_users = min_common_users
        self.max_seed_songs = max_seed_songs

    def _get_similar_items(self, song_idx, top_n, min_common_users):
        train_matrix_T_normalized = self.cf_data.train_matrix_T_normalized
        train_matrix_T_binary = self.cf_data.train_matrix_T_binary

        song_vec_norm = train_matrix_T_normalized[song_idx]
        similarities = train_matrix_T_normalized.dot(song_vec_norm.T).toarray().flatten()

        song_vec_binary = train_matrix_T_binary[song_idx]
        common_counts = train_matrix_T_binary.dot(song_vec_binary.T).toarray().flatten()

        similarities[song_idx] = -1
        mask = common_counts >= min_common_users
        similarities = np.where(mask, similarities, -1)

        top_indices = np.argsort(similarities)[::-1][:top_n]
        valid = similarities[top_indices] > -1
        top_indices = top_indices[valid]

        return top_indices, similarities[top_indices]

    def similar_tracks(self, song_id, top_n_recommendations=10):
        """Retourne un DataFrame (index, artist, title) des morceaux les plus
        similaires a un song_id donne (item-to-item direct, sans utilisateur)."""
        if song_id not in self.cf_data.song_to_idx:
            raise UnknownTrackError(f"song_id '{song_id}' introuvable dans le dataset.")

        song_idx = self.cf_data.song_to_idx[song_id]
        similar_items, _scores = self._get_similar_items(
            song_idx, self.top_n_items, self.min_common_users
        )
        similar_items = similar_items[:top_n_recommendations]

        if len(similar_items) == 0:
            return pd.DataFrame(columns=["artist", "title"])

        return self._format_song_indices(similar_items)

    def _recommend_song_indices_for_user(self, user_idx, top_n_recommendations=10):
        train_matrix = self.cf_data.train_matrix
        user_songs = train_matrix[user_idx].indices
        user_counts = train_matrix[user_idx].data

        if len(user_songs) == 0:
            return []

        top_seed_indices = np.argsort(user_counts)[::-1][: self.max_seed_songs]
        seed_songs = user_songs[top_seed_indices]
        seed_weights = user_counts[top_seed_indices]

        already_listened = set(user_songs)
        song_scores = defaultdict(float)

        for seed_song, weight in zip(seed_songs, seed_weights):
            similar_items, scores = self._get_similar_items(
                seed_song, self.top_n_items, self.min_common_users
            )
            for item_idx, sim_score in zip(similar_items, scores):
                if item_idx not in already_listened:
                    song_scores[item_idx] += sim_score * weight

        return sorted(song_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_recommendations]

    def recommend_for_user(self, user_id, top_n_recommendations=10):
        """Retourne un DataFrame (index, artist, title) de recommandations pour
        un utilisateur, en agregeant la similarite item-to-item de ses morceaux ecoutes."""
        if user_id not in self.cf_data.user_to_idx:
            raise UnknownUserError(f"user_id '{user_id}' introuvable dans le dataset.")

        user_idx = self.cf_data.user_to_idx[user_id]
        recommendations = self._recommend_song_indices_for_user(user_idx, top_n_recommendations)

        if not recommendations:
            return pd.DataFrame(columns=["artist", "title"])

        song_indices = [song_idx for song_idx, _score in recommendations]
        return self._format_song_indices(song_indices)

    def _format_song_indices(self, song_indices):
        song_ids = [self.cf_data.idx_to_song[idx] for idx in song_indices]
        rec_df = pd.DataFrame({"song_id": song_ids})
        rec_df = rec_df.merge(
            self.unique_tracks[["song_id", "artist", "title"]].drop_duplicates(subset="song_id"),
            on="song_id",
            how="left",
        )
        rec_df = rec_df[["artist", "title"]].reset_index(drop=True)
        rec_df.index.name = "index"
        return rec_df

    def evaluate_precision_at_k(self, sample_user_indices, k=10):
        """Calcule le p@k moyen sur un echantillon d'indices utilisateurs."""
        scores = []
        for user_idx in sample_user_indices:
            true_songs = set(
                self.cf_data.test_set[self.cf_data.test_set["user_idx"] == user_idx]["song_idx"]
            )
            if len(true_songs) == 0:
                continue
            recommendations = self._recommend_song_indices_for_user(user_idx, top_n_recommendations=k)
            recommended_songs = set(song_idx for song_idx, _score in recommendations)
            scores.append(len(recommended_songs & true_songs) / k)

        if not scores:
            return None
        return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Classe principale : orchestre les 5 modules
# ---------------------------------------------------------------------------

class Myspotify:
    """Point d'entree principal du projet. Charge les donnees et expose les
    5 sous-systemes de recommandation demandes par le sujet."""

    def __init__(self, data_dir="data/raw/"):
        self.loader = DataLoader(data_dir=data_dir)
        self.cf_data = None

        self.top_tracks_recommender = None
        self.genre_recommender = None
        self.theme_recommender = None
        self.user_based_recommender = None
        self.item_based_recommender = None

    def load_all(self, build_collaborative_filtering=True):
        """Charge l'ensemble des donnees et initialise les 5 modules.
        Toute erreur de chargement est remontee sous forme de MyspotifyError
        (ou d'une sous-classe / FileNotFoundError) pour permettre a l'appelant
        de gerer les exceptions proprement."""
        try:
            self.loader.load_unique_tracks()
            self.loader.load_tagtraum()
            self.loader.aggregate_play_counts()
            self.loader.build_tracks_with_genre()
            self.loader.load_vocabulary()
        except (FileNotFoundError, MyspotifyError):
            raise
        except Exception as exc:
            raise MyspotifyError(f"Erreur inattendue lors du chargement des donnees : {exc}") from exc

        self.top_tracks_recommender = TopTracksRecommender(
            self.loader.song_counts_df, self.loader.unique_tracks
        )
        self.genre_recommender = GenreRecommender(self.loader.tracks_with_genre)
        self.theme_recommender = ThematicCollectionsRecommender(
            self.loader.mxm_path, self.loader.vocabulary, self.loader.tracks_with_genre
        )

        if build_collaborative_filtering:
            self.cf_data = CollaborativeFilteringData(self.loader.triplets_path).build()
            self.user_based_recommender = UserBasedRecommender(
                self.cf_data, self.loader.unique_tracks
            )
            self.item_based_recommender = ItemBasedRecommender(
                self.cf_data, self.loader.unique_tracks
            )

        return self

    # -- Module 1 -----------------------------------------------------------
    def get_top_250(self):
        if self.top_tracks_recommender is None:
            raise DataNotLoadedError("Appelez load_all() avant get_top_250().")
        return self.top_tracks_recommender.get_top_250()

    # -- Module 2 -----------------------------------------------------------
    def get_top_100_by_genre(self, genre):
        if self.genre_recommender is None:
            raise DataNotLoadedError("Appelez load_all() avant get_top_100_by_genre().")
        return self.genre_recommender.get_top_100_by_genre(genre)

    # -- Module 3 -----------------------------------------------------------
    def get_theme_collection(self, theme):
        if self.theme_recommender is None:
            raise DataNotLoadedError("Appelez load_all() avant get_theme_collection().")
        return self.theme_recommender.get_theme_collection(theme)

    # -- Module 4 -----------------------------------------------------------
    def recommend_similar_users_listen(self, user_id):
        if self.user_based_recommender is None:
            raise DataNotLoadedError("Appelez load_all() avant recommend_similar_users_listen().")
        return self.user_based_recommender.recommend_for_user(user_id)

    # -- Module 5 -----------------------------------------------------------
    def recommend_similar_tracks(self, song_id):
        if self.item_based_recommender is None:
            raise DataNotLoadedError("Appelez load_all() avant recommend_similar_tracks().")
        return self.item_based_recommender.similar_tracks(song_id)


# ---------------------------------------------------------------------------
# Point d'entree
# ---------------------------------------------------------------------------

def main():
    print("=== Myspotify - chargement des donnees ===")
    app = Myspotify(data_dir="data/raw/")

    try:
        app.load_all()
    except FileNotFoundError as exc:
        print(f"[ERREUR] Fichier de donnees manquant : {exc}")
        return
    except MyspotifyError as exc:
        print(f"[ERREUR] {exc}")
        return

    print("\n=== Module 1 : Top-250 tracks ===")
    print(app.get_top_250().head(10))

    print("\n=== Module 2 : Top-100 tracks - genre Rock ===")
    try:
        print(app.get_top_100_by_genre("Rock").head(10))
    except InvalidGenreError as exc:
        print(f"[ERREUR] {exc}")

    print("\n=== Module 3 : Collection thematique - love ===")
    try:
        print(app.get_theme_collection("love").head(10))
    except InvalidThemeError as exc:
        print(f"[ERREUR] {exc}")

    # Exemple avec un utilisateur / morceau reels du dataset
    example_user_id = next(iter(app.cf_data.user_to_idx)) if app.cf_data else None
    example_song_id = next(iter(app.cf_data.song_to_idx)) if app.cf_data else None

    print("\n=== Module 4 : People similar to you listen ===")
    try:
        print(app.recommend_similar_users_listen(example_user_id))
    except UnknownUserError as exc:
        print(f"[ERREUR] {exc}")

    print("\n=== Module 5 : People who listen to this track usually listen ===")
    try:
        print(app.recommend_similar_tracks(example_song_id))
    except UnknownTrackError as exc:
        print(f"[ERREUR] {exc}")


if __name__ == "__main__":
    main()