# product_hierarchy_core.py

import regex as re
from collections import Counter
from typing import List, Dict, Tuple, Any

import numpy as np
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.cluster.hierarchy import linkage, fcluster
from sentence_transformers import SentenceTransformer


lemmatizer = WordNetLemmatizer()

TEXT_COLS_FALLBACK = [
    'title'
]

STOPWORDS = {"and", "the", "of", "to", "in", "a", "an", "for", "on", "with", "by", "is", "at", "as", "from"}


# ----------------- Text utilities ----------------- #

def clean_text(s: str) -> str:
    """
    Basic text cleaning:
    - Lowercase
    - Remove non-alphanumeric characters (except whitespace)
    - Collapse multiple spaces
    """
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokenize_for_tfidf(text: str) -> List[str]:
    """Tokenize for TF-IDF fallback: lemmatize, filter very short tokens."""
    words = re.findall(r"\w+", (text or "").lower())
    return [lemmatizer.lemmatize(w) for w in words if len(w) > 2 and w not in STOPWORDS]


def tfidf_cluster_label(texts: List[str], max_words: int = 3) -> str:
    """
    Given a list of texts belonging to a cluster, derive a short
    human-readable label using TF-IDF. Falls back to a simple
    frequency-based bag-of-words if TF-IDF fails.
    """
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return "misc"

    vec = TfidfVectorizer(
        max_features=100,
        ngram_range=(1, 2),
        min_df=2,
    )
    X = vec.fit_transform(texts)

    # Fallback: TF-IDF found no features
    if X.shape[1] == 0:
        bag = Counter()
        for t in texts:
            bag.update(_tokenize_for_tfidf(t))
        if not bag:
            return "misc"
        top_tokens = [w for w, _ in bag.most_common(max_words)]
        return " ".join(top_tokens)

    terms = np.array(vec.get_feature_names_out())
    scores = np.asarray(X.mean(axis=0)).ravel()
    order = scores.argsort()[::-1][:max_words]
    label_tokens = [terms[i] for i in order if scores[i] > 0]

    if not label_tokens:
        return "misc"

    # Title-case to look nicer as a cluster name
    return " ".join(label_tokens).title()


# ----------------- Auto-naming utilities ----------------- #

def _tokenize_for_cluster(text: str) -> List[str]:
    """Simple tokenizer for computing frequent words in category names."""
    words = re.findall(r"\w+", (text or "").lower())
    return [lemmatizer.lemmatize(w) for w in words]


def compute_auto_name_for_category_list(category_list: List[str]) -> Tuple[str, List[str], str]:
    """
    Given a list of category names, compute:
      - top_word:    the single most frequent word (or 'misc')
      - print_words: all words tied for max frequency (or ['misc'])
      - auto_label:  comma-joined print_words
    """
    words: List[str] = []
    for category in category_list:
        words.extend(_tokenize_for_cluster(category))

    word_counts = Counter(words)

    if not word_counts:
        print_top_words = ["misc"]
        top_word = "misc"
    else:
        max_freq = max(word_counts.values())
        print_top_words = [
            word for word, freq in word_counts.items()
            if freq == max_freq
        ]
        top_word = print_top_words[0]

    auto_label = ", ".join(print_top_words)
    return top_word, print_top_words, auto_label


# ----------------- Category-name generation ----------------- #

def generate_missing_category_names(
    df: pd.DataFrame,
    text_cols: List[str] = None,
    k_clusters: int = 100,
    seed: int = 42,
    fallback_mode: str = "row",  # "row" | "attribute" | "auto"
) -> pd.DataFrame:
    """
    If the input DataFrame has no (useful) `category_name` column, this function:
    1. Combines several text columns into a single string (when available).
    2. Embeds each row with SentenceTransformer.
    3. Runs MiniBatchKMeans to cluster rows.
    4. Uses TF-IDF to label each cluster.
    5. Returns a new DataFrame with a filled `category_name` column.

    If no text columns are available, we fall back to one of:
    - "row":   one synthetic category per row        (AutoCategory_0, ...)
    - "attribute": cluster rows using attribute sparsity (AutoCat_0, AutoCat_1, ...)
    - "auto": try "attribute" first, then "row".
    """
    from sklearn.cluster import MiniBatchKMeans

    # --- Pick text columns if caller didn't specify any ---
    if text_cols is None:
        text_cols = [c for c in TEXT_COLS_FALLBACK if c in df.columns]

    # Normalize fallback_mode
    if fallback_mode not in {"row", "attribute", "auto"}:
        fallback_mode = "row"

    # ==========================
    # FALLBACK PATH (NO TEXT COLS)
    # ==========================
    if not text_cols:
        # Helper: Patch 1 – row-based fallback
        def _row_fallback() -> pd.DataFrame:
            out = df.copy()
            out["category_name"] = [f"AutoCategory_{i}" for i in range(len(df))]
            return out

        # Helper: Patch 2 – attribute sparsity fallback
        def _attribute_fallback() -> pd.DataFrame:
            # Define a local notion of "non-feature" columns
            non_feature_cols = {
                "id",
                "product_id",
                "supplier_name",
                "supplier_id",
                "created_at",
                "updated_at",
                "is_limited",
                "category_id",
                "category_name",
                "description_short",
                "description_middle",
                "description_long",
                "summary_short",
                "summary_long",
                "warranty",
                "on_market",
                "quality",
                "url_details",
                "url_manual",
                "url_pdf",
                "released_on",
                "end_of_life",
                "ean",
                "n_variants",
                "countries",
                "title",
                "model_name"
            }
            feature_cols = [c for c in df.columns if c not in non_feature_cols]

            if not feature_cols:
                # Nothing attribute-like; fall back to row-based scheme
                return _row_fallback()

            # Binary mask of which attributes are present
            X = (~df[feature_cols].isna()).astype(int).values

            n_rows = len(df)
            k = min(k_clusters, max(2, int(np.sqrt(n_rows))))
            mbk = MiniBatchKMeans(
                n_clusters=k,
                random_state=seed,
                batch_size=2048,
            )
            labels = mbk.fit_predict(X)

            out = df.copy()
            out["category_name"] = [f"AutoCat_{lab}" for lab in labels]
            return out

        # Decide which fallback(s) to use
        if fallback_mode == "row":
            return _row_fallback()
        elif fallback_mode == "attribute":
            return _attribute_fallback()
        else:  # "auto": try attribute first, then row as last resort
            try:
                return _attribute_fallback()
            except Exception:
                return _row_fallback()

    # ==========================
    # NORMAL TEXT-BASED PATH
    # ==========================
    combined = (
        df[text_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .map(clean_text)
    )

    # Sentence embeddings for each row
    model = SentenceTransformer("all-MiniLM-L6-v2")
    row_embeddings = model.encode(
        combined.tolist(),
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    n_rows = len(df)
    # Heuristic: k ~ sqrt(n_rows) but bounded by [2, k_clusters]
    k = min(k_clusters, max(2, int(np.sqrt(n_rows))))
    mbk = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=2048,
    )
    row_labels = mbk.fit_predict(row_embeddings)

    # Build a name for each cluster
    cluster_to_name: Dict[int, str] = {}
    for cid in range(k):
        idx = np.where(row_labels == cid)[0]
        if len(idx) == 0:
            cluster_to_name[cid] = "misc"
            continue

        if "product_name" in df.columns:
            sample_texts = df.iloc[idx]["product_name"].fillna("").astype(str).tolist()
        else:
            sample_texts = combined.iloc[idx].tolist()

        tfidf_label = tfidf_cluster_label(sample_texts, max_words=3)
        cluster_to_name[cid] = tfidf_label if tfidf_label.strip() else "misc"

    out = df.copy()
    out["category_name"] = [cluster_to_name[cid] for cid in row_labels]
    return out



# ----------------- Group-layer clustering ----------------- #

def group_layer_clustering(
    df: pd.DataFrame,
    n_clusters: int = 30,
) -> Tuple[Dict[int, List[str]], Dict[int, str]]:
    """
    Clusters unique category names into `n_clusters` Group-layer groups.

    Returns:
      cluster_dict: {cluster_id: [category_name, ...]}
      labels_auto:  {cluster_id: auto_label}
    """
    categories = df["category_name"].dropna().astype(str)
    categories = [c if c.strip() != "" else "Unknown" for c in categories]
    unique_categories = sorted(set(categories))

    # Embeddings for category names
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(unique_categories)

    # Hierarchical clustering
    Z = linkage(embeddings, method="ward")
    raw_clusters = fcluster(Z, t=n_clusters, criterion="maxclust")

    # Build cluster dict
    cluster_dict: Dict[int, List[str]] = {}
    for cid in sorted(set(raw_clusters)):
        cluster_dict[cid] = [
            category for category, label in zip(unique_categories, raw_clusters)
            if label == cid
        ]

    # Auto-label clusters
    labels_auto: Dict[int, str] = {}
    for cid, cats in cluster_dict.items():
        _, _, auto_label = compute_auto_name_for_category_list(cats)
        labels_auto[cid] = auto_label

    # Merge "misc" clusters only if they are a minority; if *all* clusters
    # are labeled 'misc', keep them separate so we don't collapse everything
    # into a single bucket.
    misc_cids = [
        cid for cid, lbl in labels_auto.items()
        if str(lbl).strip().lower() == "misc"
    ]

    if len(misc_cids) > 1 and len(misc_cids) < len(labels_auto):
        anchor = misc_cids[0]
        for other in misc_cids[1:]:
            cluster_dict[anchor].extend(cluster_dict[other])
            del cluster_dict[other]
            del labels_auto[other]
        labels_auto[anchor] = "misc"

    return cluster_dict, labels_auto



# ----------------- Parent-layer clustering ----------------- #

def parent_layer_clustering(
    group_labels: Dict[int, str],
    n_parent_clusters: int = 10,
) -> Tuple[Dict[int, List[str]], Dict[int, str]]:
    """
    Cluster the Group-layer cluster names into parent-layer groups.

    Args:
        group_labels: {group_cluster_id: group_cluster_name}
    Returns:
        parent_cluster_dict: {parent_cluster_id: [group_layer_name, ...]}
        parent_labels_auto:  {parent_cluster_id: auto_label}
    """
    # Keep deterministic ordering by cluster id
    cluster_ids = sorted(group_labels.keys())

    # 🔒 Guard 1: no groups at all → no parents
    if not cluster_ids:
        return {}, {}

    parent_categories = [group_labels[cid] for cid in cluster_ids]

    # 🔒 Guard 2: only one group → single parent, no clustering needed
    if len(parent_categories) == 1:
        only_name = parent_categories[0]
        parent_cluster_dict = {1: [only_name]}
        parent_labels_auto = {1: only_name}
        return parent_cluster_dict, parent_labels_auto

    # Normal embedding + hierarchical clustering path
    model = SentenceTransformer("all-MiniLM-L6-v2")
    parent_embeddings = model.encode(parent_categories)

    Z = linkage(parent_embeddings, method="ward")
    parent_clusters = fcluster(Z, t=n_parent_clusters, criterion="maxclust")

    parent_cluster_dict: Dict[int, List[str]] = {}
    for cid, lbl in zip(cluster_ids, parent_clusters):
        parent_cluster_dict.setdefault(lbl, []).append(group_labels[cid])

    parent_labels_auto: Dict[int, str] = {}
    for pid, names in parent_cluster_dict.items():
        _, _, auto_parent_label = compute_auto_name_for_category_list(names)
        parent_labels_auto[pid] = "/".join(names) if names else auto_parent_label

    return parent_cluster_dict, parent_labels_auto



# ----------------- Flatten for export ----------------- #

def flatten_to_table(
    df: pd.DataFrame,
    cluster_dict: Dict[int, List[str]],
    group_labels: Dict[int, str],
    parent_cluster_dict: Dict[int, List[str]],
    parent_labels: Dict[int, str],
) -> pd.DataFrame:
    """
    Produce a flat table suitable for CSV/Excel export:

    Columns:
        category_name
        group_cluster_id
        group_cluster_name
        parent_cluster_id
        parent_cluster_name
        (plus original row counts aggregated if desired)
    """
    # Map category_name -> first cluster id
    cat_to_group: Dict[str, int] = {}
    for cid, cats in cluster_dict.items():
        for c in cats:
            cat_to_group[c] = cid

    # Map Group-layer cluster name -> parent (id, name)
    groupname_to_parent: Dict[str, Tuple[Any, Any]] = {}
    for pid, names in parent_cluster_dict.items():
        for n in names:
            groupname_to_parent[n] = (pid, parent_labels.get(pid))

    rows = []
    for cat in sorted(set(df["category_name"].astype(str))):
        group_id = cat_to_group.get(cat)
        group_name = group_labels.get(group_id) if group_id is not None else None

        parent_id, parent_name = (None, None)
        if group_name is not None:
            parent_id, parent_name = groupname_to_parent.get(group_name, (None, None))

        rows.append(
            dict(
                category_name=cat,
                group_cluster_id=group_id,
                group_cluster_name=group_name,
                parent_cluster_id=parent_id,
                parent_cluster_name=parent_name,
            )
        )

    return pd.DataFrame(rows)

# ----------------- Convenience re-label helpers for UI ----------------- #

def relabel_group_layer(
    cluster_dict: Dict[int, List[str]]
) -> Dict[int, str]:
    """
    Recompute auto labels for all Group-layer clusters based on current members.
    Used after move/merge/split operations in the UI.
    """
    labels: Dict[int, str] = {}
    for cid, cats in cluster_dict.items():
        _, _, auto_label = compute_auto_name_for_category_list(cats)
        labels[cid] = auto_label
    return labels


def relabel_parent_layer(
    parent_cluster_dict: Dict[int, List[str]]
) -> Dict[int, str]:
    """
    Recompute parent auto labels based on current members.
    """
    labels: Dict[int, str] = {}
    for cid, names in parent_cluster_dict.items():
        _, _, auto_parent_label = compute_auto_name_for_category_list(names)
        labels[cid] = "/".join(names) if names else auto_parent_label
    return labels

