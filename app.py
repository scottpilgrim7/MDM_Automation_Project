# Packages needed: pandas, numpy, streamlit, scikit-learn, nltk, sentence_transformers, 
import io

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.preprocessing import StandardScaler  
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import clean_office_products

from product_hierarchy_core import (
    generate_missing_category_names,
    group_layer_clustering,
    parent_layer_clustering,
    flatten_to_table,
    relabel_group_layer,
    relabel_parent_layer,
)

@st.cache_data(show_spinner=False)
def run_data_cleaning(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Important: work on a copy so cache hashing works nicely
    return clean_office_products(raw_df.copy())


def _safe_rerun() -> None:
    """Utility to rerun the app in both old and new Streamlit versions."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()



# ==========================
# STREAMLIT PAGE CONFIG
# ==========================

st.set_page_config(page_title="Product Hierarchy Builder", layout="wide")

# ==========================
# 1. TITLE & DESCRIPTION
# ==========================

st.title("Product Hierarchy Builder")

st.markdown(
    """
This app builds a **multi-level product hierarchy** from a wide, sparse
office-products dataset:

1. **Group-layer**: clusters `category_name` using embeddings.
2. **Parent-layer**: clusters Group-layer names into broader themes.
3. **Subcluster-layer**: attribute-based subclusters *within each* category.
4. **Supplier-layer**: supplier-based groups *within each* subcluster.

The product hierarchy is organized from parent level to individual products in this order:
1. **Parent-layer**
2. **Group-layer**
3. **Category-layer** (original `category_name` from the dataset)
4. **Subcluster-layer**
5. **Supplier-layer**
6. **Individual products**

You can:
- Upload a CSV of office products
- Tune the number of Group & Parent clusters
- Interactively **inspect & edit** the Group and Parent layers
- Automatically build **Subcluster + Supplier** layers
- Engage with a rich UI to explore the full hierarchy
- Download an enriched CSV with all hierarchy columns
"""
)


# ==========================
# Subcluster & Supplier CONFIG
# ==========================

# Columns that are NOT useful for similarity / clustering
NON_FEATURE_COLS = {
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

# Thresholds for per-category sparsity filtering of attributes
MIN_NONNULL_FRAC = 0.02   # keep attributes present in at least 2% of rows in the category
MAX_NONNULL_FRAC = 0.95   # drop attributes that are basically always present

# Text columns to use for TF-IDF naming (only those that actually exist will be used)
TEXT_COLS_CANDIDATES = [
    "title",
    "product_name",
    "description_short",
    "description_medium",
    "description_long",
    "summary_short",
    "summary_long"
]

# Candidate supplier columns (we'll pick the first one that exists)
SUPPLIER_COLS_CANDIDATES = [
    "supplier_name",
    "supplier",
    "brand",
    "manufacturer",
    "supplier_id",
]

# Keywords that make attribute names more interesting / dimensional
DIMENSION_ATTR_KEYWORDS = [
    "width", "height", "length", "depth", "thickness",
    "weight", "size", "volume", "capacity",
    "diameter", "spine", "sheet", "gsm", "mm", "cm", "inch",
]


# ==========================
# Subcluster core helpers
# ==========================

def build_sparsity_matrix_for_category(cat_df: pd.DataFrame):
    """
    Stage 1: build a binary sparsity matrix for products within a single category.

    - Uses ALL feature-like columns (except NON_FEATURE_COLS)
    - Each column is 1 if the attribute is non-null for that product, 0 otherwise.
    - We do NOT drop very sparse columns here on purpose: we *want* the schema
      differences (which attributes exist) to drive the first-stage clustering.
    """
    feature_cols = [c for c in cat_df.columns if c not in NON_FEATURE_COLS]
    if not feature_cols:
        return None, []

    sub = cat_df[feature_cols]
    mask = (~sub.isna()).astype(int).values  # [n_products, n_features]
    return mask, feature_cols


def build_value_matrix_for_category(
    cat_df: pd.DataFrame,
    min_frac: float = MIN_NONNULL_FRAC,
    max_frac: float = MAX_NONNULL_FRAC,
):
    """
    Stage 2: build a value-based feature matrix for products within a single
    category (or within a sparsity cluster).

    - First applies per-column non-null fraction filter: keep attributes that
      are *not* extremely sparse and *not* always present.
    - Encodes:
        * numeric values (standard-scaled)
        * light one-hot encoding for categorical columns (values seen >= 2 times)

    Returns:
        X_values : 2D numpy array of features, or None if nothing usable.
        good_cols: list of attribute columns actually involved.
    """
    feature_cols = [c for c in cat_df.columns if c not in NON_FEATURE_COLS]
    if not feature_cols:
        return None, []

    sub = cat_df[feature_cols]

    # Per-category (or per sparsity-cluster) non-null fraction
    nn_frac = (~sub.isna()).mean(axis=0)

    # "Non-sparse" columns that are informative but not trivial
    good_cols = nn_frac[
        (nn_frac >= min_frac) & (nn_frac <= max_frac)
    ].index.tolist()

    if len(good_cols) == 0:
        # Fallback: keep anything with at least *some* values
        good_cols = nn_frac[nn_frac > 0].index.tolist()
        if len(good_cols) == 0:
            return None, []

    sub = sub[good_cols]

    # Numeric block
    num_cols = sub.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        num_vals = sub[num_cols].fillna(0.0).values
        num_scaled = StandardScaler().fit_transform(num_vals)
    else:
        num_scaled = None

    # Categorical block (light one-hot)
    cat_cols = sub.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        oh_frames = []
        for col in cat_cols:
            vc = sub[col].value_counts(dropna=True)
            common_vals = vc[vc >= 2].index.tolist()
            if not common_vals:
                continue
            oh = pd.get_dummies(
                sub[col].where(sub[col].isin(common_vals)),
                prefix=col,
            )
            oh_frames.append(oh)

        if oh_frames:
            cat_oh = pd.concat(oh_frames, axis=1).fillna(0).values
        else:
            cat_oh = None
    else:
        cat_oh = None

    if (num_scaled is None) and (cat_oh is None):
        return None, []

    parts = []
    if num_scaled is not None:
        parts.append(num_scaled)
    if cat_oh is not None:
        parts.append(cat_oh)

    X_values = np.hstack(parts)
    return X_values, good_cols


def cluster_products_within_category(
    cat_df: pd.DataFrame,
    random_state: int = 42,
) -> np.ndarray:
    """
    Two-stage clustering for products within a single (category_name):

    1. Build a binary "sparsity" matrix based on which attributes are present.
       Use SVD to get a low-dimensional representation, then KMeans on that.
    2. Optionally, refine with value-based matrix (currently not splitting further
       but this is where that logic would go).

    Returns:
        labels: integer cluster IDs for each row in cat_df (0..k-1).
    """
    mask, feature_cols = build_sparsity_matrix_for_category(cat_df)
    if mask is None or mask.shape[1] == 0:
        # No usable features → everything in one cluster
        return np.zeros(len(cat_df), dtype=int)

    n_samples, n_features = mask.shape

    # If there is only one product in this category, don't try to cluster
    if n_samples <= 1:
        return np.zeros(n_samples, dtype=int)

    # Heuristic: sqrt of number of rows, capped between 2 and 8
    k = int(np.clip(np.sqrt(n_samples), 2, 8))

    # Safety: KMeans needs n_samples >= n_clusters
    if k > n_samples:
        k = n_samples

    # If we ended up with k == 1, just return a single cluster
    if k == 1:
        return np.zeros(n_samples, dtype=int)

    # Dimensionality reduction for sparsity matrix
    n_components = min(10, k * 2, min(n_samples, n_features))
    if n_components < 2:
        # Not enough structure for SVD; use the raw mask
        svd_input = mask
    else:
        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        svd_input = svd.fit_transform(mask)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(svd_input)

    return labels






def build_text_series(df_cat: pd.DataFrame) -> pd.Series:
    """
    For a given category DataFrame, build a single text string per row
    by concatenating available text columns.
    """
    available_text_cols = [c for c in TEXT_COLS_CANDIDATES if c in df_cat.columns]
    if not available_text_cols:
        return pd.Series([""] * len(df_cat), index=df_cat.index)

    text = (
        df_cat[available_text_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )
    return text


def clean_tfidf_tokens(tokens, max_tokens=3):
    """
    Clean TF-IDF tokens:
      - remove pure numbers
      - remove very short tokens
      - remove generic unit-only tokens ('mm', 'cm', etc.)
      - normalize casing (A4, Polypropylene, etc.)
    """
    import re as _re

    cleaned = []
    for t in tokens:
        t = t.strip()
        if not t:
            continue

        # Skip pure numbers (e.g. "210", "16", "22")
        if _re.fullmatch(r"\d+(\.\d+)?", t):
            continue

        # Skip very short junk (1–2 chars) unless alphanumeric code
        if len(t) <= 2 and not _re.fullmatch(r"[a-zA-Z]\d+", t):
            continue

        # Skip bare unit tokens
        if t.lower() in {"mm", "cm", "inch", "inches"}:
            continue

        # Normalize casing:
        #   - if looks like A4 / B5 style code: uppercase
        #   - else: Title-case
        if _re.fullmatch(r"[a-zA-Z]\d+", t) or _re.fullmatch(r"[a-zA-Z]\d\d", t):
            t_fmt = t.upper()
        else:
            t_fmt = t.lower().capitalize()

        cleaned.append(t_fmt)

        if len(cleaned) >= max_tokens:
            break

    return cleaned


def prettify_attr_name(attr: str) -> str:
    """
    Turn a raw column name into something nicer:
      'Master (outer) case width' -> 'Master (Outer) Case Width'
      'spine_width_mm'            -> 'Spine Width'
    """
    import re as _re

    # Normalize whitespace and underscores
    attr = attr.replace("_", " ").strip()
    attr = _re.sub(r"\s+", " ", attr)

    # Drop bare unit tokens from the name; they will be added to the value instead
    unit_tokens = {"mm", "cm", "inch", "in", "gsm"}
    tokens = [t for t in attr.split(" ") if t.lower() not in unit_tokens]

    if not tokens:
        return attr.title()

    return " ".join(tokens).title()


def prettify_attr_value(attr: str, value) -> str:
    """
    Format an attribute value nicely, adding units if implied by the column name.

    Examples
    --------
    attr='spine_width_mm', value=22   -> '22 mm'
    attr='sheet_weight_gsm', value=80 -> '80 gsm'
    """
    if pd.isna(value):
        return ""

    # Base formatting
    if isinstance(value, (int, float, np.number)):
        # Avoid trailing .0 for integers
        val_str = f"{value:g}"
    else:
        val_str = str(value).strip()

    attr_lower = attr.lower()

    # Unit heuristics based on column name
    if attr_lower.endswith("_mm") or " mm" in attr_lower:
        return f"{val_str} mm"
    if attr_lower.endswith("_cm") or " cm" in attr_lower:
        return f"{val_str} cm"
    if attr_lower.endswith("_inch") or attr_lower.endswith("_in") or " inch" in attr_lower:
        return f"{val_str} in"
    if "gsm" in attr_lower:
        return f"{val_str} gsm"

    # Friendlier booleans
    if isinstance(value, bool):
        return "Yes" if value else "No"

    return val_str




def prioritize_attr_tokens(attr_tokens, max_tokens=3):
    """
    Reorder attribute tokens so ones with dimensional keywords come first,
    then prettify and truncate.
    """
    if not attr_tokens:
        return []

    def score(attr_name: str) -> int:
        name_lower = attr_name.lower()
        for kw in DIMENSION_ATTR_KEYWORDS:
            if kw in name_lower:
                return 0  # best
        return 1       # lower priority

    sorted_tokens = sorted(attr_tokens, key=lambda x: (score(x), attr_tokens.index(x)))
    prettified = [prettify_attr_name(a) for a in sorted_tokens]
    return prettified[:max_tokens]


def make_subcluster_names_tfidf(
    df,
    top_k_terms: int = 6,   # (unused now, left for signature compatibility)
    attribute_backup: bool = True,
    feature_min_frac: float = MIN_NONNULL_FRAC,
    feature_max_frac: float = MAX_NONNULL_FRAC,
):
    """
    Generate human-readable names for each (category_name, category_subcluster)
    using *attribute values* instead of TF-IDF text.

    For each (category, subcluster), we:
      - Look at non-metadata columns (attributes)
      - Pick attributes that are present for most rows in the subcluster
      - Take the most common value per attribute
      - Build names like:
          "Binding Covers – Size: A4 / Spine Width: 22 mm / Colour: Clear (37 products)"
    """
    df = df.copy()

    if "category_subcluster" not in df.columns:
        raise ValueError("DataFrame must contain 'category_subcluster' column.")

    cluster_name_map = {}

    # We'll exclude these columns from naming; everything else is a candidate attribute
    excluded_cols = set(NON_FEATURE_COLS) | {"category_subcluster"}

    for cat, df_cat in df.groupby("category_name"):
        for sub_id, df_cluster in df_cat.groupby("category_subcluster"):
            n_products = len(df_cluster)

            # Candidate attribute columns for THIS subcluster
            feature_cols = [
                c for c in df_cluster.columns
                if c not in excluded_cols
            ]
            if not feature_cols:
                name = f"{cat} – Misc subgroup {sub_id} ({n_products} products)"
                cluster_name_map[(cat, sub_id)] = name
                continue

            sub = df_cluster[feature_cols]

            # Non-null fraction within this subcluster
            nn_frac = (~sub.isna()).mean(axis=0)

            # Prefer attributes present for "most" rows but not literally everyone,
            # so they're distinctive but not super sparse.
            # Use the same non-null thresholds as the clustering step.
            candidate_cols = nn_frac[
                (nn_frac >= feature_min_frac) & (nn_frac <= feature_max_frac)
            ].index.tolist()



            attr_parts = []

            for col in candidate_cols:
                col_series = sub[col].dropna().astype(str)
                if col_series.empty:
                    continue

                # Most common value in this attribute within the subcluster
                mode_vals = col_series.mode()
                mode_val = mode_vals.iloc[0] if not mode_vals.empty else col_series.iloc[0]

                # How dominant is this value in the cluster?
                purity = (col_series == mode_val).mean()

                PURITY_THRESHOLD = 0.7  # tweak 0.6–0.9 based on how strict you want it

                if purity >= PURITY_THRESHOLD:
                    # Strong enough to claim explicitly
                    val_str = prettify_attr_value(col, mode_val)
                    pretty_attr = prettify_attr_name(col)
                    if val_str:
                        attr_parts.append(f"{pretty_attr}: {val_str}")
                    else:
                        attr_parts.append(pretty_attr)
                else:
                     # Either skip or mark as mixed; here we mark as Mixed
                    pretty_attr = prettify_attr_name(col)
                    attr_parts.append(f"{pretty_attr}: Mixed")




                if len(attr_parts) >= 3:
                    break

            if attr_parts:
                main_part = " / ".join(attr_parts)
                name = f"{cat} – {main_part} ({n_products} products)"
            else:
                name = f"{cat} – Misc subgroup {sub_id} ({n_products} products)"

            cluster_name_map[(cat, sub_id)] = name

    # Attach names back onto df
    name_series = []
    for idx, row in df.iterrows():
        key = (row["category_name"], row["category_subcluster"])
        name_series.append(
            cluster_name_map.get(
                key,
                f"{row['category_name']} – Misc subgroup {row['category_subcluster']}",
            )
        )

    df["category_subcluster_name"] = name_series
    return cluster_name_map, df



def assign_all_subclusters(df, random_state: int = 42):
    """
    For every category_name in df, run attribute-based clustering inside that
    category and assign integer subcluster IDs in a new column
    'category_subcluster'.

    If the input does not have a usable `category_name` column, we will try
    to synthesize one using `generate_missing_category_names` with the same
    fallback logic you use for the Group/Parent layer.
    """
    # Ensure we have a usable category_name
    needs_category = (
        "category_name" not in df.columns
        or df["category_name"].fillna("").astype(str).str.strip().eq("").all()
    )

    if needs_category:
        try:
            # Use your new robust generator with auto fallback
            df = generate_missing_category_names(df, fallback_mode="auto")
        except TypeError:
            # In case you're still using an older version without fallback_mode
            df = generate_missing_category_names(df)

    df = df.copy()
    if "category_name" not in df.columns:
        # Absolute last-resort safety (shouldn't happen with the above)
        df["category_name"] = [f"AutoCategory_{i}" for i in range(len(df))]

    df["category_subcluster"] = -1

    for cat, cat_df in df.groupby("category_name"):
        labels = cluster_products_within_category(cat_df, random_state=random_state)
        df.loc[cat_df.index, "category_subcluster"] = labels

    return df



def pick_supplier_series(df: pd.DataFrame) -> pd.Series:
    """
    Pick the best available supplier-like column and return it as a string Series.
    """
    for col in SUPPLIER_COLS_CANDIDATES:
        if col in df.columns:
            s = df[col].fillna("Unknown").astype(str)
            return s
    raise ValueError(
        f"None of the supplier columns {SUPPLIER_COLS_CANDIDATES} "
        "were found in the DataFrame."
    )


def assign_supplier_subclusters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each (category_name, category_subcluster), group products by supplier
    into a deeper layer: supplier_subcluster.

    - supplier_subcluster is an integer 0..k-1 for each (category_name, category_subcluster)
    - supplier_subcluster_name is the supplier string (e.g. supplier_name / brand)

    If the DataFrame does not contain any of the expected supplier columns,
    we *skip* the supplier layer and just add a single dummy cluster
    ("No supplier info") for all rows. This effectively omits supplier
    segmentation while keeping the rest of the app logic working.
    """
    df = df.copy()

    if "category_name" not in df.columns or "category_subcluster" not in df.columns:
        raise ValueError("DataFrame must contain 'category_name' and 'category_subcluster'.")

    # ----- NEW: check if there are any supplier-like columns at all -----
    has_supplier_cols = any(col in df.columns for col in SUPPLIER_COLS_CANDIDATES)

    if not has_supplier_cols:
        # No supplier information in this dataset → treat as "no supplier layer".
        # We still add columns so later groupby/UI code doesn't break, but all
        # rows share a single dummy supplier bucket.
        df["supplier_subcluster"] = 0
        df["supplier_subcluster_name"] = "No supplier info"
        return df

    # ----- Normal path when supplier columns DO exist -----
    supplier_series = pick_supplier_series(df)
    df["__supplier_str"] = supplier_series

    df["supplier_subcluster"] = -1
    df["supplier_subcluster_name"] = ""

    # group by category + category_subcluster first
    for (cat, sub_id), group in df.groupby(["category_name", "category_subcluster"]):
        sup_vals = group["__supplier_str"]
        unique_suppliers = sorted(sup_vals.unique())
        mapping = {s: idx for idx, s in enumerate(unique_suppliers)}

        df.loc[group.index, "supplier_subcluster"] = sup_vals.map(mapping)
        df.loc[group.index, "supplier_subcluster_name"] = sup_vals

    # cleanup temp col
    df = df.drop(columns=["__supplier_str"])

    return df


# ==========================
# 2. FILE UPLOAD
# ==========================

uploaded_file = st.file_uploader("Upload office_products.csv", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    st.subheader("1a. Raw input data preview")
    st.dataframe(raw_df.head())

    # Let user choose whether to apply cleaning (usually True)
    apply_cleaning = st.checkbox(
        "Apply numeric/unit preprocessing to dataset",
        value=True,
        help="Parses numeric strings, extracts units, and cleans list-like fields."
    )

    if apply_cleaning:
        with st.spinner("Cleaning data (numbers, units, list-like fields)..."):
            df = run_data_cleaning(raw_df)
        st.success("Data cleaning complete.")
        st.subheader("1b. Cleaned data preview")
        st.dataframe(df.head())
    else:
        df = raw_df

    # Keep the chosen version in session_state for all later steps
    st.session_state.raw_df = raw_df
    st.session_state.df = df


    #st.subheader("1. Input data preview")
    #st.dataframe(df.head())

    # ---- 2. Parameters ----
    st.subheader("2. Clustering parameters (Group & Parent)")

    col1, col2 = st.columns(2)
    with col1:
        n_group = st.number_input(
            "Number of Group-layer clusters",
            min_value=20,
            max_value=30,
            value=30,
            step=1,
        )
    with col2:
        n_parent = st.number_input(
            "Number of parent-layer clusters",
            min_value=8,
            max_value=12,
            value=10,
            step=1,
        )

    if st.button("Run Group / Parent clustering"):
        with st.spinner("Running embeddings and clustering for Group & Parent layers..."):
            # Ensure category_name
            if (
                "category_name" not in df.columns
                or df["category_name"].fillna("").astype(str).str.strip().eq("").all()
            ):
                df = generate_missing_category_names(df, fallback_mode="auto")

            cluster_dict, group_labels = group_layer_clustering(
                df, n_clusters=int(n_group)
            )
            parent_cluster_dict, parent_labels = parent_layer_clustering(
                group_labels, n_parent_clusters=int(n_parent)
            )

            # Store in session_state so we can edit later
            st.session_state.df = df
            st.session_state.cluster_dict = cluster_dict
            st.session_state.group_labels = group_labels
            st.session_state.parent_cluster_dict = parent_cluster_dict
            st.session_state.parent_labels = parent_labels

        st.success("Group & Parent clustering complete! Scroll down to inspect/edit clusters.")

# ==========================
# 3. GROUP LAYER UI
# ==========================

if "cluster_dict" in st.session_state:
    df = st.session_state.df
    cluster_dict = st.session_state.cluster_dict
    group_labels = st.session_state.group_labels
    parent_cluster_dict = st.session_state.parent_cluster_dict
    parent_labels = st.session_state.parent_labels

    # ---------- Group-layer VIEW ---------- #
    st.markdown("---")
    st.subheader("3. Group-layer clusters")

    # Build table of Group-layer assignments
    group_rows = []
    for cid, cats in cluster_dict.items():
        for c in cats:
            group_rows.append(
                dict(
                    group_cluster_id=cid,
                    group_cluster_name=group_labels.get(cid),
                    category_name=c,
                )
            )
    df_group = pd.DataFrame(group_rows)
    if not df_group.empty:
        df_group = df_group.sort_values(["group_cluster_id", "category_name"])
    st.dataframe(df_group)

    # ---------- Group-layer EDIT TABS ---------- #
    st.markdown("### Edit Group-layer clusters")

    tab_move, tab_merge, tab_split, tab_rename = st.tabs(
        ["Move category", "Merge clusters", "Split cluster", "Rename cluster"]
    )

    # --- MOVE CATEGORY --- #
    with tab_move:
        st.markdown(
            "Move a **single category** from one Group-layer cluster to another."
        )

        move_cat = st.text_input("Category name to move (exact match)")
        source_id = st.number_input(
            "Source cluster ID", min_value=1, step=1, value=1, key="src_id"
        )
        dest_id = st.number_input(
            "Destination cluster ID", min_value=1, step=1, value=1, key="dst_id"
        )

        if st.button("Apply move", key="move_btn"):
            source_id = int(source_id)
            dest_id = int(dest_id)
            if (
                source_id in cluster_dict
                and dest_id in cluster_dict
                and move_cat in cluster_dict[source_id]
            ):
                cluster_dict[source_id].remove(move_cat)
                cluster_dict[dest_id].append(move_cat)

                # Relabel both layers
                group_labels = relabel_group_layer(cluster_dict)
                parent_cluster_dict, parent_labels = parent_layer_clustering(
                    group_labels, n_parent_clusters=len(parent_cluster_dict)
                )

                st.session_state.cluster_dict = cluster_dict
                st.session_state.group_labels = group_labels
                st.session_state.parent_cluster_dict = parent_cluster_dict
                st.session_state.parent_labels = parent_labels

                st.success(f"Moved '{move_cat}' from {source_id} → {dest_id}.")
                _safe_rerun()

            else:
                st.error(
                    "Check that the source/destination IDs and category name are correct."
                )

    # --- MERGE CLUSTERS --- #
    with tab_merge:
        st.markdown("Merge one cluster **into** another.")

        target_id = st.number_input(
            "Target cluster ID (keep this one)",
            min_value=1,
            step=1,
            value=1,
            key="merge_target_id",
        )
        merge_id = st.number_input(
            "Cluster ID to merge into target",
            min_value=1,
            step=1,
            value=2,
            key="merge_id",
        )

        if st.button("Apply merge", key="merge_btn"):
            target_id = int(target_id)
            merge_id = int(merge_id)
            if (
                target_id in cluster_dict
                and merge_id in cluster_dict
                and target_id != merge_id
            ):
                cluster_dict[target_id].extend(cluster_dict[merge_id])
                del cluster_dict[merge_id]
                if merge_id in group_labels:
                    del group_labels[merge_id]

                # Relabel and recompute parent layer
                group_labels = relabel_group_layer(cluster_dict)
                parent_cluster_dict, parent_labels = parent_layer_clustering(
                    group_labels, n_parent_clusters=len(parent_cluster_dict)
                )

                st.session_state.cluster_dict = cluster_dict
                st.session_state.group_labels = group_labels
                st.session_state.parent_cluster_dict = parent_cluster_dict
                st.session_state.parent_labels = parent_labels

                st.success(f"Merged cluster {merge_id} into {target_id}.")
                _safe_rerun()

            else:
                st.error("Invalid cluster IDs.")

    # --- SPLIT CLUSTER --- #
    with tab_split:
        st.markdown(
            "Split a Group-layer cluster into two: select categories to move into a **new** cluster."
        )

        if cluster_dict:
            all_cids = sorted(cluster_dict.keys())
            split_cid = st.selectbox(
                "Cluster ID to split", all_cids, index=0, key="split_cid"
            )
            members = sorted(cluster_dict.get(split_cid, []))
            selected = st.multiselect(
                "Categories to move into a NEW cluster",
                members,
                key="split_members",
            )

            if st.button("Apply split", key="split_btn"):
                if not selected:
                    st.error("Select at least one category to move.")
                elif len(members) == len(selected):
                    st.error("Cannot move all items; at least one must remain.")
                else:
                    new_cid = max(cluster_dict.keys()) + 1
                    cluster_dict[new_cid] = []

                    for cat in selected:
                        cluster_dict[split_cid].remove(cat)
                        cluster_dict[new_cid].append(cat)

                    # Relabel and recompute parent layer
                    group_labels = relabel_group_layer(cluster_dict)
                    parent_cluster_dict, parent_labels = parent_layer_clustering(
                        group_labels, n_parent_clusters=len(parent_cluster_dict)
                    )

                    st.session_state.cluster_dict = cluster_dict
                    st.session_state.group_labels = group_labels
                    st.session_state.parent_cluster_dict = parent_cluster_dict
                    st.session_state.parent_labels = parent_labels

                    st.success(
                        f"Created new cluster {new_cid} with {len(cluster_dict[new_cid])} categories."
                    )
                    _safe_rerun()

        else:
            st.info("No clusters available to split.")

    # --- RENAME CLUSTER --- #
    with tab_rename:
        st.markdown("Rename a Group-layer cluster.")

        if cluster_dict:
            all_cids = sorted(cluster_dict.keys())
            rename_cid = st.selectbox(
                "Cluster ID to rename", all_cids, index=0, key="rename_cid"
            )
            current_name = group_labels.get(rename_cid, "")
            st.write(f"Current name: **{current_name}**")

            new_name = st.text_input("New name", value=current_name or "")
            if st.button("Apply rename", key="rename_btn"):
                if new_name.strip():
                    group_labels[rename_cid] = new_name.strip()
                    st.session_state.group_labels = group_labels
                    st.success(f"Cluster {rename_cid} renamed to '{new_name.strip()}'.")
                    _safe_rerun()
                else:
                    st.error("Name cannot be empty.")
        else:
            st.info("No clusters available to rename.")


# ==========================
# 4. PARENT LAYER UI
# ==========================

    st.markdown("---")
    st.subheader("4. Parent-layer clusters")

    parent_rows = []
    for pid, names in parent_cluster_dict.items():
        for n in names:
            parent_rows.append(
                dict(
                    parent_cluster_id=pid,
                    parent_cluster_name=parent_labels.get(pid),
                    group_layer_name=n,
                )
            )
    df_parent = pd.DataFrame(parent_rows)
    if not df_parent.empty:
        df_parent = df_parent.sort_values(["parent_cluster_id", "group_layer_name"])
    st.dataframe(df_parent)

    st.markdown("### Edit parent-layer clusters")

    ptab_move, ptab_merge, ptab_split, ptab_rename = st.tabs(
        ["Move Group-layer name", "Merge parents", "Split parent", "Rename parent"]
    )

    # --- MOVE Group-layer NAME BETWEEN PARENTS --- #
    with ptab_move:
        st.markdown("Move a **Group-layer cluster name** from one parent to another.")

        all_group_names = sorted({row["group_layer_name"] for row in parent_rows}) if parent_rows else []
        move_name = st.selectbox(
            "Group-layer name to move", all_group_names, key="pmove_name"
        )

        dest_pid = st.number_input(
            "Destination parent cluster ID",
            min_value=1,
            step=1,
            value=1,
            key="pdest_pid",
        )

        if st.button("Apply parent move", key="pmove_btn"):
            dest_pid = int(dest_pid)

            # Find current parent
            source_pid = None
            for pid, names in parent_cluster_dict.items():
                if move_name in names:
                    source_pid = pid
                    break

            if source_pid is None:
                st.error("Could not find the source parent for that name.")
            else:
                if dest_pid not in parent_cluster_dict:
                    parent_cluster_dict[dest_pid] = []

                parent_cluster_dict[source_pid].remove(move_name)
                parent_cluster_dict[dest_pid].append(move_name)

                if len(parent_cluster_dict[source_pid]) == 0:
                    del parent_cluster_dict[source_pid]
                    if source_pid in parent_labels:
                        del parent_labels[source_pid]

                parent_labels = relabel_parent_layer(parent_cluster_dict)

                st.session_state.parent_cluster_dict = parent_cluster_dict
                st.session_state.parent_labels = parent_labels

                st.success(f"Moved '{move_name}' from parent {source_pid} → {dest_pid}.")
                _safe_rerun()

    # --- MERGE PARENTS --- #
    with ptab_merge:
        st.markdown("Merge one parent **into** another.")

        target_pid = st.number_input(
            "Target parent ID (keep this one)",
            min_value=1,
            step=1,
            value=1,
            key="ptarget_pid",
        )
        merge_pid = st.number_input(
            "Parent ID to merge into target",
            min_value=1,
            step=1,
            value=2,
            key="pmerge_pid",
        )

        if st.button("Apply parent merge", key="pmerge_btn"):
            target_pid = int(target_pid)
            merge_pid = int(merge_pid)

            if (
                target_pid in parent_cluster_dict
                and merge_pid in parent_cluster_dict
                and target_pid != merge_pid
            ):
                parent_cluster_dict[target_pid].extend(parent_cluster_dict[merge_pid])
                del parent_cluster_dict[merge_pid]
                if merge_pid in parent_labels:
                    del parent_labels[merge_pid]

                parent_labels = relabel_parent_layer(parent_cluster_dict)

                st.session_state.parent_cluster_dict = parent_cluster_dict
                st.session_state.parent_labels = parent_labels

                st.success(f"Merged parent {merge_pid} into {target_pid}.")
                _safe_rerun()
            else:
                st.error("Invalid parent IDs.")

    # --- SPLIT PARENT CLUSTER --- #
    with ptab_split:
        st.markdown(
            "Split a parent cluster: move selected Group-layer names into a **new** parent."
        )

        if parent_cluster_dict:
            all_pids = sorted(parent_cluster_dict.keys())
            split_pid = st.selectbox(
                "Parent ID to split", all_pids, index=0, key="psplit_pid"
            )
            members = sorted(parent_cluster_dict.get(split_pid, []))
            selected = st.multiselect(
                "Group-layer names to move into a NEW parent",
                members,
                key="psplit_members",
            )

            if st.button("Apply parent split", key="psplit_btn"):
                if not selected:
                    st.error("Select at least one name to move.")
                elif len(members) == len(selected):
                    st.error("Cannot move all items; at least one must remain.")
                else:
                    new_pid = max(parent_cluster_dict.keys()) + 1
                    parent_cluster_dict[new_pid] = []

                    for name in selected:
                        parent_cluster_dict[split_pid].remove(name)
                        parent_cluster_dict[new_pid].append(name)

                    if len(parent_cluster_dict[split_pid]) == 0:
                        del parent_cluster_dict[split_pid]
                        if split_pid in parent_labels:
                            del parent_labels[split_pid]

                    parent_labels = relabel_parent_layer(parent_cluster_dict)

                    st.session_state.parent_cluster_dict = parent_cluster_dict
                    st.session_state.parent_labels = parent_labels

                    st.success(
                        f"Created new parent {new_pid} with {len(parent_cluster_dict[new_pid])} members."
                    )
                    _safe_rerun()
        else:
            st.info("No parent clusters available to split.")

    # --- RENAME PARENT CLUSTER --- #
    with ptab_rename:
        st.markdown("Rename a parent cluster.")

        if parent_cluster_dict:
            all_pids = sorted(parent_cluster_dict.keys())
            rename_pid = st.selectbox(
                "Parent ID to rename", all_pids, index=0, key="prename_pid"
            )
            current_pname = parent_labels.get(rename_pid, "")
            st.write(f"Current name: **{current_pname}**")

            new_pname = st.text_input(
                "New parent name", value=current_pname or "", key="pnew_name"
            )
            if st.button("Apply parent rename", key="prename_btn"):
                if new_pname.strip():
                    parent_labels[rename_pid] = new_pname.strip()
                    st.session_state.parent_labels = parent_labels
                    st.success(
                        f"Parent {rename_pid} renamed to '{new_pname.strip()}'."
                    )
                    _safe_rerun()
                else:
                    st.error("Name cannot be empty.")
        else:
            st.info("No parent clusters available to rename.")

    # # ---------- EXPORT (GROUP + PARENT) ---------- #
    # st.markdown("---")
    # st.subheader("5. Export Group/Parent hierarchy")

    # if st.button("Generate flat table for Group/Parent export"):
    #     flat_df = flatten_to_table(
    #         df, cluster_dict, group_labels, parent_cluster_dict, parent_labels
    #     )
    #     st.dataframe(flat_df.head())

    #     csv_buf = io.StringIO()
    #     flat_df.to_csv(csv_buf, index=False)
    #     st.download_button(
    #         label="Download Group/Parent hierarchy CSV",
    #         data=csv_buf.getvalue(),
    #         file_name="product_hierarchy_group_parent.csv",
    #         mime="text/csv",
    #     )

    # ==========================
    # 5. SUBCLUSTER + SUPPLIER UI
    # ==========================

    st.markdown("---")
    st.subheader("5. Subcluster + Supplier layers")

    st.markdown(
        """
**This step is automatic (no validation):**

- Clusters products *within each* `category_name` using sparse attributes.
- Names each `(category_name, category_subcluster)` using cleaned TF-IDF + attributes.
- Inside each subcluster, groups rows by **supplier**.

It produces the columns:
- `category_subcluster`
- `category_subcluster_name`
- `supplier_subcluster`
- `supplier_subcluster_name`
"""
    )

    if st.button("Run Subcluster + Supplier Layer"):
        with st.spinner("Running attribute-based subclustering and supplier grouping..."):
            df_sub = df.copy()

            # Step 1: attribute-based subclusters inside each category
            df_sub = assign_all_subclusters(df_sub, random_state=42)

            # Step 2: TF-IDF + attributes naming for category_subclusters
            cluster_name_map, df_sub = make_subcluster_names_tfidf(df_sub)

            # Step 3: supplier-based subclusters
            df_sub = assign_supplier_subclusters(df_sub)

            st.session_state.df_with_subclusters = df_sub

        st.success("Subcluster + Supplier layer complete! See summary below.")

    # ---------- VIEW / FILTER / DOWNLOAD SUBCLUSTER RESULTS ----------
    if "df_with_subclusters" in st.session_state:
        df_sub = st.session_state.df_with_subclusters

        # 1) One row per (category, subcluster)
        st.markdown("### Subcluster summary (one row per subcluster)")

        subcluster_summary = (
            df_sub
            .groupby(["category_name", "category_subcluster", "category_subcluster_name"])
            .size()
            .reset_index(name="product_count")
            .sort_values(["category_name", "category_subcluster"])
        )

        st.dataframe(subcluster_summary.head(200))

        # 2) One row per (category, subcluster, supplier)
        st.markdown("### Supplier breakdown per subcluster (one row per supplier)")

        supplier_summary = (
            df_sub
            .groupby(
                [
                    "category_name",
                    "category_subcluster",
                    "category_subcluster_name",
                    "supplier_subcluster",
                    "supplier_subcluster_name",
                ]
            )
            .size()
            .reset_index(name="product_count")
            .sort_values(
                ["category_name", "category_subcluster", "supplier_subcluster"]
            )
        )

        st.dataframe(supplier_summary.head(200))

        # 3) Simple filtered view on the supplier_summary
        st.markdown("### Filtered view (supplier-level)")

        col_a, col_b = st.columns(2)
        with col_a:
            cat_filter = st.selectbox(
                "Filter by category_name",
                options=["(All)"] + sorted(df_sub["category_name"].astype(str).unique().tolist()),
                index=0,
            )
        with col_b:
            subname_filter = st.text_input(
                "Filter by text in subcluster name (optional)",
                value="",
            )

        filtered = supplier_summary.copy()
        if cat_filter != "(All)":
            filtered = filtered[filtered["category_name"].astype(str) == cat_filter]
        if subname_filter.strip():
            filtered = filtered[
                filtered["category_subcluster_name"]
                .fillna("")
                .astype(str)
                .str.contains(subname_filter, case=False, na=False)
            ]

        st.dataframe(filtered.head(200))

#     # ==========================
#     # 6. Interactive hierarchy browser (file-system style)
#     # ==========================

#     st.markdown("---")
#     st.subheader("6. Interactive hierarchy browser (file-system style)")

#     st.markdown(
#         """
# Browse the entire hierarchy like a folder tree:

# - **Parent** folders at the top level  
# - Inside each parent: **Group** folders  
# - Inside each group: **Category** folders  
# - Inside each category: **Subcluster** folders  
# - Inside each subcluster: **Supplier** folders  
# - Inside each supplier: **products as files**
# """
#     )

#     if "df_with_subclusters" not in st.session_state:
#         st.info("Run the Subcluster + Supplier layer above to enable the full hierarchy browser.")
#     else:
#         df_sub = st.session_state.df_with_subclusters

#         # Map Group-layer names back to their cluster IDs
#         # parent_cluster_dict uses Group-layer *names*, while cluster_dict uses IDs.
#         group_name_to_id = {name: cid for cid, name in group_labels.items()}

#         # Try to find a nice "product name" column for the leaf-level display
#         product_name_col = None
#         for cand in ["product_name", "name", "title"]:
#             if cand in df_sub.columns:
#                 product_name_col = cand
#                 break

#         # Top level: Parent clusters
#         for parent_id in sorted(parent_cluster_dict.keys()):
#             parent_name = parent_labels.get(parent_id, f"Parent {parent_id}")
#             parent_label = f"📁 Parent {parent_id}: {parent_name}"
#             with st.expander(parent_label, expanded=False):
#                 group_names = parent_cluster_dict.get(parent_id, [])

#                 # Second level: Group clusters in this parent
#                 for gname in sorted(group_names):
#                     gid = group_name_to_id.get(gname)
#                     if gid is None:
#                         # In case of any mismatch between group_labels and parent_cluster_dict
#                         continue

#                     cats_in_group = cluster_dict.get(gid, [])
#                     group_label = f"📂 Group {gid}: {gname} ({len(cats_in_group)} categories)"
#                     with st.expander(group_label, expanded=False):

#                         # Third level: categories in this group
#                         for cat in sorted(cats_in_group):
#                             df_cat = df_sub[df_sub["category_name"] == cat]
#                             n_in_cat = len(df_cat)
#                             cat_label = f"📁 Category: {cat} ({n_in_cat} products)"
#                             with st.expander(cat_label, expanded=False):

#                                 if n_in_cat == 0:
#                                     st.write("_No rows for this category in df_with_subclusters._")
#                                     continue

#                                 # Fourth level: subclusters within this category
#                                 for sub_id, df_sc in df_cat.groupby("category_subcluster"):
#                                     sc_name = df_sc["category_subcluster_name"].iloc[0]
#                                     sc_count = len(df_sc)
#                                     sc_label = f"📁 Subcluster {sub_id}: {sc_name} ({sc_count} products)"
#                                     with st.expander(sc_label, expanded=False):

#                                         # Fifth level: supplier clusters within this subcluster
#                                         for sup_id, df_sup in df_sc.groupby("supplier_subcluster"):
#                                             sup_name = df_sup["supplier_subcluster_name"].iloc[0]
#                                             sup_count = len(df_sup)
#                                             sup_label = f"📁 Supplier {sup_id}: {sup_name} ({sup_count} products)"
#                                             with st.expander(sup_label, expanded=False):

#                                                 # Leaf: products as "files"
#                                                 if product_name_col:
#                                                     st.write("📄 Files (products):")
#                                                     st.dataframe(
#                                                         df_sup[[product_name_col]]
#                                                         .reset_index(drop=True)
#                                                         .rename(columns={product_name_col: "product_name"})
#                                                     )
#                                                 else:
#                                                     st.write("📄 Files (full product rows):")
#                                                     st.dataframe(
#                                                         df_sup.reset_index(drop=True)
#                                                     )
    # # ==========================
    # # 6. Interactive hierarchy browser (drilldown style)
    # # ==========================

    # st.markdown("---")
    # st.subheader("6. Interactive hierarchy browser (drilldown)")

    # if "df_with_subclusters" not in st.session_state:
    #     st.info("Run the Subcluster + Supplier layer above to enable the full hierarchy browser.")
    # else:
    #     df_sub = st.session_state.df_with_subclusters

    #     # Pull cluster info from session_state
    #     cluster_dict = st.session_state.get("cluster_dict", {})
    #     group_labels = st.session_state.get("group_labels", {})
    #     parent_cluster_dict = st.session_state.get("parent_cluster_dict", {})
    #     parent_labels = st.session_state.get("parent_labels", {})

    #     if not parent_cluster_dict or not cluster_dict:
    #         st.warning(
    #             "Parent / Group cluster info not found in session state. "
    #             "Run the Group / Parent clustering section above."
    #         )
    #     else:
    #         # Try to find a nice "product name" column for the leaf-level display
    #         product_name_col = None
    #         for cand in ["product_name", "name", "title"]:
    #             if cand in df_sub.columns:
    #                 product_name_col = cand
    #                 break

    #         # Map Group-layer names back to their cluster IDs
    #         group_name_to_id = {name: cid for cid, name in group_labels.items()}

    #         # --- Parent selection --- #
    #         parent_ids = sorted(parent_cluster_dict.keys())

    #         def _fmt_parent(pid):
    #             label = parent_labels.get(pid, "")
    #             n_groups = len(parent_cluster_dict.get(pid, []))
    #             return f"Parent {pid}: {label} ({n_groups} groups)"

    #         selected_parent = st.selectbox(
    #             "Parent folder",
    #             parent_ids,
    #             format_func=_fmt_parent,
    #             key="browser_parent",
    #         )

    #         group_names = sorted(parent_cluster_dict.get(selected_parent, []))
    #         if not group_names:
    #             st.info("No Group clusters found for this Parent.")
    #         else:
    #             # --- Group selection --- #
    #             def _fmt_group(gname):
    #                 gid = group_name_to_id.get(gname)
    #                 cats = cluster_dict.get(gid, []) if gid is not None else []
    #                 return f"{gname} ({len(cats)} categories)"

    #             selected_group_name = st.selectbox(
    #                 "Group folder",
    #                 group_names,
    #                 format_func=_fmt_group,
    #                 key="browser_group",
    #             )

    #             gid = group_name_to_id.get(selected_group_name)
    #             cats_in_group = sorted(cluster_dict.get(gid, [])) if gid is not None else []

    #             if not cats_in_group:
    #                 st.info("No categories assigned to this Group.")
    #             else:
    #                 # --- Category selection --- #
    #                 selected_category = st.selectbox(
    #                     "Category folder",
    #                     cats_in_group,
    #                     key="browser_category",
    #                 )

    #                 df_cat = df_sub[df_sub["category_name"] == selected_category]
    #                 if df_cat.empty:
    #                     st.info(
    #                         "No rows found for this Category in the current subcluster results."
    #                     )
    #                 else:
    #                     # --- Subcluster selection --- #
    #                     sub_rows = (
    #                         df_cat
    #                         .groupby(["category_subcluster", "category_subcluster_name"])
    #                         .size()
    #                         .reset_index(name="product_count")
    #                         .sort_values("category_subcluster")
    #                     )

    #                     def _fmt_sub(row):
    #                         return (
    #                             f"Subcluster {int(row['category_subcluster'])}: "
    #                             f"{row['category_subcluster_name']} "
    #                             f"({int(row['product_count'])} products)"
    #                         )

    #                     sub_options = list(sub_rows["category_subcluster"])
    #                     sub_label_map = {
    #                         int(row["category_subcluster"]): _fmt_sub(row)
    #                         for _, row in sub_rows.iterrows()
    #                     }

    #                     selected_sub_id = st.selectbox(
    #                         "Subcluster folder",
    #                         sub_options,
    #                         format_func=lambda sid: sub_label_map.get(int(sid), str(sid)),
    #                         key="browser_subcluster",
    #                     )

    #                     df_sc = df_cat[df_cat["category_subcluster"] == selected_sub_id]

    #                     # --- Supplier selection --- #
    #                     sup_rows = (
    #                         df_sc
    #                         .groupby(["supplier_subcluster", "supplier_subcluster_name"])
    #                         .size()
    #                         .reset_index(name="product_count")
    #                         .sort_values("supplier_subcluster")
    #                     )

    #                     st.markdown("**Supplier subclusters in this category subcluster:**")
    #                     st.dataframe(sup_rows)

    #                     sup_options = ["__ALL__"] + list(sup_rows["supplier_subcluster"])
    #                     sup_label_map = {
    #                         "__ALL__": "All suppliers",
    #                         **{
    #                             int(row["supplier_subcluster"]): (
    #                                 f"Supplier {int(row['supplier_subcluster'])}: "
    #                                 f"{row['supplier_subcluster_name']} "
    #                                 f"({int(row['product_count'])} products)"
    #                             )
    #                             for _, row in sup_rows.iterrows()
    #                         },
    #                     }

    #                     selected_sup = st.selectbox(
    #                         "Supplier folder (optional)",
    #                         sup_options,
    #                         format_func=lambda sid: sup_label_map.get(sid, str(sid)),
    #                         key="browser_supplier",
    #                     )

    #                     if selected_sup == "__ALL__":
    #                         df_leaf = df_sc
    #                     else:
    #                         df_leaf = df_sc[
    #                             df_sc["supplier_subcluster"] == selected_sup
    #                         ]

    #                     st.markdown("**Files (products) in this selection**")

    #                     # Limit rows to keep the UI light
    #                     max_rows = 500
    #                     if product_name_col and product_name_col in df_leaf.columns:
    #                         display_cols = [
    #                             product_name_col,
    #                             "category_name",
    #                             "category_subcluster_name",
    #                             "supplier_subcluster_name",
    #                         ]
    #                         display_cols = [
    #                             c for c in display_cols if c in df_leaf.columns
    #                         ]
    #                         st.dataframe(
    #                             df_leaf[display_cols]
    #                             .reset_index(drop=True)
    #                             .head(max_rows)
    #                         )
    #                     else:
    #                         st.dataframe(
    #                             df_leaf.reset_index(drop=True).head(max_rows)
    #                         )

    #                     if len(df_leaf) > max_rows:
    #                         st.caption(
    #                             f"Showing first {max_rows} rows out of {len(df_leaf)} total."
    #                         )

    # ==========================
    # 6. Interactive hierarchy browser (sidebar tree + detail pane)
    # ==========================

    st.markdown("---")
    st.subheader("6. Interactive hierarchy browser")

    if "df_with_subclusters" not in st.session_state:
        st.info("Run the Subcluster + Supplier layer above to enable the full hierarchy browser.")
    else:
        df_sub = st.session_state.df_with_subclusters

        # Pull cluster info from session_state (already created in earlier steps)
        cluster_dict = st.session_state.get("cluster_dict", {})
        group_labels = st.session_state.get("group_labels", {})
        parent_cluster_dict = st.session_state.get("parent_cluster_dict", {})
        parent_labels = st.session_state.get("parent_labels", {})

        if not parent_cluster_dict or not cluster_dict:
            st.warning(
                "Parent / Group cluster info not found in session state. "
                "Run the Group / Parent clustering section above."
            )
        else:
            # Map Group-layer names back to their cluster IDs
            group_name_to_id = {name: cid for cid, name in group_labels.items()}

            # Try to find a nice "product name" column for leaf-level display
            product_name_col = None
            for cand in ["product_name", "name", "title"]:
                if cand in df_sub.columns:
                    product_name_col = cand
                    break

            # Keep track of what the user has "opened" like a file path
            if "browser_state" not in st.session_state:
                st.session_state.browser_state = {
                    "parent_id": None,
                    "group_name": None,
                    "category_name": None,
                }

            browser_state = st.session_state.browser_state

            # --- Sidebar: tree for Parent -> Group -> Category --- #
            with st.sidebar:
                st.markdown("### Hierarchy browser")

                parent_ids = sorted(parent_cluster_dict.keys())

                def _fmt_parent(pid):
                    label = parent_labels.get(pid, "")
                    n_groups = len(parent_cluster_dict.get(pid, []))
                    return f"Parent {pid}: {label} ({n_groups} groups)"

                selected_parent = st.selectbox(
                    "Parent folder",
                    parent_ids,
                    format_func=_fmt_parent,
                    key="browser_parent_select",
                )

                # Update browser_state parent
                if browser_state["parent_id"] != selected_parent:
                    browser_state["parent_id"] = selected_parent
                    browser_state["group_name"] = None
                    browser_state["category_name"] = None

                group_names = sorted(parent_cluster_dict.get(selected_parent, []))

                st.markdown("**Groups in this Parent:**")
                for gname in group_names:
                    cats = []
                    gid = group_name_to_id.get(gname)
                    if gid is not None:
                        cats = sorted(cluster_dict.get(gid, []))

                    expanded = browser_state["group_name"] == gname
                    with st.expander(f"{gname} ({len(cats)} categories)", expanded=expanded):
                        if not cats:
                            st.caption("No categories in this group.")
                        else:
                            for cat in cats:
                                btn_key = f"cat_btn_{selected_parent}_{gname}_{cat}"
                                # highlight currently selected category
                                label = cat
                                if (
                                    browser_state["group_name"] == gname
                                    and browser_state["category_name"] == cat
                                ):
                                    label = f"👉 {cat}"

                                if st.button(label, key=btn_key):
                                    browser_state["group_name"] = gname
                                    browser_state["category_name"] = cat

                # Simple "go up" control
                if st.button("⬆︎ Reset selection", key="browser_reset"):
                    browser_state["group_name"] = None
                    browser_state["category_name"] = None

            # --- Main area: details for the selected Category --- #
            parent_id = browser_state["parent_id"]
            group_name = browser_state["group_name"]
            category_name = browser_state["category_name"]

            if (group_name is None) or (category_name is None):
                st.info(
                    "Use the sidebar to choose a Group and Category to view its "
                    "subclusters, suppliers, and products."
                )
            else:
                st.markdown(
                    f"**Current path:** "
                    f"/ Parent {parent_id} / {group_name} / {category_name}"
                )

                # Filter to the chosen category
                df_cat = df_sub[df_sub["category_name"] == category_name]
                if df_cat.empty:
                    st.warning(
                        "No rows found for this Category in the current subcluster results."
                    )
                else:
                    # --- Subcluster selection in this Category --- #
                    sub_rows = (
                        df_cat
                        .groupby(["category_subcluster", "category_subcluster_name"])
                        .size()
                        .reset_index(name="product_count")
                        .sort_values("category_subcluster")
                    )

                    def _fmt_sub(row):
                        return (
                            f"Subcluster {int(row['category_subcluster'])}: "
                            f"{row['category_subcluster_name']} "
                            f"({int(row['product_count'])} products)"
                        )

                    sub_options = list(sub_rows["category_subcluster"])
                    sub_label_map = {
                        int(row["category_subcluster"]): _fmt_sub(row)
                        for _, row in sub_rows.iterrows()
                    }

                    selected_sub_id = st.selectbox(
                        "Subcluster folder",
                        sub_options,
                        format_func=lambda sid: sub_label_map.get(int(sid), str(sid)),
                        key="browser_subcluster_select",
                    )

                    df_sc = df_cat[df_cat["category_subcluster"] == selected_sub_id]

                    # --- Supplier breakdown for this subcluster --- #
                    sup_rows = (
                        df_sc
                        .groupby(["supplier_subcluster", "supplier_subcluster_name"])
                        .size()
                        .reset_index(name="product_count")
                        .sort_values("supplier_subcluster")
                    )

                    st.markdown("**Supplier subclusters in this category subcluster:**")
                    st.dataframe(sup_rows)

                    sup_options = ["__ALL__"] + list(sup_rows["supplier_subcluster"])
                    sup_label_map = {
                        "__ALL__": "All suppliers",
                        **{
                            int(row["supplier_subcluster"]): (
                                f"Supplier {int(row['supplier_subcluster'])}: "
                                f"{row['supplier_subcluster_name']} "
                                f"({int(row['product_count'])} products)"
                            )
                            for _, row in sup_rows.iterrows()
                        },
                    }

                    selected_sup = st.selectbox(
                        "Supplier folder (optional)",
                        sup_options,
                        format_func=lambda sid: sup_label_map.get(sid, str(sid)),
                        key="browser_supplier_select",
                    )

                    if selected_sup == "__ALL__":
                        df_leaf = df_sc
                    else:
                        df_leaf = df_sc[df_sc["supplier_subcluster"] == selected_sup]

                    st.markdown("**Files (products) in this selection**")

                    max_rows = 500  # keep UI light
                    if product_name_col and product_name_col in df_leaf.columns:
                        display_cols = [
                            product_name_col,
                            "category_name",
                            "category_subcluster_name",
                            "supplier_subcluster_name",
                        ]
                        display_cols = [
                            c for c in display_cols if c in df_leaf.columns
                        ]
                        st.dataframe(
                            df_leaf[display_cols]
                            .reset_index(drop=True)
                            .head(max_rows)
                        )
                    else:
                        st.dataframe(
                            df_leaf.reset_index(drop=True).head(max_rows)
                        )

                    if len(df_leaf) > max_rows:
                        st.caption(
                            f"Showing first {max_rows} rows out of {len(df_leaf)} total."
                        )


        # Download full enriched dataset (row-level)
        st.markdown("### Download full enriched dataset (product/row-level)")
        csv_buf2 = io.StringIO()
        df_sub.to_csv(csv_buf2, index=False)
        st.download_button(
            label="Download office_products_enriched.csv",
            data=csv_buf2.getvalue(),
            file_name="office_products_enriched.csv",
            mime="text/csv",
        )
