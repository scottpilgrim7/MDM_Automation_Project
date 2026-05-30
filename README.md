# Automated Product Data Structuring for MDM Modeling

## Overview

This project is a representative version of an applied analytics and automation workflow developed in collaboration with **Stibo Systems**. The goal was to help transform **unstructured and messy product data** into a cleaner, more structured form that could support downstream **Master Data Management (MDM)** modeling.

The application focuses on early-stage automation for preparing product data before formal data model creation. It combines preprocessing, attribute handling, clustering, and interactive review to help organize sparse product datasets into a more usable hierarchical structure.

## Business Problem

Many real-world product datasets are wide, sparse, and inconsistently structured. Important product information may appear across poorly standardized columns, mixed text formats, inconsistent units, or semi-structured descriptions. This makes it difficult to model the data cleanly in an MDM system.

This project was built to support the broader problem of:

- converting unstructured or messy source data into a cleaned structure for data modeling
- assisting in the development of an analytics engine that processes unstructured data for use in an MDM data model
- exploring how to parse source data in order to identify meaningful attributes, references, units, and categorical values
- building automation to support scalable data model creation

## Project Focus

The project explored several core automation challenges relevant to MDM preparation:

### Automated Attribute and Reference Definitions
- identify likely attributes and supporting metadata from messy source columns
- assess whether a field may function better as a reference rather than a simple attribute
- infer structure using both column names and row-level values
- detect unit-related fields and associate units with the appropriate attributes
- normalize unit definitions to reduce duplication (for example, treating `oz` and `ounce` consistently)

### Automatic LOV (List of Values) Definitions
- identify categorical-style attributes
- derive the unique value set for those fields
- reduce noise caused by spelling inconsistencies, redundant values, or formatting variation

### Early Data Model Automation
- preprocess unknown-schema product data into a more structured intermediate form
- organize product records into a multi-level hierarchy
- support downstream modeling workflows by generating cleaner, more interpretable outputs

## What the Application Does

This application builds a multi-level product hierarchy from a wide, sparse product dataset and provides tools for reviewing and refining that structure.

Core functionality includes:

- preprocessing messy source data
- converting numeric-like strings into typed values
- extracting and normalizing units
- identifying list-like fields
- generating missing category structure when needed
- clustering product categories into higher-level groups
- clustering those groups into broader parent themes
- generating attribute-based subclusters within categories
- grouping products by supplier within subclusters
- enabling interactive review and editing of hierarchy layers through a Streamlit interface
- exporting an enriched dataset with generated hierarchy fields

## Workflow

The project follows a staged pipeline:

1. **Preprocess raw source data**
   - detect columns to exclude from destructive parsing
   - convert numeric-like strings
   - extract inline units and description-based units
   - normalize list-like values

2. **Generate or standardize category structure**
   - use existing category fields where available
   - otherwise infer category-like groupings from text embeddings or attribute sparsity

3. **Build hierarchy layers**
   - Group-layer clustering from category names
   - Parent-layer clustering from Group-layer labels
   - Subcluster-layer generation within categories using sparse attribute patterns
   - Supplier-layer grouping within subclusters

4. **Support human-in-the-loop refinement**
   - move, merge, split, and rename upper-level clusters in the Streamlit app

5. **Export enriched outputs**
   - produce a row-level dataset with hierarchy and grouping fields added

## Repository Structure
```text
.
├── app.py
├── product_hierarchy_core.py
├── preprocessing.py
├── requirements.txt
└── README.md
```

## File Descriptions

- **`preprocessing.py`**  
  Handles preprocessing of messy product data, including numeric parsing, unit extraction, description-based unit recovery, and list-like value normalization.

- **`product_hierarchy_core.py`**  
  Contains the core hierarchy-generation logic, including text cleaning, TF-IDF-based label generation, missing category-name generation, and Group/Parent clustering functions.

- **`app.py`**  
  Streamlit application that orchestrates the workflow, runs clustering and enrichment steps, and provides an interactive interface for reviewing, editing, and browsing the generated hierarchy.

## Dataset Availability

Due to the nature of the original project, the source dataset is not included in this repository. The workflow was developed around real product data that cannot be publicly shared.

This repository is therefore intended to demonstrate the project structure, preprocessing approach, hierarchy-generation logic, and interactive review workflow without exposing proprietary or restricted data. To run the application, users should provide their own CSV with product-style records and relevant descriptive, categorical, supplier, or attribute columns.

For local use, save or rename the input CSV as `office_products.csv` in the project folder. This file is intentionally excluded from version control and should not be committed to the repository.

## Running the Project

Clone the repository and install the required Python dependencies:

```bash
git clone <repository-url>
cd <repository-name>
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the Streamlit application:

```bash
streamlit run app.py
```

Once the app is running, upload the local `office_products.csv` file through the interface and follow the workflow to preprocess the data, generate hierarchy layers, review clusters, and export an enriched dataset.

## Tech Stack

- Python
- pandas
- NumPy
- Streamlit
- scikit-learn
- SciPy
- NLTK
- sentence-transformers
- regex

## Key Methods Used
- rule-based data cleaning and parsing
- heuristic schema interpretation
- unit extraction and normalization
- list-like field detection and conversion
- text embedding generation
- TF-IDF-based label generation
- hierarchical clustering
- KMeans clustering
- dimensionality reduction with TruncatedSVD
- human-in-the-loop hierarchy refinement

## Output

The application produces an enriched dataset containing generated hierarchy fields such as:

- `category_name`
- Group-layer assignment and label
- Parent-layer assignment and label
- `category_subcluster`
- `category_subcluster_name`
- `supplier_subcluster`
- `supplier_subcluster_name`

These outputs are intended to support downstream data modeling and MDM-oriented structuring workflows.

## MDM / STEPXML Context

This project represents an **early-stage structuring layer** rather than a final MDM export layer. Its purpose is to convert messy product data into a cleaner, more interpretable intermediate form that is better suited for downstream modeling, hierarchy design, and potential future mapping into structured formats such as STEPXML.

In other words, this project focuses on **preparing and organizing the data model inputs**, not on generating a finalized STEPXML deliverable.

## Notes on Scope

This repository is intended as a **portfolio representation** of the project work. Proprietary source data, company-specific logic, and some implementation details have been removed, simplified, or generalized.

As a result:

- the repository is designed to showcase the applied workflow and technical approach
- it may not fully reproduce the original project environment end-to-end
- the emphasis is on demonstrating problem framing, data processing, hierarchy generation, and automation design

## Why This Project Matters

This project sits at the intersection of analytics engineering, data quality, NLP, and data modeling. It demonstrates how automation can help bridge the gap between messy operational source data and the structured requirements of downstream MDM systems.

It also reflects a practical reality of enterprise data work: before a clean data model can be built, the underlying data must first be interpreted, normalized, and organized in a way that makes modeling possible.

## Author Contribution

Built a representative workflow for:

- preprocessing sparse and inconsistent product data
- identifying and organizing product attributes
- generating hierarchy structure from messy inputs
- enabling interactive refinement of generated clusters
- producing enriched outputs to support downstream MDM modeling work
