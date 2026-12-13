"""Column names: what we keep from the raw Santander file and what we call it."""

# Raw (Spanish) column name -> clean (English) column name.
RENAME: dict[str, str] = {
    "fecha_dato": "date",
    "ncodpers": "customer_id",
    "age": "age",
    "antiguedad": "tenure_months",
    "renta": "income",
    "segmento": "segment",
    "ind_actividad_cliente": "is_active",
    "ind_nuevo": "joined_recently",  # bank's flag: joined within the last 6 months
}

# The 24 product-ownership flags (1 = customer holds the product that month).
# Names are kept as in the raw file so they can be looked up in Kaggle's data dictionary.
PRODUCT_COLS: list[str] = [
    "ind_ahor_fin_ult1",
    "ind_aval_fin_ult1",
    "ind_cco_fin_ult1",
    "ind_cder_fin_ult1",
    "ind_cno_fin_ult1",
    "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1",
    "ind_ctop_fin_ult1",
    "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1",
    "ind_deme_fin_ult1",
    "ind_dela_fin_ult1",
    "ind_ecue_fin_ult1",
    "ind_fond_fin_ult1",
    "ind_hip_fin_ult1",
    "ind_plan_fin_ult1",
    "ind_pres_fin_ult1",
    "ind_reca_fin_ult1",
    "ind_tjcr_fin_ult1",
    "ind_valo_fin_ult1",
    "ind_viv_fin_ult1",
    "ind_nomina_ult1",
    "ind_nom_pens_ult1",
    "ind_recibo_ult1",
]

RAW_COLS: list[str] = [*RENAME, *PRODUCT_COLS]
FEATURE_COLS: list[str] = [
    "age",
    "tenure_months",
    "income",
    "segment",
    "is_active",
    "joined_recently",
]
