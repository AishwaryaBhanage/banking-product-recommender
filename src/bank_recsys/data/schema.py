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

# English names for the API. The codes are Santander's; names follow the Kaggle data dictionary.
PRODUCT_NAMES: dict[str, str] = {
    "ind_ahor_fin_ult1": "Saving account",
    "ind_aval_fin_ult1": "Guarantees",
    "ind_cco_fin_ult1": "Current account",
    "ind_cder_fin_ult1": "Derivative account",
    "ind_cno_fin_ult1": "Payroll account",
    "ind_ctju_fin_ult1": "Junior account",
    "ind_ctma_fin_ult1": "Mas Particular account",
    "ind_ctop_fin_ult1": "Particular account",
    "ind_ctpp_fin_ult1": "Particular Plus account",
    "ind_deco_fin_ult1": "Short-term deposit",
    "ind_deme_fin_ult1": "Medium-term deposit",
    "ind_dela_fin_ult1": "Long-term deposit",
    "ind_ecue_fin_ult1": "E-account",
    "ind_fond_fin_ult1": "Funds",
    "ind_hip_fin_ult1": "Mortgage",
    "ind_plan_fin_ult1": "Pension plan",
    "ind_pres_fin_ult1": "Loan",
    "ind_reca_fin_ult1": "Taxes",
    "ind_tjcr_fin_ult1": "Credit card",
    "ind_valo_fin_ult1": "Securities",
    "ind_viv_fin_ult1": "Home account",
    "ind_nomina_ult1": "Payroll",
    "ind_nom_pens_ult1": "Pension payroll",
    "ind_recibo_ult1": "Direct debit",
}
