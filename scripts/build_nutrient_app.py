"""Build site/nutrients.html: a single-file, client-side app that turns a food record
(day, meal, food, grams) into consumed nutrients using the Livsmedelsverket + Fineli tables.
Usage: python3 scripts/build_nutrient_app.py"""
import json
import pandas as pd

COLS = ["PROT_g", "FAT_g", "CHO_g", "FIBT_g", "SUGAR_g", "FASAT_g", "FAMS_g", "FAPU_g", "n6_g", "ala_g", "lc_n3_g"]
df = pd.read_csv("data/processed/foods_nordic.csv")
rows = [[r["name"], r["source"], r["gift_group"]] + [None if pd.isna(r[c]) else round(float(r[c]), 2) for c in COLS] + [int(r["food_id"])]
        for _, r in df.iterrows()]
data = json.dumps({"cols": COLS, "foods": rows}, separators=(",", ":"), ensure_ascii=False)
tpl = open("scripts/nutrient_app_template.html", encoding="utf-8").read()
open("site/nutrients.html", "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", data))
print("foods:", len(rows), "bytes:", len(data))
