import sqlite3, json
db = sqlite3.connect(r"state\disclosures\disclosures.db")
print(db.execute("SELECT side, COUNT(*) FROM disclosures GROUP BY side").fetchall())
for (p,) in db.execute("SELECT payload FROM disclosures ORDER BY filed_at DESC LIMIT 5"):
    d = json.loads(p)
    print(d["symbol"], d["side"], d["filer_name"], "|", d["filer_role"], "|", d["quantity"], d["price"], "| traded", d["transaction_date"], "filed", d["filed_at"], d["filing_url"])
