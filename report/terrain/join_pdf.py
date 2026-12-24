"""Joins the article and its supplementary material into one PDF, keeping the links and bookmarks of each."""
import sys
from pypdf import PdfReader, PdfWriter
main, supp, out = sys.argv[1:4]
w = PdfWriter()
w.append(main, import_outline=True)
n_main = len(w.pages)
w.append(supp, outline_item="Supplementary material", import_outline=True)
w.add_metadata({"/Title": "Terrain dependence of heart-rate-based estimates of maximal oxygen uptake: a within-runner field test on public recordings, with checks against open laboratory data (preprint, version 2)",
                "/Author": "José A. García, Rosa Rodriguez-Sánchez and J. Fdez-Valdivia",
                "/Subject": "Preprint, version 2 (December 2026). Article and supplementary material.",
                "/Keywords": "maximal oxygen uptake; heart rate; wearable sensors; trail running; running economy; measurement invariance; open data"})
w.page_mode = "/UseOutlines"
with open(out, "wb") as f:
    w.write(f)
print("pages", len(w.pages), "article", n_main)
