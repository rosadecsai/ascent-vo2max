"""Writes esmrefs.tex (numbers of the sections and tables of the supplement, for the main text)
from preprint_supp.aux. Run it after compiling preprint_supp.tex and before compiling preprint_main.tex."""
import re
aux = open("preprint_supp.aux", encoding="utf-8", errors="ignore").read()
lab = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
want = {"esmSecRecon": "s:recon", "esmSecField": "s:field", "esmSecBoot": "s:boot", "esmSecSelection": "s:selection",
        "esmTabDetrended": "tab:detrended", "esmTabRunner": "tab:runner", "esmTabDecimation": "tab:decimation",
        "esmTabGrade": "tab:grade", "esmTabLabAgreement": "tab:labagree", "esmSecLab": "s:lab", "esmSecTrained": "s:trained", "esmTabTrained": "tab:trained", "esmTabSets": "tab:setsall",
        "esmTabPaired": "tab:paired", "esmTabUphill": "tab:uphill", "esmSecEarlier": "s:earlier", "esmTabSex": "tab:sex",
        "esmTabRobustDesign": "tab:robustdesign", "esmSecTable": "s:table", "esmTabCmpRuns": "tab:cmpruns", "esmTabSlopes": "tab:slopes",
        "esmTabWindows": "tab:windows", "esmTabGradeVar": "tab:gradevar", "esmTabSpread": "tab:spread", "esmTabAltitude": "tab:altitude"}
with open("esmrefs.tex", "w") as f:
    for k, v in want.items():
        f.write(f"\\newcommand{{\\{k}}}{{{lab[v]}}}\n")
print({k: lab[v] for k, v in want.items()})
